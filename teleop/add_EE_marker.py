"""
Differential IK Teleoperation via UDP (delta clutch) + master->robot(base) transform integrated.

UDP input format (ASCII):
  px py pz qx qy qz qw btn stage mode

Behavior:
- btn == 0: hold current EE pose as the goal (no reset)
- btn transitions 0->1: latch anchors (master pose + robot EE pose)
- btn == 1: goal EE pose = robot_anchor + (transformed_master - transformed_master_anchor)
            goal EE quat = (q_delta) * robot_anchor_quat

Frame transform:
- Incoming master pose is assumed in a "master frame".
- We transform it into robot base frame before computing deltas:
    p_robot = R * p_master + t
    q_robot = q_frame * q_master * q_frame_conj

Note:
- You MUST calibrate MASTER_TO_ROBOT_R / MASTER_TO_ROBOT_T for your setup.
"""

import argparse
import socket
from typing import Optional, Tuple

from isaaclab.app import AppLauncher

# -----------------------------
# CLI
# -----------------------------
parser = argparse.ArgumentParser(description="Diff IK teleop via UDP with master->robot transform.")
parser.add_argument("--robot", type=str, default="franka_panda", help="Name of the robot.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")

parser.add_argument("--udp_ip", type=str, default="0.0.0.0", help="UDP bind ip.")
parser.add_argument("--udp_port", type=int, default=9000, help="UDP bind port.")

# teleop scales
parser.add_argument("--pos_scale", type=float, default=1.0, help="Delta position scale.")
parser.add_argument("--rot_scale", type=float, default=1.0, help="Delta rotation scale.")

# simple optional position clamp in robot base frame
parser.add_argument(
    "--workspace",
    type=float,
    nargs=6,
    default=[0.2, 0.8, -0.6, 0.6, 0.1, 1.0],
    help="Clamp workspace in robot base: xmin xmax ymin ymax zmin zmax",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------
# Rest imports (after app launch)
# -----------------------------
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import subtract_frame_transforms

from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG, UR10_CFG  # isort:skip


# ============================================================
# 1) Master -> Robot(base) transform (CALIBRATE THESE)
# ============================================================
MASTER_TO_ROBOT_R = torch.tensor(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=torch.float32,
)
MASTER_TO_ROBOT_T = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)


# ============================================================
# 2) UDP + Math helpers
# ============================================================
def parse_udp_packet(data: bytes) -> Optional[Tuple[float, float, float, float, float, float, float, int, int, int]]:
    """
    ASCII packet:
      px py pz qx qy qz qw btn stage mode
    separators: space/comma/semicolon/tab supported
    """
    msg = data.decode("utf-8", errors="ignore").strip()
    if not msg:
        return None
    msg = msg.replace(",", " ").replace(";", " ").replace("\t", " ")
    parts = [p for p in msg.split(" ") if p]
    if len(parts) < 10:
        return None

    px, py, pz = map(float, parts[0:3])
    qx, qy, qz, qw = map(float, parts[3:7])
    btn = int(float(parts[7]))
    stage = int(float(parts[8]))
    mode = int(float(parts[9]))
    return px, py, pz, qx, qy, qz, qw, btn, stage, mode


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate, q=[w,x,y,z]. Supports (...,4)."""
    qc = q.clone()
    qc[..., 1:] *= -1
    return qc


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Quaternion multiply (batched), q=[w,x,y,z]. Supports (...,4)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack([w, x, y, z], dim=-1)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize quaternion q=[w,x,y,z]."""
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """
    Convert 3x3 rotation matrix to quaternion [w,x,y,z].
    R: (3,3)
    """
    r00 = R[0, 0]
    r01 = R[0, 1]
    r02 = R[0, 2]
    r10 = R[1, 0]
    r11 = R[1, 1]
    r12 = R[1, 2]
    r20 = R[2, 0]
    r21 = R[2, 1]
    r22 = R[2, 2]

    trace = r00 + r11 + r22

    if trace > 0.0:
        s = torch.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif (r00 > r11) and (r00 > r22):
        s = torch.sqrt(1.0 + r00 - r11 - r22) * 2.0
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = torch.sqrt(1.0 + r11 - r00 - r22) * 2.0
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = torch.sqrt(1.0 + r22 - r00 - r11) * 2.0
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s

    q = torch.stack([qw, qx, qy, qz], dim=0)
    return quat_normalize(q)


def quat_to_axis_angle(q: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    q: (...,4) [w,x,y,z]
    Returns:
      axis: (...,3)
      angle: (...,1)
    """
    q = quat_normalize(q, eps)
    w = torch.clamp(q[..., 0:1], -1.0, 1.0)
    xyz = q[..., 1:4]

    angle = 2.0 * torch.acos(w)
    sin_half = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))

    axis = xyz / torch.clamp(sin_half, min=eps)
    default_axis = torch.zeros_like(axis)
    default_axis[..., 0] = 1.0
    axis = torch.where(sin_half > eps, axis, default_axis)

    return axis, angle


def axis_angle_to_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    axis: (...,3), normalized
    angle: (...,1)
    returns q=[w,x,y,z]
    """
    half = 0.5 * angle
    s = torch.sin(half)
    w = torch.cos(half)
    xyz = axis * s
    q = torch.cat([w, xyz], dim=-1)
    return quat_normalize(q)


def scale_quat_delta(q_delta: torch.Tensor, scale: float) -> torch.Tensor:
    """
    Scale a delta quaternion by scaling its axis-angle angle.
    q_delta: (...,4) [w,x,y,z]
    """
    if abs(scale - 1.0) < 1e-8:
        return quat_normalize(q_delta)
    axis, angle = quat_to_axis_angle(q_delta)
    angle_scaled = angle * scale
    return axis_angle_to_quat(axis, angle_scaled)


def clamp_workspace(pos: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """pos: (N,3), ws: (6,) => xmin,xmax,ymin,ymax,zmin,zmax"""
    x = torch.clamp(pos[:, 0], ws[0], ws[1])
    y = torch.clamp(pos[:, 1], ws[2], ws[3])
    z = torch.clamp(pos[:, 2], ws[4], ws[5])
    return torch.stack([x, y, z], dim=-1)


def master_to_robot_pose(
    px: float, py: float, pz: float, qx: float, qy: float, qz: float, qw: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert master pose (pos + quat) into robot base frame.

    Incoming UDP quaternion order:
      qx qy qz qw

    Internal quaternion order:
      [w, x, y, z]

    Position:
      p_robot = R * p_master + t

    Orientation:
      q_robot = q_frame * q_master * q_frame_conj
    """
    R = MASTER_TO_ROBOT_R.to(device)
    t = MASTER_TO_ROBOT_T.to(device)

    p_m = torch.tensor([px, py, pz], device=device, dtype=torch.float32)
    p_r = R @ p_m + t

    q_m = torch.tensor([qw, qx, qy, qz], device=device, dtype=torch.float32)
    q_m = quat_normalize(q_m)

    qf = rotmat_to_quat(R).to(device)
    q_r = quat_mul(quat_mul(qf, q_m), quat_conj(qf))
    q_r = quat_normalize(q_r)

    return p_r, q_r


# ============================================================
# 3) Scene config
# ============================================================
@configclass
class TableTopSceneCfg(InteractiveSceneCfg):
    """Configuration for a table-top scene."""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/Stand/stand_instanceable.usd",
            scale=(2.0, 2.0, 2.0),
        ),
    )

    if args_cli.robot == "franka_panda":
        robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    elif args_cli.robot == "ur10":
        robot = UR10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    else:
        raise ValueError(f"Robot {args_cli.robot} is not supported. Valid: franka_panda, ur10")


# ============================================================
# 4) Main loop
# ============================================================
def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    robot = scene["robot"]

    # Controller
    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    diff_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=scene.num_envs, device=sim.device)

     # EE frame marker
    frame_marker_cfg = FRAME_MARKER_CFG.copy()
    frame_marker_cfg.markers["frame"].scale = (0.12, 0.12, 0.12)   # 크기 조절
    ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))   

    # Robot entity cfg
    if args_cli.robot == "franka_panda":
        robot_entity_cfg = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
    elif args_cli.robot == "ur10":
        robot_entity_cfg = SceneEntityCfg("robot", joint_names=[".*"], body_names=["ee_link"])
    else:
        raise ValueError(f"Robot {args_cli.robot} is not supported. Valid: franka_panda, ur10")

    robot_entity_cfg.resolve(scene)

    # Jacobian index
    if robot.is_fixed_base:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
    else:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0]

    # UDP socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args_cli.udp_ip, args_cli.udp_port))
    sock.setblocking(False)
    print(f"[INFO] UDP listening on {args_cli.udp_ip}:{args_cli.udp_port}")
    print("[INFO] Expected UDP format: px py pz qx qy qz qw button stage mode")

    # workspace clamp
    ws = torch.tensor(args_cli.workspace, device=robot.device, dtype=torch.float32)

    # reset robot once
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.reset()

    # Teleop state
    prev_btn = 0
    teleop_active = False

    master_anchor_pos_r = None   # (3,) robot-base frame
    master_anchor_quat_r = None  # (4,) robot-base frame

    robot_anchor_pos = None      # (3,) base frame
    robot_anchor_quat = None     # (4,) base frame

    # latest UDP packet
    latest = None

    # Command buffer (pose)
    ik_commands = torch.zeros(scene.num_envs, diff_ik_controller.action_dim, device=robot.device)

    # Initialize command to current EE pose
    ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]
    root_pose_w = robot.data.root_pose_w
    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
    )
    ik_commands[:, 0:3] = ee_pos_b
    ik_commands[:, 3:7] = ee_quat_b
    diff_ik_controller.reset()
    diff_ik_controller.set_command(ik_commands)

    sim_dt = sim.get_physics_dt()

    while simulation_app.is_running():
        # Read all pending UDP packets, keep the last valid
        try:
            while True:
                data, _addr = sock.recvfrom(2048)
                parsed = parse_udp_packet(data)
                if parsed is not None:
                    latest = parsed
        except BlockingIOError:
            pass

        # Current state
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, robot_entity_cfg.joint_ids]
        ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]
        root_pose_w = robot.data.root_pose_w
        joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]

        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )

        # Default if no input yet
        btn = 0
        stage = 0
        mode = 0
        px = py = pz = 0.0
        qx = qy = qz = 0.0
        qw = 1.0

        if latest is not None:
            px, py, pz, qx, qy, qz, qw, btn, stage, mode = latest

        # Transform master pose into robot base frame
        master_pos_r, master_quat_r = master_to_robot_pose(px, py, pz, qx, qy, qz, qw, device=robot.device)

        # Anchor on button rising edge
        if btn == 1 and prev_btn == 0:
            teleop_active = True

            master_anchor_pos_r = master_pos_r.clone()
            master_anchor_quat_r = master_quat_r.clone()

            robot_anchor_pos = ee_pos_b[0].clone()
            robot_anchor_quat = ee_quat_b[0].clone()

        prev_btn = btn

        if teleop_active and btn == 1 and latest is not None and master_anchor_pos_r is not None:
            # Position delta in robot base frame
            delta_pos = (master_pos_r - master_anchor_pos_r) * float(args_cli.pos_scale)
            goal_pos_0 = robot_anchor_pos + delta_pos

            # Quaternion delta in robot base frame
            # q_delta = q_now * conj(q_anchor)
            q_delta_master = quat_mul(master_quat_r, quat_conj(master_anchor_quat_r))
            q_delta_master = quat_normalize(q_delta_master)


            # invert rotational increment sign for all axes
            q_delta_master = quat_conj(q_delta_master)
            q_delta_master = quat_normalize(q_delta_master)


            # Apply optional rotation scale through axis-angle scaling
            q_delta_master = scale_quat_delta(q_delta_master, float(args_cli.rot_scale))

            # Apply delta to robot anchor orientation
            goal_quat_0 = quat_mul(q_delta_master, robot_anchor_quat)
            goal_quat_0 = quat_normalize(goal_quat_0)

            # Broadcast to all envs
            goal_pos = goal_pos_0.view(1, 3).repeat(scene.num_envs, 1)
            goal_quat = goal_quat_0.view(1, 4).repeat(scene.num_envs, 1)

            # Workspace clamp (position only)
            goal_pos = clamp_workspace(goal_pos, ws)

            ik_commands[:, 0:3] = goal_pos
            ik_commands[:, 3:7] = goal_quat
        else:
            # Hold current EE when button not pressed
            ik_commands[:, 0:3] = ee_pos_b
            ik_commands[:, 3:7] = ee_quat_b

        # Set command BEFORE compute
        diff_ik_controller.set_command(ik_commands)

        # IK compute -> joint targets
        joint_pos_des = diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)

        # Apply actions
        robot.set_joint_position_target(joint_pos_des, joint_ids=robot_entity_cfg.joint_ids)
        scene.write_data_to_sim()

        sim.step()
        scene.update(sim_dt)

        # -----------------------------
        # visualize current EE frame
        # -----------------------------
        ee_pose_w_vis = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
        ee_marker.visualize(
            ee_pose_w_vis[:, 0:3],
            ee_pose_w_vis[:, 3:7],
        )


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=0.01, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])

    scene_cfg = TableTopSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    print("[INFO]: Setup complete...")
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()