#include <HD/hd.h>
#include <HDU/hduVector.h>
#include <HDU/hduMatrix.h>
#include <HDU/hduError.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <iostream>
#include <sstream>
#include <thread>
#include <atomic>
#include <cmath>

#define ISAAC_IP "192.168.1.251"
#define ISAAC_PORT 9000

std::atomic<bool> running(true);

// Rotation matrix -> quaternion (x, y, z, w)
static void rotationMatrixToQuaternion(
    double r00, double r01, double r02,
    double r10, double r11, double r12,
    double r20, double r21, double r22,
    double &qx, double &qy, double &qz, double &qw)
{
    double trace = r00 + r11 + r22;

    if (trace > 0.0)
    {
        double s = std::sqrt(trace + 1.0) * 2.0; // s = 4 * qw
        qw = 0.25 * s;
        qx = (r21 - r12) / s;
        qy = (r02 - r20) / s;
        qz = (r10 - r01) / s;
    }
    else if ((r00 > r11) && (r00 > r22))
    {
        double s = std::sqrt(1.0 + r00 - r11 - r22) * 2.0; // s = 4 * qx
        qw = (r21 - r12) / s;
        qx = 0.25 * s;
        qy = (r01 + r10) / s;
        qz = (r02 + r20) / s;
    }
    else if (r11 > r22)
    {
        double s = std::sqrt(1.0 + r11 - r00 - r22) * 2.0; // s = 4 * qy
        qw = (r02 - r20) / s;
        qx = (r01 + r10) / s;
        qy = 0.25 * s;
        qz = (r12 + r21) / s;
    }
    else
    {
        double s = std::sqrt(1.0 + r22 - r00 - r11) * 2.0; // s = 4 * qz
        qw = (r10 - r01) / s;
        qx = (r02 + r20) / s;
        qy = (r12 + r21) / s;
        qz = 0.25 * s;
    }

    // normalize for safety
    double norm = std::sqrt(qx*qx + qy*qy + qz*qz + qw*qw);
    if (norm > 1e-12)
    {
        qx /= norm;
        qy /= norm;
        qz /= norm;
        qw /= norm;
    }
    else
    {
        qx = 0.0;
        qy = 0.0;
        qz = 0.0;
        qw = 1.0;
    }
}

HDCallbackCode HDCALLBACK touchCallback(void *data)
{
    int sock = *(int*)data;

    hdBeginFrame(hdGetCurrentDevice());

    hduVector3Dd position;
    hdGetDoublev(HD_CURRENT_POSITION, position);

    hduMatrix transform;
    hdGetDoublev(HD_CURRENT_TRANSFORM, transform);

    int buttons;
    hdGetIntegerv(HD_CURRENT_BUTTONS, &buttons);

    hdEndFrame(hdGetCurrentDevice());

    // position mm -> m
    double px = position[0] / 1000.0;
    double py = position[1] / 1000.0;
    double pz = position[2] / 1000.0;

    // rotation matrix
    double r00 = transform[0][0];
    double r01 = transform[0][1];
    double r02 = transform[0][2];
    double r10 = transform[1][0];
    double r11 = transform[1][1];
    double r12 = transform[1][2];
    double r20 = transform[2][0];
    double r21 = transform[2][1];
    double r22 = transform[2][2];

    // quaternion
    double qx, qy, qz, qw;
    rotationMatrixToQuaternion(
        r00, r01, r02,
        r10, r11, r12,
        r20, r21, r22,
        qx, qy, qz, qw
    );

    int button = (buttons & HD_DEVICE_BUTTON_1) ? 1 : 0;
    int stage  = (buttons & HD_DEVICE_BUTTON_2) ? 1 : 0;
    int omega_mode = 3;

    // UDP format:
    // px py pz qx qy qz qw button stage mode
    std::ostringstream oss;
    oss.precision(10);
    oss << px << " " << py << " " << pz << " "
        << qx << " " << qy << " " << qz << " " << qw << " "
        << button << " " << stage << " " << omega_mode;

    std::string msg = oss.str();

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(ISAAC_PORT);
    addr.sin_addr.s_addr = inet_addr(ISAAC_IP);

    sendto(sock, msg.c_str(), msg.size(), 0,
           reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));

    return HD_CALLBACK_CONTINUE;
}

int main()
{
    HDErrorInfo error;

    HHD hHD = hdInitDevice(HD_DEFAULT_DEVICE);
    if (HD_DEVICE_ERROR(error = hdGetError()))
    {
        std::cerr << "Failed to initialize Touch device\n";
        return -1;
    }

    hdEnable(HD_FORCE_OUTPUT);
    hdStartScheduler();

    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0)
    {
        std::cerr << "Failed to create UDP socket\n";
        hdStopScheduler();
        hdDisableDevice(hHD);
        return -1;
    }

    hdScheduleAsynchronous(touchCallback, &sock, HD_MAX_SCHEDULER_PRIORITY);

    std::cout << "Touch -> UDP to " << ISAAC_IP << ":" << ISAAC_PORT << std::endl;
    std::cout << "Format: px py pz qx qy qz qw button stage mode" << std::endl;

    while (running)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    hdStopScheduler();
    hdDisableDevice(hHD);
    close(sock);
    return 0;
}