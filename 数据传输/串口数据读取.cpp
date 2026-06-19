#include <iostream>
#include <windows.h>
#include <string>
#include <cstring>

// 串口配置结构体，统一管理参数
struct SerialConfig {
    LPCSTR portName;      // 串口名称
    DWORD baudRate;       // 波特率
    BYTE byteSize;        // 数据位
    BYTE stopBits;        // 停止位
    BYTE parity;          // 校验位
};

// 打开并配置串口
HANDLE OpenAndConfigSerial(const SerialConfig& config) {
    // 打开串口
    HANDLE hSerial = CreateFile(
        config.portName,
        GENERIC_READ | GENERIC_WRITE,
        0,
        NULL,
        OPEN_EXISTING,
        0,
        NULL
    );

    if (hSerial == INVALID_HANDLE_VALUE) {
        std::cerr << "打开串口 " << config.portName << " 失败，错误码：" << GetLastError() << std::endl;
        return INVALID_HANDLE_VALUE;
    }

    // 配置串口参数
    DCB dcbSerialParams = { 0 };
    dcbSerialParams.DCBlength = sizeof(dcbSerialParams);

    // 获取当前配置
    if (!GetCommState(hSerial, &dcbSerialParams)) {
        std::cerr << "获取串口配置失败，错误码：" << GetLastError() << std::endl;
        CloseHandle(hSerial);
        return INVALID_HANDLE_VALUE;
    }

    // 设置参数
    dcbSerialParams.BaudRate = config.baudRate;
    dcbSerialParams.ByteSize = config.byteSize;
    dcbSerialParams.StopBits = config.stopBits;
    dcbSerialParams.Parity = config.parity;

    // 应用配置
    if (!SetCommState(hSerial, &dcbSerialParams)) {
        std::cerr << "设置串口配置失败，错误码：" << GetLastError() << std::endl;
        CloseHandle(hSerial);
        return INVALID_HANDLE_VALUE;
    }

    // 设置超时参数
    COMMTIMEOUTS timeouts = { 0 };
    timeouts.ReadIntervalTimeout = 50;
    timeouts.ReadTotalTimeoutConstant = 50;
    timeouts.ReadTotalTimeoutMultiplier = 10;

    if (!SetCommTimeouts(hSerial, &timeouts)) {
        std::cerr << "设置串口超时失败，错误码：" << GetLastError() << std::endl;
        CloseHandle(hSerial);
        return INVALID_HANDLE_VALUE;
    }

    // 清空串口缓冲区
    PurgeComm(hSerial, PURGE_TXCLEAR | PURGE_RXCLEAR);

    std::cout << "串口 " << config.portName << " 打开并配置成功！" << std::endl;
    return hSerial;
}

// 读取串口数据
bool ReadSerialData(HANDLE hSerial, char* buffer, DWORD bufferSize, DWORD& bytesRead) {
    if (!ReadFile(hSerial, buffer, bufferSize - 1, &bytesRead, NULL)) {
        std::cerr << "读取串口数据失败，错误码：" << GetLastError() << std::endl;
        return false;
    }
    return true;
}

int main() {
    // 配置串口参数
    SerialConfig config = {
        "COM3",
        CBR_9600,
        8,
        ONESTOPBIT,
        NOPARITY
    };

    // 打开串口
    HANDLE hSerial = OpenAndConfigSerial(config);
    if (hSerial == INVALID_HANDLE_VALUE) {
        return 1;
    }

    std::cout << "开始读取STM32串口数据（按 Ctrl+C 退出程序）..." << std::endl;

    // 数据缓冲区
    char buffer[1024] = { 0 };
    DWORD bytesRead = 0;

    // 循环读取数据
    while (true) {
        if (ReadSerialData(hSerial, buffer, sizeof(buffer), bytesRead)) {
            if (bytesRead > 0) {
                // 添加字符串结束符
                buffer[bytesRead] = '\0';
                // 输出接收到的数据
                std::cout << "收到STM32数据：" << buffer<<'\n';
                // 清空缓冲区
                memset(buffer, 0, sizeof(buffer));
            }
        }
        // 降低CPU占用
        Sleep(10);
    }

    // 关闭串口
    CloseHandle(hSerial);
    return 0;
}
