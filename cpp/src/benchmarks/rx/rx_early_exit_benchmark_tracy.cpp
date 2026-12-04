// 等待本机 Tracy 客户端连接后复用 RX 基准的合成输入和评分流程。
#include <tracy/Tracy.hpp>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>

int rx_early_exit_benchmark(int, char**);

int main(int argc, char** argv)
{
    if (!std::getenv("HYPERAD_TRACY_NO_WAIT")) {
        std::cerr << "Connect Tracy to localhost within 60 seconds.\n";
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!TracyIsConnected) {
            if (std::chrono::steady_clock::now() >= deadline) return 1;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    return rx_early_exit_benchmark(argc, argv);
}
