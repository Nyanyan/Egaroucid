// Check queue wakeups both during the bounded spin and after pool sleep.
// clang++ -O2 -pthread -std=c++20 -DEGAROUCID_YBWC_SPIN_US=20 ...
#include <chrono>
#include <stdexcept>
#include "../../engine/thread_pool.hpp"

int main() {
    using namespace std::chrono_literals;
    Thread_pool pool(2);
    std::atomic<int> executed{0};
    for (int i = 0; i < 500; ++i) {
        if (i % 2) std::this_thread::sleep_for(1ms);
        bool pushed = false;
        std::future<int> future;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!pushed) {
            future = pool.push(&pushed, [&] { return executed.fetch_add(1); });
            if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("pool cannot enqueue");
            if (!pushed) std::this_thread::yield();
        }
        if (future.wait_for(5s) != std::future_status::ready || future.get() != i)
            throw std::runtime_error("spin/sleep wakeup lost");
    }
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (pool.get_n_idle() != 2 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    if (pool.get_n_idle() != 2 || executed != 500) throw std::runtime_error("idle accounting leak");
    pool.resize(0); pool.resize(2);
    std::cout << "PASS 500 spin/sleep queue wakeups, idle accounting and resize\n";
}
