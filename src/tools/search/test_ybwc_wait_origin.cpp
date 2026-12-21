// Diagnostic regression: work queued during a failed idle scan must not be
// labelled as a sleeping worker when the condition predicate is already true.
#define EGAROUCID_YBWC_COST_STATS 1
#define EGAROUCID_YBWC_SPIN_US 0
#include <chrono>
#include <latch>
#include "../../engine/thread_pool.hpp"

struct Wait_probe {
    std::latch inside_scan{1}, release_scan{1};
    std::atomic<bool> first{true};
};
Wait_probe *probe;
bool idle_probe() {
    if (probe->first.exchange(false)) {
        probe->inside_scan.count_down();
        probe->release_scan.wait();
    }
    return false;
}
int main() {
    using namespace std::chrono_literals;
    for (int i = 0; i < 20; ++i) {
        Wait_probe current;
        probe = &current;
        Thread_pool pool(0);
        pool.set_idle_work(&idle_probe);
        pool.resize(1);
        current.inside_scan.wait();
        bool pushed = false;
        auto result = pool.push(&pushed, [] { return ybwc_cost_slept; });
        current.release_scan.count_down();
        if (!pushed || result.wait_for(5s) != std::future_status::ready) return 2;
        const bool mislabeled = result.get();
        pool.resize(0);
        if (mislabeled) {
            std::cerr << "FAIL immediate-ready condition wait labelled sleeping\n";
            return 1;
        }
    }
    std::cout << "PASS 20 immediate-ready condition returns classified awake\n";
}
