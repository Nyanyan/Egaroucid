// clang++ -O2 -pthread -std=c++20 test_ybwc_availability.cpp -o <test executable>
#define EGAROUCID_YBWC_ALL_SPLIT_STATS 1
#include <latch>
#include <stdexcept>
#include <thread>
#include "../../engine/ybwc_join_priority.hpp"

void check(bool b) { if (!b) throw std::runtime_error("availability invariant"); }
int main() {
    all_split_reset_stats();
    {
        Ybwc_unshared_stats outer;
        outer.set_remaining(3); outer.set_remaining(2);
        check(ybwc_stats_unshared_pending == 1);
        { Ybwc_unshared_stats inner; inner.set_remaining(1); check(ybwc_stats_unshared_pending == 2); }
        outer.set_remaining(0); check(ybwc_stats_unshared_pending == 0);
        outer.set_remaining(2);
    }
    check(ybwc_stats_unshared_pending == 0);
    Ybwc_split_point root(0, 1, -64, -1, false), child(0, 1, -64, -1, false);
    int seed = 7;
    child.set_join_context(&seed, 0);
    child.add_move(0); child.add_move(1); child.add_move(2);
    child.link_to(&root);
    for (int i = 0; i < 3; ++i) child.register_worker();
    {
        std::lock_guard lock(child.mutex());
        check(child.has_unstarted_locked());
        check(!child.try_admit_joiner_locked(4));
        check(child.try_admit_joiner_locked(8));
    }
    // Admission must protect lifetime while another worker claims/cancels.
    std::latch ready(1), finish(1);
    std::thread worker([&] { auto move = child.take(); check(bool(move)); ready.count_down(); finish.wait(); child.worker_done(11); });
    ready.wait(); child.cancel();
    {
        std::lock_guard lock(root.mutex());
        auto visit = [](Ybwc_split_point &s) { return s.try_admit_joiner_locked(8); };
        check(ybwc_visit_descendants_locked(root, 16, visit) == nullptr);
    }
    for (int i = 0; i < 3; ++i) child.worker_done(1);
    finish.count_down(); worker.join(); child.unlink(); child.wait_retired();
    check(!child.has_running_workers() && child.worker_nodes() == 14);
}
