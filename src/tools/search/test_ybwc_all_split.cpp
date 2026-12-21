// clang++ -O2 -pthread -std=c++20 test_ybwc_all_split.cpp -o <test executable>
#define EGAROUCID_YBWC_ALL_SPLIT 1
#define EGAROUCID_YBWC_ALL_SPLIT_STATS 1
#include <latch>
#include <stdexcept>
#include <thread>
#include "../../engine/ybwc_split_point.hpp"

void require_all_split(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    using Bound = Ybwc_split_point::Bound;
    all_split_reset_stats();
    Ybwc_split_point split(10, 11, -64, -1, false);
    split.set_early_all(true);
    for (int i = 0; i < 3; ++i) split.add_move(i);
    const auto owner = split.take();
    require_all_split(owner.move_index == 0 && owner.ordinal == 1, "owner reserves eldest before helpers");
    std::latch started(2), finish(1);
    auto helper = [&] {
        const auto work = split.take();
        started.count_down();
        finish.wait();
        require_all_split(!split.publish(work, 9, work.move_index, Bound::upper), "cancelled helper cannot publish");
        split.record_early_nodes(work.ordinal, work.ordinal == 2 ? 7 : 11);
        split.worker_done(1);
    };
    split.register_worker();
    split.register_worker();
    std::thread a(helper), b(helper);
    started.wait();
    require_all_split(split.publish(owner, 12, 0, Bound::lower), "eldest fail-high is published");
    require_all_split(!split.searching() && !split.take(), "eldest fail-high cancels remaining work");
    split.record_early_nodes(owner.ordinal, 3);
    finish.count_down();
    a.join(); b.join();
    split.wait_retired();
    split.collect_early_stats();
    require_all_split(split.result().value == 12 && split.result().best_move == 0, "preserve cutoff bound and move");
    require_all_split(all_split_count == 1 && all_split_fail_high == 1, "count actual early split and misprediction");
    require_all_split(all_split_first_fail_high == 1 && all_split_later_fail_high == 0, "classify first-move cutoff");
    require_all_split(all_split_after_cut_nodes == 18, "count cancelled later moves after worker retirement");

    all_split_reset_stats();
    Ybwc_split_point later_cut(10, 11, -64, -1, false);
    later_cut.set_early_all(true);
    for (int i = 0; i < 3; ++i) later_cut.add_move(i);
    auto first = later_cut.take(), second = later_cut.take(), third = later_cut.take();
    later_cut.record_early_nodes(first.ordinal, 5);
    later_cut.record_early_nodes(second.ordinal, 6);
    later_cut.record_early_nodes(third.ordinal, 7);
    require_all_split(later_cut.publish(second, 11, 1, Bound::lower), "later fail-high is valid too");
    later_cut.collect_early_stats();
    require_all_split(all_split_first_fail_high == 0 && all_split_later_fail_high == 1, "classify later-move cutoff and reset counters");
    require_all_split(all_split_after_cut_nodes == 7, "exclude moves ordered before cutoff");
    Ybwc_split_point ordinary(10, 11, -64, -1, false);
    ordinary.collect_early_stats();
    require_all_split(all_split_count == 1, "ordinary YBWC splits do not enter early counters");

    all_split_reset_stats();
    Ybwc_split_point ordinary_cut(10, 11, -64, -1, false);
    for (int i = 0; i < 3; ++i) ordinary_cut.add_move(i);
    first = ordinary_cut.take(); second = ordinary_cut.take(); third = ordinary_cut.take();
    ordinary_cut.record_early_nodes(first.ordinal, 10, 2);
    ordinary_cut.record_early_nodes(second.ordinal, 20, 3);
    ordinary_cut.record_early_nodes(third.ordinal, 30, 7);
    require_all_split(ordinary_cut.publish(second, 11, 1, Bound::lower), "ordinary split cutoff accepted");
    require_all_split(ordinary_cut.collect_early_stats() == 35, "count later subtree once, retain nested waste before cutoff");
    require_all_split(ybwc_all_splits == 1 && ybwc_all_fail_high == 1 && ybwc_all_after_cut_split_sum == 30,
        "all-split diagnostics include ordinary splits");
    require_all_split(all_split_count == 0, "ordinary diagnostics remain separate from early diagnostics");
    Ybwc_split_point ordinary_low(10, 11, -64, -1, false);
    ordinary_low.add_move(0);
    ordinary_low.record_early_nodes(1, 50, 9);
    require_all_split(ordinary_low.collect_early_stats() == 9, "retain nested waste without a local cutoff");
    all_split_reset_stats();
    require_all_split(ybwc_all_splits == 0 && ybwc_all_fail_high == 0 && ybwc_all_after_cut_split_sum == 0,
        "reset all-split counters");
}
