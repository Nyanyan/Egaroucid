// clang++ -O2 -pthread -std=c++20 test_ybwc_join_priority.cpp -o <test executable>
#define EGAROUCID_YBWC_JOIN_PRIORITY 1
#include <stdexcept>
#include "../../engine/ybwc_join_priority.hpp"

void check_priority(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    Ybwc_split_point root(0, 1, -64, -1, false);
    Ybwc_split_point shallow(0, 1, -64, -1, false);
    Ybwc_split_point deep_cut(0, 1, -64, -1, false);
    Ybwc_split_point deep_all(0, 1, -64, -1, false);
    Ybwc_split_point too_deep(0, 1, -64, -1, false);
    int context = 0;
    for (auto *s : {&shallow, &deep_cut, &deep_all, &too_deep}) {
        s->set_join_context(&context, 0);
        s->add_move(0);
        s->add_move(1);
    }
    shallow.set_join_priority(7, true);
    deep_cut.set_join_priority(12, false);
    deep_all.set_join_priority(12, true);
    too_deep.set_join_priority(20, true);
    deep_all.link_to(&root);
    deep_cut.link_to(&root);
    shallow.link_to(&root); // registration traversal starts at the shallow split
    too_deep.link_to(&deep_all);
    int levels = 1;
    auto scan = [&](auto &visit) {
        std::lock_guard lock(root.mutex());
        return ybwc_visit_descendants_locked(root, levels, visit);
    };
    auto limit = [](const Ybwc_split_point &) { return 2; };
    auto eligible = [](const void *) { return true; };
    auto claim = [](const void *) { return true; };
    auto choose = [&] { return ybwc_choose_priority(scan, limit, eligible, claim); };
    auto *chosen = choose();
    check_priority(chosen == &deep_all, "depth first, ALL at equal depth, preserve level limit");
    check_priority(choose() == &deep_cut, "preserve worker cap on the preferred split");
    deep_cut.worker_done(0);
    deep_all.worker_done(0);
    levels = 2;
    chosen = choose();
    check_priority(chosen == &too_deep, "consider eligible grandchildren within level limit");
    chosen->worker_done(0);
    auto reject_all = [](const void *) { return false; };
    check_priority(ybwc_choose_priority(scan, limit, reject_all, claim) == nullptr, "skip unavailable pool context");
    levels = 1;
    bool removed = false;
    auto changing_scan = [&](auto &visit) {
        auto *found = scan(visit);
        if (!removed) { deep_all.cancel(); removed = true; }
        return found;
    };
    chosen = ybwc_choose_priority(changing_scan, limit, eligible, claim);
    check_priority(chosen == &deep_cut, "recheck a preferred split cancelled between scans");
    chosen->worker_done(0);
    for (auto *s : {&too_deep, &shallow, &deep_cut, &deep_all}) {
        s->unlink();
        s->wait_retired();
    }
}
