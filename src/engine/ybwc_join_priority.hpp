/* Egaroucid Project. SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "ybwc_split_point.hpp"

// The caller holds node's mutex. Never retain a pointer after releasing its
// parent lock unless a worker has actually been admitted to that split.
template <typename Visit>
inline Ybwc_split_point *ybwc_visit_descendants_locked(Ybwc_split_point &node, int levels, Visit &visit) {
    for (auto *child = node.first_child_locked(); child; child = child->next_sibling_locked()) {
        std::lock_guard lock(child->mutex());
        if (visit(*child)) return child;
    }
    if (levels <= 1) return nullptr;
    for (auto *child = node.first_child_locked(); child; child = child->next_sibling_locked()) {
        std::lock_guard lock(child->mutex());
        if (auto *found = ybwc_visit_descendants_locked(*child, levels - 1, visit)) return found;
    }
    return nullptr;
}

// First scan records only an integer rank, not a split pointer. The second
// scan rechecks eligibility under the same parent-before-child locks and
// admits a worker before returning a pointer. If the best rank disappeared,
// try the lower ranks; equal ranks retain the established traversal order.
#if EGAROUCID_YBWC_JOIN_PRIORITY
template <typename Scan, typename Limit, typename Eligible, typename Claim>
inline Ybwc_split_point *ybwc_choose_priority(Scan &scan, Limit &limit, Eligible &eligible, Claim &claim) {
    int best = -1;
    auto rank = [&](Ybwc_split_point &split) {
        if (split.can_admit_joiner_locked(limit(split)) && eligible(split.join_context()))
            best = std::max(best, split.join_rank());
        return false;
    };
    scan(rank);
    for (int wanted = best; wanted >= 0; --wanted) {
        auto admit = [&](Ybwc_split_point &split) {
            return split.join_rank() == wanted && split.try_admit_joiner_locked(limit(split), claim);
        };
        if (auto *found = scan(admit)) return found;
    }
    return nullptr;
}
#endif
