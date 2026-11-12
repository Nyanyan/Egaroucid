// Production NNUE flags; run with cwd=bin. GPL-3.0-or-later.
#include <cstring>
#include <stdexcept>
#include "../../engine/ai.hpp"

uint64_t random_state = 0x57365a9bbULL;
uint64_t random_word() {
    random_state ^= random_state << 13;
    random_state ^= random_state >> 7;
    random_state ^= random_state << 17;
    return random_state;
}
int choose(uint64_t legal) {
    int skip = random_word() % pop_count_ull(legal);
    while (skip--) legal &= legal - 1;
    return first_bit(&legal);
}
void require(bool ok) { if (!ok) throw std::runtime_error("compact copy state differs"); }
uint64_t comparisons = 0, passes = 0, pending = 0;
void compare(Search a, Search b) {
    require(a.board == b.board && a.eval.feature_idx == b.eval.feature_idx);
    const auto i = a.eval.feature_idx;
    require(std::memcmp(&a.eval.features[i], &b.eval.features[i], sizeof(Eval_features)) == 0);
#ifdef EGAROUCID_NNUE_OWN_LANES
    if (!a.eval.nnue_valid[i]) ++pending;
    nnue_ensure_lanes(&a.eval); nnue_ensure_lanes(&b.eval);
    require(std::memcmp(&a.eval.nnue_lanes[i], &b.eval.nnue_lanes[i], sizeof(a.eval.nnue_lanes[i])) == 0);
    require(std::memcmp(&a.eval.nnue_occ[i], &b.eval.nnue_occ[i], sizeof(a.eval.nnue_occ[i])) == 0);
    require(a.eval.nnue_pass_parity == b.eval.nnue_pass_parity);
#endif
    ++comparisons;
}
int main() {
    bit_init(); mobility_init(); flip_init(); move_ordering_init();
    require(evaluate_init("resources/eval.egev2", "resources/eval_move_ordering_end.egev", false));
    for (int game = 0; game < 64; ++game) {
        Board board; board.reset();
        Search trajectory(&board, MPC_74_LEVEL, false, false);
        bool passed = false;
        while (trajectory.n_discs < 63) {
            Search compact;
            std::memset(&compact.eval, 0xCD, sizeof(compact.eval));
            ybwc_copy_search(&compact, trajectory);
            Search full = trajectory;
            compare(full, compact);
            // Two siblings, pending NNUE chains, nested copies, pass/undo,
            // and undo back to (but never below) the helper's starting ply.
            for (int sibling = 0; sibling < 2; ++sibling) {
                uint64_t legal = full.board.get_legal();
                if (!legal) {
                    full.pass(); compact.pass(); ++passes; compare(full, compact);
                    full.pass(); compact.pass(); compare(full, compact);
                    continue;
                }
                Flip flip; calc_flip(&flip, &full.board, choose(legal));
                full.move(&flip); compact.move(&flip); compare(full, compact);
                Search nested;
                std::memset(&nested.eval, 0xA7, sizeof(nested.eval));
                ybwc_copy_search(&nested, compact); compare(full, nested);
                full.pass(); compact.pass(); ++passes; compare(full, compact);
                full.pass(); compact.pass();
                full.undo(&flip); compact.undo(&flip); compare(full, compact);
            }
            uint64_t legal = trajectory.board.get_legal();
            if (!legal) {
                if (passed) break;
                trajectory.pass(); ++passes; passed = true; continue;
            }
            passed = false;
            Flip flip; calc_flip(&flip, &trajectory.board, choose(legal));
            trajectory.move(&flip);
#ifdef EGAROUCID_NNUE_OWN_LANES
            // Materialize at varying intervals to exercise anchors far below
            // the split ply as well as already materialized current slots.
            if (random_word() % 7 == 0) nnue_ensure_lanes(&trajectory.eval);
#endif
        }
    }
    require(comparisons > 10000 && pending > 1000 && passes > 1000);
    std::cout << "PASS compact NNUE copy comparisons " << comparisons << " pending " << pending << " passes " << passes << '\n';
}
