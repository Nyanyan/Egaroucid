// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../../gui/function/endgame_prediction.hpp"

namespace prediction_oracle {
using endgame_prediction::Result;

// Independent full search for level 1's last two empties, including passes.
inline int exact_score(Board board, bool passed = false) {
    uint64_t legal = board.get_legal();
    if (!legal) {
        if (passed) return board.score_player();
        board.pass();
        return -exact_score(board, true);
    }
    int best = -SCORE_MAX;
    for (auto cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        Flip flip;
        calc_flip(&flip, &board, cell);
        best = std::max(best, -exact_score(board.move_copy(&flip)));
    }
    return best;
}

// Score each child from scratch, independently of the simulation's move filter.
inline int score_moves(Board board, uint64_t legal, std::array<int, HW2>& scores) {
    int best = -SCORE_MAX;
    for (auto cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        Flip flip;
        calc_flip(&flip, &board, cell);
        Board child = board.move_copy(&flip);
        scores[cell] = board.n_discs() >= 62 ? -exact_score(child) : -mid_evaluate(&child);
        best = std::max(best, scores[cell]);
    }
    return best;
}

// Traverse each legal prefix once, counting transpositions separately.
inline void enumerate_games(Board board, int player, int max_loss, int spent, Result& result, int depth = 0) {
    uint64_t legal = board.get_legal();
    if (!legal) {
        board.pass();
        player ^= 1;
        legal = board.get_legal();
    }
    if (!legal || depth == 10) {
        int cells[HW2];
        board.translate_to_arr(cells, player);
        for (int i = 0; i < HW2; ++i) {
            result.black[HW2_M1 - i] += cells[i] == BLACK;
            result.white[HW2_M1 - i] += cells[i] == WHITE;
        }
        ++result.samples;
        return;
    }
    std::array<int, HW2> scores;
    const int best = score_moves(board, legal, scores);
    for (auto cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        const int loss = best - scores[cell];
        if (loss > max_loss || spent + loss > 2 * max_loss) continue;
        Flip flip;
        calc_flip(&flip, &board, cell);
        enumerate_games(board.move_copy(&flip), player ^ 1, max_loss, spent + loss, result, depth + 1);
    }
}
} // namespace prediction_oracle
