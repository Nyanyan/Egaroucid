/*
    Egaroucid Project

    @file display_stability.hpp
        Stable discs for display only (#670). Never used for search cutoffs.
    @date 2026
    @license GPL-3.0-or-later
*/

#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <vector>
#include "../../engine/evaluate.hpp"
#include "../../engine/stability.hpp"

constexpr int DISPLAY_STABILITY_MAX_EMPTIES = 11;
constexpr int DISPLAY_STABILITY_MAX_MSEC = 150;
constexpr int DISPLAY_STABILITY_RULE_DEPTH = 7;

// Precondition: at most one empty square. Only the side to move can fill it;
// try the opponent only after a pass. Zero flips for both sides means game over.
inline uint64_t display_stability_last_flips(Board board, uint64_t empty) {
    if (empty == 0) {
        return 0;
    }
    const uint_fast8_t cell = first_bit(&empty);
    Flip flip;
    calc_flip(&flip, &board, cell);
    if (flip.flip == 0) {
        board.pass();
        calc_flip(&flip, &board, cell);
    }
    return flip.flip;
}

inline uint64_t display_stability_leaf_rules(Board board) {
    const uint64_t occupied = board.player | board.opponent;
    const uint64_t empty = ~occupied;
    if ((empty & (empty - 1)) == 0) {
        return occupied & ~display_stability_last_flips(board, empty);
    }
    if (board.get_legal() == 0 && calc_legal(board.opponent, board.player) == 0) {
        return board.player | board.opponent; // Includes early game over.
    }
    return calc_stability_bits(&board);
}

inline uint64_t display_stability_rule_tree(Board board, uint64_t candidates, int depth,
        const std::atomic<bool>* cancelled) {
    if (cancelled && cancelled->load(std::memory_order_relaxed)) {
        return 0;
    }
    const uint64_t occupied = board.player | board.opponent;
    const uint64_t proven = display_stability_leaf_rules(board) & candidates;
    const uint64_t empty = ~occupied;
    if (depth <= 0 || proven == candidates || (empty & (empty - 1)) == 0) {
        return proven;
    }
    uint64_t legal = board.get_legal();
    if (legal == 0) {
        board.pass();
        legal = board.get_legal();
    }
    // Every continuation must leave a candidate unflipped and provably stable
    // by the horizon. Passes do not consume a move. Only unresolved candidates
    // need further traversal; once none remain, other branches cannot add any.
    uint64_t stable = candidates & ~proven;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        Flip flip;
        calc_flip(&flip, &board, cell);
        stable &= ~flip.flip;
        if (stable == 0) {
            break;
        }
        stable &= display_stability_rule_tree(board.move_copy(&flip), stable, depth - 1, cancelled);
        if (stable == 0) {
            break;
        }
    }
    return proven | stable;
}

inline uint64_t calc_display_stability_rules(Board board, int depth = DISPLAY_STABILITY_RULE_DEPTH,
        const std::atomic<bool>* cancelled = nullptr) {
    return display_stability_rule_tree(board, board.player | board.opponent, depth, cancelled);
}

struct Display_stability_result {
    uint64_t stable;
    bool exact;
    uint64_t nodes;
};

class Display_stability_search {
private:
    const std::atomic<bool>& cancelled;
    const std::chrono::steady_clock::time_point deadline;
    uint64_t nodes = 0;

    // Like clog search, traverse legal moves and passes, but only use Board's
    // bit operations. No evaluation, score pruning, TT, or global search state.
    // Remove a disc on its FIRST flip, even if a later move restores its color.
    bool visit(Board board, uint64_t& candidates, bool passed = false) {
        if (cancelled.load(std::memory_order_relaxed)) {
            return false;
        }
        if ((nodes & 1023) == 0 && std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        ++nodes;
        if (candidates == 0) {
            return true;
        }
        const uint64_t empty = ~(board.player | board.opponent);
        if ((empty & (empty - 1)) == 0) {
            candidates &= ~display_stability_last_flips(board, empty);
            return true;
        }
        uint64_t legal = board.get_legal();
        if (legal == 0) {
            if (passed) {
                return true;
            }
            board.pass();
            return visit(board, candidates, true);
        }
        for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
            Flip flip;
            calc_flip(&flip, &board, cell);
            candidates &= ~flip.flip;
            if (candidates == 0) {
                return true;
            }
            if (!visit(board.move_copy(&flip), candidates)) {
                return false;
            }
        }
        return true;
    }

public:
    Display_stability_search(const std::atomic<bool>& cancelled_,
            int max_msec = DISPLAY_STABILITY_MAX_MSEC)
        : cancelled(cancelled_),
          deadline(std::chrono::steady_clock::now() + std::chrono::milliseconds(max_msec)) {}

    Display_stability_result run(Board board, uint64_t proven) {
        const uint64_t occupied = board.player | board.opponent;
        const uint64_t empty = ~occupied;
        if ((empty & (empty - 1)) == 0) {
            return {occupied & ~display_stability_last_flips(board, empty), true, 0};
        }
        if (proven == occupied) {
            return {proven, true, 0};
        }
        if (HW2 - board.n_discs() > DISPLAY_STABILITY_MAX_EMPTIES) {
            return {proven, false, 0};
        }
        uint64_t candidates = occupied & ~proven;
        const bool complete = visit(board, candidates) && std::chrono::steady_clock::now() < deadline;
        // On cancellation or timeout, discard the traversal's candidates and
        // return only the enhanced rule-based proof supplied by the caller.
        return {proven | (complete ? candidates : 0), complete, nodes};
    }
};

inline Display_stability_result calculate_display_stability(Board board, const std::atomic<bool>& cancelled,
        int max_msec = DISPLAY_STABILITY_MAX_MSEC) {
    // Complete the seven-move rule proof at every game stage. The 150 ms budget
    // applies only to the additional full traversal of eleven-empty endgames.
    const uint64_t rules = calc_display_stability_rules(board, DISPLAY_STABILITY_RULE_DEPTH, &cancelled);
    if (cancelled.load(std::memory_order_relaxed)) {
        return {rules, false, 0};
    }
    return Display_stability_search(cancelled, max_msec).run(board, rules);
}

// Owned by the GUI scene. Results are keyed by BOTH bitboards, including turn,
// so navigating or passing cannot display a result for a different position.
class Display_stability_cache {
private:
    struct Entry {
        Board board;
        uint64_t stable;
        bool searched;
    };
    std::vector<Entry> entries;
    std::atomic<bool> cancelled{false};
    std::future<Display_stability_result> future;
    Board searching_board{0, 0};

    void collect() {
        if (!future.valid() || future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return;
        }
        const auto result = future.get();
        if (!cancelled.load(std::memory_order_relaxed)) {
            for (auto& entry : entries) {
                if (entry.board == searching_board) {
                    entry.stable = result.stable;
                    entry.searched = true; // Also cache a time-limited attempt.
                    break;
                }
            }
        }
    }

public:
    ~Display_stability_cache() {
        stop();
    }

    void stop() {
        cancelled.store(true, std::memory_order_relaxed);
        if (future.valid()) {
            future.get();
        }
    }

    uint64_t get(Board board, bool allow_search = true) {
        if (future.valid() && (board != searching_board || !allow_search)) {
            cancelled.store(true, std::memory_order_relaxed);
        }
        collect();
        auto it = std::find_if(entries.begin(), entries.end(), [&board](const Entry& entry) {
            return entry.board == board;
        });
        if (it == entries.end()) {
            constexpr size_t MAX_ENTRIES = 128;
            if (entries.size() == MAX_ENTRIES) {
                entries.erase(entries.begin());
            }
            // Keep drawing immediately while the seven-move proof runs in the
            // background, including positions with more than eleven empties.
            const uint64_t stable = calc_display_stability_rules(board, 1);
            entries.push_back({board, stable, board.n_discs() >= HW2 - 1 || stable == (board.player | board.opponent)});
            it = entries.end() - 1;
        }
        if (allow_search && !it->searched && !future.valid()) {
            searching_board = board;
            cancelled.store(false, std::memory_order_relaxed);
            future = std::async(std::launch::async, [this, board]() {
                return calculate_display_stability(board, cancelled);
            });
        }
        return it->stable;
    }
};
