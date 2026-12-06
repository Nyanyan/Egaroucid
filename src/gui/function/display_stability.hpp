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

constexpr int DISPLAY_STABILITY_MAX_EMPTIES = 10;
constexpr uint64_t DISPLAY_STABILITY_MAX_NODES = 2000000;
constexpr int DISPLAY_STABILITY_MAX_MSEC = 250;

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

inline uint64_t calc_display_stability_rules(Board board) {
    const uint64_t occupied = board.player | board.opponent;
    const uint64_t proven = display_stability_leaf_rules(board);
    const uint64_t empty = ~occupied;
    if (proven == occupied || (empty & (empty - 1)) == 0) {
        return proven;
    }
    uint64_t legal = board.get_legal();
    if (legal == 0) {
        board.pass();
        legal = board.get_legal();
    }
    // Strengthen the geometric rules with actual legal moves: a current disc
    // is stable if EVERY next move leaves it unflipped and provably stable.
    // This also handles forced moves/passes and lines that must become full.
    uint64_t stable = occupied;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        Flip flip;
        calc_flip(&flip, &board, cell);
        stable &= ~flip.flip & display_stability_leaf_rules(board.move_copy(&flip));
        if ((stable & ~proven) == 0) {
            break;
        }
    }
    return proven | stable;
}

struct Display_stability_result {
    uint64_t stable;
    bool exact;
    uint64_t nodes;
};

class Display_stability_search {
private:
    const std::atomic<bool>& cancelled;
    const uint64_t max_nodes;
    const std::chrono::steady_clock::time_point deadline;
    uint64_t nodes = 0;

    // Like clog search, traverse legal moves and passes, but only use Board's
    // bit operations. No evaluation, score pruning, TT, or global search state.
    // Remove a disc on its FIRST flip, even if a later move restores its color.
    bool visit(Board board, uint64_t& candidates, bool passed = false) {
        if (cancelled.load(std::memory_order_relaxed) || nodes >= max_nodes) {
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
            uint64_t max_nodes_ = DISPLAY_STABILITY_MAX_NODES,
            int max_msec = DISPLAY_STABILITY_MAX_MSEC)
        : cancelled(cancelled_), max_nodes(max_nodes_),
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
        const bool complete = visit(board, candidates);
        // An interrupted traversal proves nothing about the surviving candidates.
        return {proven | (complete ? candidates : 0), complete, nodes};
    }
};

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
                    entry.searched = true; // Also cache a budget-limited attempt.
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
            const uint64_t stable = calc_display_stability_rules(board);
            entries.push_back({board, stable, board.n_discs() >= HW2 - 1 || stable == (board.player | board.opponent) ||
                HW2 - board.n_discs() > DISPLAY_STABILITY_MAX_EMPTIES});
            it = entries.end() - 1;
        }
        if (allow_search && !it->searched && !future.valid()) {
            searching_board = board;
            cancelled.store(false, std::memory_order_relaxed);
            const uint64_t proven = it->stable;
            future = std::async(std::launch::async, [this, board, proven]() {
                return Display_stability_search(cancelled).run(board, proven);
            });
        }
        return it->stable;
    }
};
