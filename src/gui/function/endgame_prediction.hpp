/*
    Egaroucid Project

    @file endgame_prediction.hpp
        Display-only prediction of final disc colors (#673)
    @date 2026
    @license GPL-3.0-or-later
*/

#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <random>
#include "../../engine/evaluate.hpp"
#include "../../engine/level.hpp"

namespace endgame_prediction {
    constexpr int SAMPLES = 512;
    constexpr int MAX_LOSS = 10;
    static_assert(level_definition[1].mid_lookahead == 1 && level_definition[1].complete0 == 2);

    // Count colors separately. Games ending with an empty square still count
    // towards the denominator, but neither color gets that square.
    struct Result {
        std::array<int, HW2> black{};
        std::array<int, HW2> white{};
        int samples = 0;

        int predicted_color(int cell) const {
            if (samples == 0) return VACANT;
            if (black[cell] * 10 >= 7 * samples) return BLACK;
            if (white[cell] * 10 >= 7 * samples) return WHITE;
            return VACANT;
        }
    };

    // After a candidate move at two empties, only one square remains.
    inline int last_score(Board board) {
        uint64_t empty = ~(board.player | board.opponent);
        const auto cell = first_bit(&empty);
        Flip flip;
        calc_flip(&flip, &board, cell);
        if (flip.flip) {
            return board.move_copy(&flip).score_player();
        }
        board.pass();
        calc_flip(&flip, &board, cell);
        return flip.flip ? -board.move_copy(&flip).score_player() : board.score_player();
    }

    // Evaluate all moves in one level-1 pass, independent of the game AI,
    // book, shared random generator and transposition table.
    inline uint64_t candidate_moves(Board board, uint64_t legal, int max_loss = MAX_LOSS) {
        if ((legal & (legal - 1)) == 0) {
            return legal;
        }
        Search search(&board);
        std::array<int, HW2> scores;
        int best = -SCORE_MAX;
        uint64_t remaining = legal;
        for (auto cell = first_bit(&remaining); remaining; cell = next_bit(&remaining)) {
            Flip flip;
            calc_flip(&flip, &board, cell);
            search.move(&flip);
            const int score = search.n_discs == HW2 - 1 ? last_score(search.board) : -mid_evaluate_diff(&search);
            search.undo(&flip);
            scores[cell] = score;
            best = std::max(best, score);
        }
        uint64_t candidates = 0;
        for (auto cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
            if (scores[cell] >= best - max_loss) {
                candidates |= 1ULL << cell;
            }
        }
        return candidates;
    }

    inline Result calculate(Board root, int root_player, const std::atomic<bool>& cancelled) {
        // Reopening a position should reproduce its shades.
        std::seed_seq seed{uint32_t(root.player), uint32_t(root.player >> 32),
                           uint32_t(root.opponent), uint32_t(root.opponent >> 32)};
        std::mt19937 rng(seed);
        Result result;
        for (int sample = 0; sample < SAMPLES; ++sample) {
            Board board = root;
            int player = root_player;
            while (true) {
                if (cancelled.load(std::memory_order_relaxed)) {
                    return {};
                }
                uint64_t legal = board.get_legal();
                if (!legal) {
                    board.pass();
                    player ^= 1;
                    legal = board.get_legal();
                    if (!legal) {
                        break;
                    }
                }
                uint64_t candidates = candidate_moves(board, legal);
                int skip = std::uniform_int_distribution<int>(0, pop_count_ull(candidates) - 1)(rng);
                while (skip-- > 0) {
                    candidates &= candidates - 1;
                }
                Flip flip;
                calc_flip(&flip, &board, first_bit(&candidates));
                board.move_board(&flip);
                player ^= 1;
            }
            const uint64_t white = player == WHITE ? board.player : board.opponent;
            const uint64_t black = player == BLACK ? board.player : board.opponent;
            for (int cell = 0; cell < HW2; ++cell) {
                result.white[cell] += int((white >> cell) & 1);
                result.black[cell] += int((black >> cell) & 1);
            }
            ++result.samples;
        }
        return result;
    }

    // Keep the completed prediction while the position is unchanged. The
    // bitboards are relative to the turn, so also key by the absolute color.
    class Cache {
        Board board{0, 0};
        int player = -1;
        Result result;
        std::atomic<bool> cancelled{false};
        std::future<Result> job;

    public:
        ~Cache() {
            stop();
        }

        void stop() {
            if (job.valid()) {
                cancelled.store(true, std::memory_order_relaxed);
                job.get();
            }
        }

        const Result* get(Board current, int turn, bool allow_search) {
            if (current != board || turn != player) {
                stop();
                board = current;
                player = turn;
                result = {};
            }
            if (job.valid() && job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                result = job.get();
            }
            if (result.samples) {
                return &result;
            }
            if (allow_search && !job.valid()) {
                cancelled.store(false, std::memory_order_relaxed);
                job = std::async(std::launch::async, calculate, current, turn, std::cref(cancelled));
            }
            return nullptr;
        }
    };
}
