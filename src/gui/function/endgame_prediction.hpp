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
#include <future>
#include <mutex>
#include <random>
#include "../../engine/evaluate.hpp"
#include "../../engine/level.hpp"

namespace endgame_prediction {
    constexpr int SAMPLES = 10000;
    constexpr int UPDATE_INTERVAL = 100;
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

    class Simulation {
        Board root;
        int root_player;
        std::mt19937 rng;
        Result result;

        void play_game(Board board, int player) {
            while (true) {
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

    public:
        Simulation(Board position, int turn) : root(position), root_player(turn) {
            std::seed_seq seed{uint32_t(root.player), uint32_t(root.player >> 32),
                               uint32_t(root.opponent), uint32_t(root.opponent >> 32)};
            rng.seed(seed);
        }

        bool matches(Board position, int turn) const {
            return root == position && root_player == turn;
        }

        // Stop between games so resuming preserves both counts and RNG state.
        Result run(const std::atomic<bool>& cancelled, int target = SAMPLES) {
            while (result.samples < target && !cancelled.load(std::memory_order_relaxed)) {
                play_game(root, root_player);
            }
            return result;
        }
    };

    inline Result calculate(Board root, int player, const std::atomic<bool>& cancelled) {
        return Simulation(root, player).run(cancelled);
    }

    // Publish snapshots while the worker accumulates games. The
    // bitboards are relative to the turn, so also key by the absolute color.
    class Cache {
        Simulation simulation{Board{0, 0}, -1};
        std::mutex mutex;
        Result latest;
        std::atomic<bool> cancelled{false};
        std::future<void> job;

        void run() {
            int samples = latest.samples;
            while (samples < SAMPLES && !cancelled.load(std::memory_order_relaxed)) {
                const auto batch = simulation.run(cancelled, std::min(SAMPLES, samples + UPDATE_INTERVAL));
                samples = batch.samples;
                std::lock_guard lock(mutex);
                latest = batch;
            }
        }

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

        Result get(Board current, int turn, bool allow_search) {
            if (!simulation.matches(current, turn)) {
                stop();
                simulation = Simulation(current, turn);
                latest = {};
            }
            if (allow_search && !job.valid() && latest.samples < SAMPLES) {
                cancelled.store(false, std::memory_order_relaxed);
                job = std::async(std::launch::async, &Cache::run, this);
            }
            std::lock_guard lock(mutex);
            return latest;
        }
    };
}
