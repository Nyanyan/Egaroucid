/*
    Ten-move prediction regressions (#673). Run from the repository root:
    g++ -O2 -std=c++20 -march=native -pthread src/tools/diagnostics/test_endgame_prediction.cpp -o build/test_endgame_prediction.exe
    build/test_endgame_prediction.exe
*/
#include <cassert>
#include <thread>
#include "../../gui/function/endgame_prediction.hpp"

using namespace endgame_prediction;

// Independent full search for level 1's last two empties, including passes.
int exact_score(Board board, bool passed = false) {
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
int score_moves(Board board, uint64_t legal, std::array<int, HW2>& scores) {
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
void enumerate_games(Board board, int player, int max_loss, int spent, Result& result, int depth = 0) {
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

int main() {
    bit_init();
    mobility_init();
    flip_init();
    if (!evaluate_init("bin/resources/eval.egev2", "bin/resources/eval_move_ordering_end.egev", false)) return 1;

    std::atomic<bool> cancelled{false};
    Result threshold;
    assert(threshold.predicted_color(0) == VACANT);
    threshold.samples = 10000;
    threshold.black[0] = 6999;
    threshold.white[1] = 6999;
    assert(threshold.predicted_color(0) == VACANT && threshold.predicted_color(1) == VACANT);
    threshold.black[0]++;
    threshold.white[1]++;
    assert(threshold.predicted_color(0) == BLACK && threshold.predicted_color(1) == WHITE);
    const Board pass{2, ~3ULL};
    assert(!pass.get_legal() && !Board(pass.opponent, pass.player).is_end());
    auto forced = calculate(pass, BLACK, cancelled);
    assert(forced.samples == 1 && forced.exhausted);
    for (int cell = 0; cell < HW2; ++cell) assert(forced.predicted_color(cell) == WHITE);
    auto ended = calculate(Board{255, 0}, BLACK, cancelled);
    assert(ended.samples == 1 && ended.exhausted);
    assert(ended.predicted_color(0) == BLACK && ended.predicted_color(8) == VACANT);

    const Board late("B-BBW--B-BBWWWBB--WWWWWBBWBBWWBBWWBBWWBBWBBWB--BWWBBWBW-WWWWWWB-B");
    for (auto [loss, count] : {std::pair{1, 4}, {2, 42}, {4, 204}, {6, 640}, {10, 4159}}) {
        Result oracle;
        enumerate_games(late, BLACK, loss, 0, oracle);
        assert(oracle.samples == count);
        Simulation simulation(late, BLACK, loss);
        const auto first = simulation.run(cancelled, 3);
        assert(first.samples == 3 && !first.complete());
        const auto finished = simulation.run(cancelled);
        assert(finished.exhausted && finished.samples == count);
        assert(finished.black == oracle.black && finished.white == oracle.white);
        assert(simulation.run(cancelled).samples == finished.samples);
        std::cout << "Loss " << loss << ": " << finished.samples << " of " << count << " games\n";
    }
    assert(calculate(late, BLACK, cancelled).samples == 204);

    std::mt19937 rng(673);
    Board initial;
    initial.reset();
    // With one disc of loss per move the entire opening fits under the sample cap.
    // The oracle stops at ten placements even if the board is still playable.
    Result opening;
    enumerate_games(initial, BLACK, 1, 0, opening);
    const auto short_run = Simulation(initial, BLACK, 1).run(cancelled);
    assert(opening.samples == 712 && short_run.exhausted && short_run.samples == opening.samples);
    assert(short_run.black == opening.black && short_run.white == opening.white);
    // A forced pass must not consume a placement.
    Board passing{0x8870717f3f777b01ULL, 0x00008080c08884feULL};
    assert(!passing.get_legal() && !passing.is_end());
    Result after_pass;
    enumerate_games(passing, WHITE, 1, 0, after_pass);
    const auto passed = Simulation(passing, WHITE, 1).run(cancelled);
    assert(passed.exhausted && passed.samples == 18 && passed.samples == after_pass.samples);
    assert(passed.black == after_pass.black && passed.white == after_pass.white);
    int boundary = 0, excluded = 0, endgames = 0;
    for (int trial = 0; trial < 128; ++trial) {
        Board board = initial;
        while (board.check_pass()) {
            uint64_t legal = board.get_legal();
            std::array<int, HW2> losses, scores;
            const auto candidates = candidate_moves(board, legal, MAX_LOSS, &losses);
            const auto best_only = candidate_moves(board, legal, 0);
            const int best = score_moves(board, legal, scores);
            uint64_t moves = legal;
            for (auto cell = first_bit(&moves); moves; cell = next_bit(&moves)) {
                const int loss = best - scores[cell];
                boundary += loss == MAX_LOSS;
                excluded += loss > MAX_LOSS;
                assert(bool(candidates & (1ULL << cell)) == (loss <= MAX_LOSS));
                assert(bool(best_only & (1ULL << cell)) == (loss == 0));
                if (loss <= MAX_LOSS) assert(losses[cell] == loss);
            }
            endgames += board.n_discs() == 62 && pop_count_ull(legal) == 2;
            int skip = rng() % pop_count_ull(legal);
            while (skip-- > 0) legal &= legal - 1;
            Flip flip;
            calc_flip(&flip, &board, first_bit(&legal));
            board.move_board(&flip);
        }
    }
    assert(boundary && excluded && endgames);
    const auto start = tim();
    const auto black = calculate(initial, BLACK, cancelled);
    std::cout << "Opening: " << tim() - start << " ms for " << black.samples << " samples\n";
    const auto white = calculate(initial, WHITE, cancelled);
    assert(black.samples == SAMPLES && white.samples == SAMPLES);
    int occupied = 0;
    for (int cell = 0; cell < HW2; ++cell) {
        assert(black.black[cell] == white.white[cell] && black.white[cell] == white.black[cell]);
        occupied += black.black[cell] + black.white[cell];
        assert(black.black[cell] + black.white[cell] <= SAMPLES);
    }
    assert(occupied == 14 * SAMPLES);
    cancelled = true;
    assert(calculate(initial, BLACK, cancelled).samples == 0);
    Cache cache;
    assert(cache.get(initial, BLACK, false).samples == 0);
    auto wait_for = [&](Board board, int samples) {
        const auto deadline = tim() + 10000;
        Result snapshot;
        do {
            auto next = cache.get(board, BLACK, true);
            assert(next.samples >= snapshot.samples && next.samples <= SAMPLES);
            snapshot = next;
            std::this_thread::yield();
        } while (snapshot.samples < samples && tim() < deadline);
        assert(snapshot.samples >= samples);
        return snapshot;
    };
    const auto partial = wait_for(initial, UPDATE_INTERVAL);
    assert(partial.samples < SAMPLES && partial.samples % UPDATE_INTERVAL == 0);
    cache.stop();
    const auto paused = cache.get(initial, BLACK, false);
    assert(paused.samples >= partial.samples && paused.samples < SAMPLES);
    const auto resumed = wait_for(initial, SAMPLES);
    assert(resumed.black == black.black && resumed.white == black.white);
    const auto cached = wait_for(pass, 1);
    assert(cached.complete() && cached.samples == 1 && cached.predicted_color(0) == WHITE);
    assert(cache.get(pass, WHITE, false).samples == 0);
    wait_for(initial, UPDATE_INTERVAL);
    assert(cache.get(pass, BLACK, false).samples == 0);
    std::cout << "Partial: " << partial.samples << ", paused: " << paused.samples
              << ", resumed: " << resumed.samples << " (matches uninterrupted run)\n";
    std::cout << "PASS: " << boundary << " moves at " << MAX_LOSS << ", " << excluded << " above " << MAX_LOSS << ", "
              << endgames << " two-choice endgames, pass, game over, colors, cancellation\n";
}
