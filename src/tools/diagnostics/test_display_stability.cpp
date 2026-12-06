/*
    Display-only stability regression tests (#670).
    Run from the repository root (no evaluation files or Siv3D needed):
    g++ -O2 -std=c++20 -march=native -pthread src/tools/diagnostics/test_display_stability.cpp -o build/test_display_stability.exe
    build/test_display_stability.exe
    Add -DHAS_NO_AVX2 to test the Generic build.
*/
#include <array>
#include <random>
#include <stdexcept>
#include <thread>
#include "../../gui/function/display_stability.hpp"

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Independent array-based rules: deliberately do not use engine move/flip code.
using Cells = std::array<int, 64>;

uint64_t reference_flips(const Cells& cells, int player, int cell) {
    if (cells[cell] != -1) return 0;
    uint64_t flips = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int x = cell % 8 + dx, y = cell / 8 + dy;
            uint64_t ray = 0;
            while (0 <= x && x < 8 && 0 <= y && y < 8 && cells[y * 8 + x] == 1 - player) {
                ray |= 1ULL << (y * 8 + x);
                x += dx;
                y += dy;
            }
            if (0 <= x && x < 8 && 0 <= y && y < 8 && cells[y * 8 + x] == player) flips |= ray;
        }
    }
    return flips;
}

uint64_t reference_ever_flipped(const Cells& cells, int player, bool passed = false) {
    uint64_t flipped = 0;
    bool moved = false;
    for (int cell = 0; cell < 64; ++cell) {
        const uint64_t flips = reference_flips(cells, player, cell);
        if (!flips) continue;
        moved = true;
        Cells child = cells;
        child[cell] = player;
        for (int i = 0; i < 64; ++i) {
            if (flips & (1ULL << i)) child[i] = player;
        }
        flipped |= flips | reference_ever_flipped(child, 1 - player);
    }
    if (!moved && !passed) flipped |= reference_ever_flipped(cells, 1 - player, true);
    return flipped;
}

uint64_t reference_stable(Board board) {
    Cells cells;
    for (int i = 0; i < 64; ++i) {
        cells[i] = (board.player & (1ULL << i)) ? 0 : (board.opponent & (1ULL << i)) ? 1 : -1;
    }
    return (board.player | board.opponent) & ~reference_ever_flipped(cells, 0);
}

uint64_t wait_for_stability(Display_stability_cache& cache, Board board, uint64_t expected) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    uint64_t result;
    do {
        result = cache.get(board);
        if (result == expected) return result;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    return result;
}

int main() {
    try {
        bit_init();
        mobility_init();
        flip_init();
        stability_init();
        std::atomic<bool> cancelled{false};
        Board initial;
        initial.reset();
        require(calc_display_stability_rules(initial) == 0, "Initial discs are not stable");
        const Board ended{0x00000000000000FFULL, 0};
        require(calc_display_stability_rules(ended) == ended.player, "Double pass with empty squares must mark every disc");
        require(calc_display_stability_rules(Board{0, 0}) == 0, "Empty board must not mark empty cells");

        // Some discs return to their original color in EVERY terminal position,
        // but flip along the way. They must not be displayed as stable.
        Board flip_back{0x7f0305474d7b7908ULL, 0x80fcfab8928486e7ULL};
        constexpr uint64_t FLIP_BACK_STABLE = 0xffdbd7cfcfafc7e7ULL;
        require(reference_stable(flip_back) == FLIP_BACK_STABLE, "Flip-back fixture changed");
        require(calc_display_stability_rules(flip_back) == 0xffcbc7cfcdabc7e7ULL,
            "Legal-move rules must improve the geometric stability mask");
        require(Display_stability_search(cancelled).run(flip_back, calc_display_stability_rules(flip_back)).stable == FLIP_BACK_STABLE,
            "Discs that flip back must remain unmarked");

        std::mt19937 random(670);
        int checked = 0, rule_improvements = 0, exact_improvements = 0, passes = 0;
        Board fixture{0, 0};
        for (int game = 0; game < 180; ++game) {
            Board board;
            board.reset();
            for (;;) {
                const int empties = HW2 - board.n_discs();
                if (empties <= 6) {
                    const uint64_t expected = reference_stable(board);
                    const uint64_t rules = calc_display_stability_rules(board);
                    const uint64_t old = calc_stability_bits(&board);
                    require((old & ~rules) == 0, "Display rules lost previously proven discs");
                    require((rules & ~expected) == 0, "Rule-based display marked a flippable disc");
                    const auto exact = Display_stability_search(cancelled).run(board, rules);
                    require(exact.exact && exact.stable == expected, "Bitboard search disagrees with exhaustive array oracle");
                    if (rules != old) ++rule_improvements;
                    if (expected != rules) {
                        ++exact_improvements;
                        fixture = board;
                    }
                    ++checked;
                }
                uint64_t legal = board.get_legal();
                if (!legal) {
                    board.pass();
                    legal = board.get_legal();
                    if (!legal) break;
                    if (empties <= 6) ++passes;
                    continue; // Also verify the position after a forced pass.
                }
                int choice = random() % pop_count_ull(legal);
                uint_fast8_t cell = first_bit(&legal);
                while (choice--) cell = next_bit(&legal);
                Flip flip;
                calc_flip(&flip, &board, cell);
                board.move_board(&flip);
            }
        }
        require(rule_improvements > 0, "Fixtures must exercise stronger rules");
        require(exact_improvements > 0, "Fixtures must exercise additional search proofs");
        require(passes > 0, "Fixtures must exercise forced passes");

        const uint64_t rules = calc_display_stability_rules(fixture);
        const uint64_t expected = reference_stable(fixture);
        cancelled.store(true);
        const auto stopped = Display_stability_search(cancelled).run(fixture, rules);
        require(!stopped.exact && stopped.stable == rules, "Cancellation must not promote unproven candidates");
        cancelled.store(false);
        const auto limited = Display_stability_search(cancelled, 1).run(fixture, rules);
        require(!limited.exact && limited.stable == rules, "Node limit must keep only proven discs");
        const auto expired = Display_stability_search(cancelled, DISPLAY_STABILITY_MAX_NODES, -1).run(fixture, rules);
        require(!expired.exact && expired.stable == rules, "Deadline must keep only proven discs");
        const auto opening = Display_stability_search(cancelled).run(initial, 0);
        require(!opening.exact && opening.nodes == 0 && opening.stable == 0, "Do not enumerate early-game positions");

        // Display analysis remains independent of engine cancellation and does
        // not change the source board. Cache navigation must discard old jobs.
        global_searching = false;
        Display_stability_cache cache;
        require(cache.get(fixture, false) == rules, "Paused display must still show rules");
        cache.get(fixture);
        require(cache.get(initial) == 0, "Navigation displayed a stale result");
        cache.stop();
        require(wait_for_stability(cache, fixture, expected) == expected, "Cancelled position did not restart");
        require(cache.get(initial) == 0, "Cached result leaked to another position");
        require(cache.get(fixture, false) == expected, "Revisited position lost its cached proof");
        const Board turn_sensitive{0x80fcfab8928482e3ULL, 0x7f0305474d7b7d08ULL};
        const Board reversed{turn_sensitive.opponent, turn_sensitive.player};
        require(reference_stable(turn_sensitive) == 0xffdbd78f8f8fc1e3ULL &&
            reference_stable(reversed) == 0xffdbd78f8d8bc1e3ULL, "Turn-sensitive fixture changed");
        require(wait_for_stability(cache, turn_sensitive, 0xffdbd78f8f8fc1e3ULL) == 0xffdbd78f8f8fc1e3ULL,
            "Original side-to-move result differs");
        require(wait_for_stability(cache, reversed, 0xffdbd78f8d8bc1e3ULL) == 0xffdbd78f8d8bc1e3ULL,
            "Cache must distinguish the side to move");
        {
            Display_stability_cache closing;
            closing.get(fixture); // Destructor cancels/joins an outstanding task.
        }
        require(!global_searching, "Display search changed engine cancellation state");
        std::cout << "PASS: " << checked << " positions agree with the independent exhaustive oracle; "
            << rule_improvements << " rule improvements, " << exact_improvements << " search improvements, "
            << passes << " forced passes; cancellation, budgets and cache lifetime verified\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
