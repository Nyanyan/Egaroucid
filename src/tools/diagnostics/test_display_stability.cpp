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

// Independent fixed-depth reference: use array moves and intersect complete
// child masks, without production's candidate filtering. Only the established
// geometric/terminal leaf classifier is shared.
uint64_t reference_rule_tree(const Cells& cells, int player, int depth) {
    Board board{0, 0};
    for (int cell = 0; cell < 64; ++cell) {
        if (cells[cell] == player) board.player |= 1ULL << cell;
        else if (cells[cell] == 1 - player) board.opponent |= 1ULL << cell;
    }
    const uint64_t occupied = board.player | board.opponent;
    const uint64_t proven = display_stability_leaf_rules(board);
    if (depth == 0 || proven == occupied) return proven;
    uint64_t stable = occupied;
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
        stable &= ~flips & reference_rule_tree(child, 1 - player, depth - 1);
        if ((stable & ~proven) == 0) return proven;
    }
    if (!moved) return reference_rule_tree(cells, 1 - player, depth);
    return proven | stable;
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

void check_last_empty() {
    // Both players could play a1, but only the current player's flips count.
    const Board both_legal{0x204ULL, ~0x205ULL};
    require(display_stability_last_flips(both_legal, 1) == 2, "Do not combine both players' final flips");
    require(display_stability_last_flips(Board{both_legal.opponent, both_legal.player}, 1) == 0x200,
        "Last move must respect the side to move");
    require(display_stability_last_flips(Board{~5ULL, 4}, 1) == 2, "Last move after a forced pass differs");
    require(display_stability_last_flips(Board{~1ULL, 0}, 1) == 0, "Double pass must leave all discs stable");
    require(display_stability_leaf_rules(Board{~0ULL, 0}) == ~0ULL, "Full board must avoid an empty-bit lookup");

    std::mt19937_64 random(670);
    std::atomic<bool> cancelled{true};
    Display_stability_cache cache;
    for (int cell = 0; cell < 64; ++cell) {
        const uint64_t empty = 1ULL << cell;
        for (int sample = 0; sample < 32; ++sample) {
            const uint64_t player = random() & ~empty;
            Board board{player, ~(player | empty)};
            for (int turn = 0; turn < 2; ++turn, board.pass()) {
                const auto expected = reference_stable(board);
                require(display_stability_leaf_rules(board) == expected, "Last-empty leaf differs from array oracle");
                require(calc_display_stability_rules(board) == expected, "Last-empty display rules must be exact");
                const auto result = Display_stability_search(cancelled, -1).run(board, 0);
                require(result.exact && result.nodes == 0 && result.stable == expected,
                    "Last-empty result must not require any search budget");
                require(cache.get(board, false) == expected, "Last-empty display must be complete synchronously");
            }
        }
    }
}

void check_search_limits() {
    // An eleven-empty fixture that requires over two million nodes and finds
    // an additional stable disc. The old node cap could not complete it.
    const Board eleven{0xf8f9ffc24fc00400ULL, 0x0606003c103c7b8eULL};
    std::atomic<bool> cancelled{false};
    const auto rules = calc_display_stability_rules(eleven, 1);
    require(rules == 0xf8f8f0c000000080ULL, "Eleven-empty rule fixture changed");
    // Allow slow test machines time to complete; production uses 150 ms.
    const auto complete = Display_stability_search(cancelled, 5000).run(eleven, rules);
    require(complete.exact && complete.nodes > 2000000 && complete.stable == 0xf8f8f4c000000080ULL,
        "Eleven-empty search must continue beyond the former node cap");
    const auto timed_out = Display_stability_search(cancelled, 1).run(eleven, rules);
    require(!timed_out.exact && timed_out.stable == rules,
        "Timeout must discard partial search results and return only enhanced rules");
    const auto seven_rules = calc_display_stability_rules(eleven);
    const auto fallback = calculate_display_stability(eleven, cancelled, -1);
    require(!fallback.exact && fallback.stable == seven_rules,
        "Full-search timeout must retain the completed seven-move rule proof");

    const Board twelve{eleven.player & (eleven.player - 1), eleven.opponent};
    const auto twelve_rules = calc_display_stability_rules(twelve);
    const auto skipped = Display_stability_search(cancelled).run(twelve, twelve_rules);
    require(!skipped.exact && skipped.nodes == 0 && skipped.stable == twelve_rules,
        "Twelve-empty positions must use rules without starting a traversal");
}

void check_seven_move_rules() {
    const Board eight{0x7079c58d8993cd08ULL, 0x8e062a72166c22e3ULL};
    const uint64_t exact = reference_stable(eight);
    require(exact == 0xf0000204000000e3ULL, "Seven-move fixture changed");
    require(calc_display_stability_rules(eight, 6) != exact,
        "Fixture must need the seventh move to prove its extra stable discs");
    require(calc_display_stability_rules(eight) == exact, "Default rules must reach seven moves");

    // A sparse edited position outside the eleven-empty full-search threshold.
    const Board sparse{0x0040000010800001ULL, 0x20081c0004139404ULL};
    const uint64_t shallow = calc_display_stability_rules(sparse, 1);
    const uint64_t seven = calc_display_stability_rules(sparse);
    require(shallow == 1 && seven == 0x20081c0004030405ULL,
        "Seven-move rules must also improve positions with more than eleven empties");
    Cells cells;
    for (int i = 0; i < 64; ++i) {
        cells[i] = (sparse.player & (1ULL << i)) ? 0 : (sparse.opponent & (1ULL << i)) ? 1 : -1;
    }
    uint64_t previous = 0;
    for (int depth = 0; depth <= 7; ++depth) {
        const uint64_t rules = calc_display_stability_rules(sparse, depth);
        require(rules == reference_rule_tree(cells, 0, depth), "Rule horizon differs from independent array traversal");
        require((previous & ~rules) == 0, "A deeper rule proof lost stable discs");
        previous = rules;
    }
    Board passed{~5ULL, 4};
    require(calc_display_stability_rules(passed) == reference_stable(passed), "Pass changed rule depth semantics");

    std::atomic<bool> cancelled{false};
    const auto result = calculate_display_stability(sparse, cancelled, -1);
    require(result.stable == seven && result.nodes == 0,
        "Seven-move proof must finish independently of the full-search time budget");
    cancelled.store(true);
    require(calc_display_stability_rules(sparse, 7, &cancelled) == 0, "Rule traversal ignored cancellation");
    Display_stability_cache cache;
    require(cache.get(sparse, false) == shallow, "Paused display should retain its immediate shallow proof");
    cache.get(sparse);
    cache.stop();
    require(wait_for_stability(cache, sparse, seven) == seven, "Background seven-move proof did not restart");
    require(cache.get(eight, false) == calc_display_stability_rules(eight, 1), "Rule cache leaked another board's proof");
    require(cache.get(sparse, false) == seven, "Cached seven-move proof was lost on navigation");
}

int main() {
    try {
        bit_init();
        mobility_init();
        flip_init();
        stability_init();
        check_last_empty();
        check_search_limits();
        check_seven_move_rules();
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
        const auto flip_back_rules = calc_display_stability_rules(flip_back);
        require((flip_back_rules & 0xffcbc7cfcdabc7e7ULL) == 0xffcbc7cfcdabc7e7ULL &&
            (flip_back_rules & ~FLIP_BACK_STABLE) == 0,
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
                    const uint64_t shallow_rules = calc_display_stability_rules(board, 1);
                    const uint64_t old = calc_stability_bits(&board);
                    require((old & ~rules) == 0, "Display rules lost previously proven discs");
                    require(rules == expected, "Seven-move rules must solve positions inside their horizon");
                    const auto exact = Display_stability_search(cancelled).run(board, shallow_rules);
                    require(exact.exact && exact.stable == expected, "Bitboard search disagrees with exhaustive array oracle");
                    if (rules != old) ++rule_improvements;
                    if (expected != shallow_rules) {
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

        const uint64_t rules = calc_display_stability_rules(fixture, 1);
        const uint64_t expected = reference_stable(fixture);
        cancelled.store(true);
        const auto stopped = Display_stability_search(cancelled).run(fixture, rules);
        require(!stopped.exact && stopped.stable == rules, "Cancellation must not promote unproven candidates");
        cancelled.store(false);
        const auto expired = Display_stability_search(cancelled, -1).run(fixture, rules);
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
            << passes << " forced passes; 4096 last-empty positions, 11/12-empty boundary, timeout fallback, "
            << "removal of the node cap, seven-move proofs, cancellation and cache lifetime verified\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
