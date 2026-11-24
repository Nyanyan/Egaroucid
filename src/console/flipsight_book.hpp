/* Egaroucid Project: FlipSight contest books. GPL-3.0-or-later. */
#pragma once
#include "flipsight_protocol.hpp"
#include "../engine/contest_book.hpp"
#include <map>
#include <mutex>

namespace flipsight {

struct BookPosition {
    Board board;
    int turn = 1;

    BookPosition() { board.reset(); }

    bool play(int color, int square) {
        if (turn != color) {
            // Human games may omit a forced pass from their move history.
            if (board.get_legal()) return false;
            board.pass();
            turn = 3 - turn;
        }
        uint64_t legal = board.get_legal();
        if (square == -1) {
            if (legal) return false;
            board.pass();
        } else {
            int policy = 63 - square;
            if (!(legal & (1ULL << policy))) return false;
            Flip flip;
            calc_flip(&flip, &board, policy);
            board.move_board(&flip);
        }
        turn = 3 - turn;
        return true;
    }

    std::string text() const { return board.to_str(turn == 1 ? BLACK : WHITE); }
};

inline std::optional<BookPosition> replay_opening(const History& opening) {
    BookPosition position;
    for (auto [color, square] : opening)
        if (!position.play(color, square)) return {};
    return position;
}

inline std::string book_start(const Leg& leg) {
    if (!leg.initial_board.empty()) return leg.initial_board;
    if (leg.opening) {
        auto position = replay_opening(*leg.opening);
        if (position && position->board.n_discs() == 64 - leg.start_empties) return position->text();
    }
    if (leg.start_empties == 60) return BookPosition().text();
    return {};
}

class FlipSightBook {
    std::string directory;
    bool show_log;
    std::mutex mutex;
    std::map<std::string, Contest_book> books;

public:
    FlipSightBook(std::string directory, bool show_log) : directory(std::move(directory)), show_log(show_log) {}

    bool find(const Leg& leg, const Board& board, Search_result* result) {
        auto start = book_start(leg);
        if (start.empty()) return false;
        std::lock_guard<std::mutex> lock(mutex);
        auto found = books.find(start);
        if (found == books.end()) {
            // A long-running bot may see a different random start in each match.
            if (books.size() >= 16) books.clear();
            found = books.try_emplace(start).first;
            auto path = contest_book_path_for_start(directory, start);
            found->second.init(path.string(), show_log);
        }
        return found->second.get_search_result(board, result);
    }
};

} // namespace flipsight
