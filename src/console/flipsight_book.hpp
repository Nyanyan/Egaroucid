/* Egaroucid Project: FlipSight contest books. GPL-3.0-or-later. */
#pragma once
#include "flipsight_client.hpp"
#include "../engine/contest_book.hpp"
#include <map>
#include <mutex>
#include <unordered_set>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace flipsight {

struct BookPosition {
    Board board;
    int turn = 1;

    BookPosition() { board.reset(); }

    bool align(int color) {
        if (turn != color) {
            // Human games may omit a forced pass from their move history.
            if (board.get_legal()) return false;
            board.pass();
            turn = 3 - turn;
        }
        return true;
    }

    bool play(int color, int square) {
        if (square < -1 || square >= 64 || !align(color)) return false;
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
    if (leg.opening) {
        auto position = replay_opening(*leg.opening);
        if (position && position->board.n_discs() == 64 - leg.start_empties) return position->text();
    }
    if (!leg.initial_board.empty()) return leg.initial_board;
    if (leg.start_empties == 60) return BookPosition().text();
    return {};
}

inline std::optional<History> record_history(const Json& squares, const Json& colors) {
    if (!squares.is_array() || !colors.is_string() || squares.size() > 120) return {};
    const auto& text = colors.get_ref<const std::string&>();
    if (squares.size() != text.size()) return {};
    History history;
    for (size_t i = 0; i < text.size(); ++i) {
        if ((text[i] != 'B' && text[i] != 'W') || !squares[i].is_number_integer()) return {};
        auto square = integer(squares[i]);
        if (square < -1 || square >= 64) return {};
        history.emplace_back(text[i] == 'B' ? 1 : 2, square);
    }
    return history;
}

struct BookLesson {
    std::string start;
    std::vector<Board> positions;
    size_t records_seen = 0, records_used = 0;
};

inline BookLesson book_lesson(const LostMatch& loss) {
    auto state = loss.snapshot.value("state", Json::object());
    if (!state.is_object()) state = Json::object();
    auto opening = parse_history(state.value("opening_history", Json()));
    if (!opening) opening = loss.opening;
    Json legs = state.value("legs", Json());
    bool use_record = false;
    if (loss.record.is_object()) {
        auto recorded_opening = record_history(loss.record.value("opening_squares", Json()),
            loss.record.value("opening_colors", Json()));
        if (recorded_opening) opening = std::move(recorded_opening);
        auto recorded_legs = loss.record.value("legs", Json());
        if (recorded_legs.is_array() && !recorded_legs.empty()) {
            legs = std::move(recorded_legs);
            use_record = true;
        }
    }
    BookPosition start;
    if (opening) {
        auto position = replay_opening(*opening);
        if (!position) return {};
        start = *position;
    } else if (!loss.initial_board.empty() && start.board.from_str(loss.initial_board)) {
        start.turn = loss.initial_board.back() == 'X' ? 1 : 2;
    } else {
        return {};
    }

    if (!legs.is_array() || legs.empty() || legs.size() > 2) return {};
    constexpr int max_discs = HW2 - 30;
    BookLesson result{start.text(), {}, legs.size()};
    std::unordered_set<Board, Contest_book_hash> seen;
    for (size_t i = 0; i < legs.size(); ++i) {
        const auto& leg = legs[i];
        if (!leg.is_object()) continue;
        auto history = use_record ? record_history(leg.value("squares", Json()), leg.value("colors", Json())) :
            parse_history(leg.value("history", Json()));
        if (!history) continue;
        int own = loss.participant == black_participant(leg, static_cast<int>(i)) ? 1 : 2;
        if (use_record) {
            const auto color = leg.value("my_color", std::string());
            if (color != "B" && color != "W") continue;
            own = color == "B" ? 1 : 2;
        }
        BookPosition current = start;
        std::vector<Board> line;
        bool valid = true;
        for (auto [color, square] : *history) {
            if (!current.align(color)) { valid = false; break; }
            if (color == own && square >= 0 && current.board.n_discs() <= max_discs)
                line.push_back(current.board);
            if (!current.play(color, square)) { valid = false; break; }
        }
        if (!valid) continue;
        // Include a bot turn that timed out before a move was recorded.
        if (current.turn == own && current.board.n_discs() <= max_discs && current.board.get_legal())
            line.push_back(current.board);
        if (!line.empty()) ++result.records_used;
        for (const Board& board : line)
            if (seen.insert(representative_board(board)).second) result.positions.push_back(board);
    }
    return result;
}

// The bots on one machine may share a book directory. Only publishing takes the lock.
class BookWriteLock {
#ifdef _WIN32
    HANDLE file;
#else
    int file;
#endif
public:
    explicit BookWriteLock(const std::filesystem::path& path) {
#ifdef _WIN32
        file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            OVERLAPPED offset{};
            if (LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &offset)) return;
            CloseHandle(file);
        }
#else
        file = open(path.c_str(), O_CREAT | O_RDWR, 0666);
        if (file >= 0) {
            if (flock(file, LOCK_EX) == 0) return;
            close(file);
        }
#endif
        throw std::runtime_error("Cannot lock the FlipSight book directory");
    }
    BookWriteLock(const BookWriteLock&) = delete;
    BookWriteLock& operator=(const BookWriteLock&) = delete;
    ~BookWriteLock() {
#ifdef _WIN32
        CloseHandle(file);
#else
        close(file);
#endif
    }
};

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

    std::filesystem::path publish(const BookLesson& lesson, const std::vector<std::pair<Board, Search_result>>& results) {
        std::filesystem::create_directories(directory);
        BookWriteLock lock(std::filesystem::path(directory) / ".flipsight.lock");
        const auto& start = lesson.start;
        std::string representative;
        if (!contest_book_representative_start(start, &representative)) throw std::runtime_error("Invalid FlipSight book start");
        auto path = contest_book_path_for_start(directory, start);
        Contest_book updated;
        if (std::filesystem::exists(path)) {
            if (!updated.init(path.string(), show_log)) throw std::runtime_error("Cannot update the existing FlipSight book");
        } else {
            path = std::filesystem::path(directory) / (contest_book_sanitize_name(representative) + CONTEST_BOOK_EXTENSION);
        }
        const auto exact_name = contest_book_sanitize_name(start) + CONTEST_BOOK_EXTENSION;
        const auto filename = path.filename().string();
        const auto& initial = filename == exact_name || filename.ends_with("_" + exact_name) ? start : representative;
        for (const auto& [board, result] : results) {
            if (!updated.set_search_result(board, result)) throw std::runtime_error("Invalid FlipSight book move");
        }
        auto temp = path;
        temp += ".tmp";
        try {
            std::ofstream output(temp);
            if (!output) throw std::runtime_error("Cannot create the FlipSight book file");
            updated.write(output, initial, lesson.records_seen, lesson.records_used);
            output.close();
            if (!output) throw std::runtime_error("Cannot write the FlipSight book");
            std::filesystem::rename(temp, path);
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
            throw;
        }
        std::lock_guard<std::mutex> guard(mutex);
        books.clear();
        return path;
    }
};

} // namespace flipsight
