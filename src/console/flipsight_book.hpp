/* Egaroucid Project: FlipSight contest books. GPL-3.0-or-later. */
#pragma once
#include "flipsight_client.hpp"
#include "../engine/contest_book.hpp"
#include <map>
#include <mutex>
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
    struct Line {
        History moves;
        int own;
        std::optional<int> black_score;
    };
    std::string start, match_key;
    std::vector<Line> lines;
    size_t records_seen = 0, records_used = 0;
};

inline BookLesson book_lesson(const FinishedMatch& loss) {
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
    const auto& snapshot = loss.snapshot;
    auto key = Json::array({snapshot.at("id"), snapshot.value("room_created_at", Json()),
        snapshot.value("round_no", Json()), snapshot.value("bot_a", Json()), snapshot.value("bot_b", Json())}).dump();
    BookLesson result{start.text(), std::move(key), {}, legs.size()};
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
        History moves;
        bool valid = true;
        for (auto [color, square] : *history) {
            if (current.board.is_end()) {
                if (square == -1) continue;
                valid = false; break;
            }
            if (current.turn != color) moves.emplace_back(current.turn, -1);
            if (!current.play(color, square)) { valid = false; break; }
            moves.emplace_back(color, square);
        }
        if (!valid || moves.empty()) continue;
        std::optional<int> black_score;
        const auto scores = leg.value("result_discs", leg.value("discs", Json()));
        if (current.board.is_end()) {
            black_score = (current.turn == 1 ? 1 : -1) * (current.board.count_player() - current.board.count_opponent());
            if (scores.is_array() && scores.size() == 2 && scores[0].is_number_integer() && scores[1].is_number_integer()) {
                auto black = integer(scores[0]), white = integer(scores[1]);
                if (black >= 0 && white >= 0 && black <= HW2 && white <= HW2) black_score = static_cast<int>(black - white);
            }
        }
        result.lines.push_back({std::move(moves), own, black_score});
    }
    result.records_used = result.lines.size();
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

    static void set_move(Contest_book& book, const Board& board, const Search_result& result) {
        if (!book.set_search_result(board, result)) throw std::runtime_error("Invalid FlipSight book move");
    }

    static void write_book(const std::filesystem::path& path, const Contest_book& book,
            const std::string& initial, const BookLesson& lesson) {
        auto temp = path;
        temp += ".tmp";
        try {
            std::ofstream output(temp);
            if (!output) throw std::runtime_error("Cannot create the FlipSight book file");
            book.write(output, initial, lesson.records_seen, lesson.records_used);
            output.close();
            if (!output) throw std::runtime_error("Cannot write the FlipSight book");
            std::filesystem::rename(temp, path);
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
            throw;
        }
    }

public:
    FlipSightBook(std::string directory, bool show_log) : directory(std::move(directory)), show_log(show_log) {}

    const std::string& root() const { return directory; }

    void clear_cache() {
        std::lock_guard<std::mutex> guard(mutex);
        books.clear();
    }

    std::filesystem::path target_path(const std::string& start, std::string* representative_out = nullptr) const {
        std::string representative;
        if (!contest_book_representative_start(start, &representative))
            throw std::runtime_error("Invalid FlipSight book start");
        if (representative_out) *representative_out = representative;
        auto path = contest_book_path_for_start(directory, start);
        if (!std::filesystem::exists(path))
            path = std::filesystem::path(directory) / (contest_book_sanitize_name(representative) + CONTEST_BOOK_EXTENSION);
        return path;
    }

    std::filesystem::path publish_contest_book(const BookLesson& lesson, const Contest_book& updated) {
        std::filesystem::create_directories(directory);
        BookWriteLock lock(std::filesystem::path(directory) / ".flipsight.lock");
        std::string representative;
        auto path = target_path(lesson.start, &representative);
        const auto exact_name = contest_book_sanitize_name(lesson.start) + CONTEST_BOOK_EXTENSION;
        const auto filename = path.filename().string();
        const auto& initial = filename == exact_name || filename.ends_with("_" + exact_name) ? lesson.start : representative;
        write_book(path, updated, initial, lesson);
        clear_cache();
        return path;
    }

    Contest_book load(const std::string& start) const {
        Contest_book book;
        auto path = contest_book_path_for_start(directory, start);
        if (std::filesystem::exists(path) && !book.init(path.string(), show_log))
            throw std::runtime_error("Cannot read the existing FlipSight book");
        return book;
    }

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

    std::filesystem::path publish(const BookLesson& lesson, const std::vector<std::pair<Board, Search_result>>& results,
            const Contest_book* incumbent = nullptr) {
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
            if (incumbent) {
                Search_result before, now;
                bool had_move = incumbent->get_search_result(board, &before);
                bool has_move = updated.get_search_result(board, &now);
                if (had_move != has_move || (had_move && (before.policy != now.policy || before.value != now.value)))
                    throw std::runtime_error("FlipSight book changed during match verification");
            }
            set_move(updated, board, result);
        }
        write_book(path, updated, initial, lesson);
        std::lock_guard<std::mutex> guard(mutex);
        books.clear();
        return path;
    }

    std::filesystem::path save_question(const BookLesson& lesson, const std::vector<std::pair<Board, Search_result>>& results,
            const Contest_book& incumbent) const {
        std::string representative;
        if (!contest_book_representative_start(lesson.start, &representative)) throw std::runtime_error("Invalid FlipSight book start");
        auto question = std::filesystem::path(directory) / "question";
        std::filesystem::create_directories(question);
        BookWriteLock lock(std::filesystem::path(directory) / ".flipsight.lock");
        auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        auto stem = contest_book_sanitize_name(representative) + "_" + std::to_string(stamp);
        auto path = question / (stem + "_question" + CONTEST_BOOK_EXTENSION);
        for (size_t n = 2; std::filesystem::exists(path); ++n)
            path = question / (stem + "_" + std::to_string(n) + "_question" + CONTEST_BOOK_EXTENSION);
        auto candidate = incumbent;
        for (const auto& [board, result] : results) set_move(candidate, board, result);
        write_book(path, candidate, representative, lesson);
        return path;
    }
};

} // namespace flipsight
