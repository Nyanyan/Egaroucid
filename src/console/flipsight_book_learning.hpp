/* Egaroucid Project: FlipSight opening book learning. GPL-3.0-or-later. */
#pragma once
#include "flipsight_book.hpp"
#include <set>
#include <tuple>
#include <unordered_set>

namespace flipsight {

// The archive is keyed by the same opening symmetry as the playing book.
class BookArchive {
    std::filesystem::path directory, path;

    Json read() const {
        if (!std::filesystem::exists(path)) return {{"records", Json::object()}, {"analysis", Json::object()}};
        std::ifstream input(path);
        auto data = Json::parse(input);
        if (!data.at("records").is_object() || !data.at("analysis").is_object())
            throw std::runtime_error("Invalid FlipSight book learning file");
        return data;
    }

    void save(const Json& data) const {
        auto temp = path;
        temp += ".tmp";
        try {
            std::ofstream output(temp);
            output << data << '\n';
            output.close();
            if (!output) throw std::runtime_error("Cannot write the FlipSight book learning file");
            std::filesystem::rename(temp, path);
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
            throw;
        }
    }

public:
    BookArchive(const FlipSightBook& book, const std::string& start) : directory(book.root()) {
        std::string representative;
        if (!contest_book_representative_start(start, &representative)) throw std::runtime_error("Invalid FlipSight book start");
        path = directory / (contest_book_sanitize_name(representative) + ".learning.json");
    }

    const std::filesystem::path& file_path() const { return path; }

    Json add(const BookLesson& lesson) const {
        std::filesystem::create_directories(directory);
        BookWriteLock lock(directory / ".flipsight.lock");
        auto data = read();
        Json lines = Json::array();
        for (const auto& line : lesson.lines) lines.push_back({{"moves", line.moves},
            {"own", line.own}, {"score", line.black_score ? Json(*line.black_score) : Json()}});
        Json record = {{"start", lesson.start}, {"lines", lines}};
        auto& previous = data["records"][lesson.match_key];
        if (previous != record) {
            previous = std::move(record);
            save(data);
        }
        return data;
    }

    void add_analysis(const Json& observations) const {
        if (observations.empty()) return;
        BookWriteLock lock(directory / ".flipsight.lock");
        auto data = read();
        for (const auto& [board, moves] : observations.items()) {
            for (const auto& [policy, sample] : moves.items()) {
                auto& old = data["analysis"][board][policy];
                bool expanded = sample.at("expanded") == true || (old.is_object() && old.at("expanded") == true);
                if (old.is_null() || sample.at("depth") >= old.at("depth")) old = sample;
                old["expanded"] = expanded;
            }
        }
        save(data);
    }
};

struct ReplayPly {
    Board board;
    int turn, policy;
    uint64_t table_moves = 0;
};

struct ReplayLine {
    std::vector<ReplayPly> moves;
    BookPosition final;
};

inline BookPosition opening_position(const std::string& start) {
    BookPosition position;
    if (!position.board.from_str(start)) throw std::runtime_error("Invalid FlipSight replay start");
    position.turn = start.back() == 'X' ? 1 : 2;
    return position;
}

inline ReplayLine replay_line(const std::string& start, const History& moves) {
    ReplayLine line{{}, opening_position(start)};
    for (const auto& [color, square] : moves) {
        auto& position = line.final;
        if (position.board.is_end() || position.turn != color) throw std::runtime_error("Invalid FlipSight replay move order");
        line.moves.push_back({position.board, color, 63 - square});
        if (!position.play(color, square)) throw std::runtime_error("Illegal FlipSight replay move");
    }
    return line;
}

inline Board book_after(Board board, int policy) {
    if (policy == HW2) board.pass();
    else {
        Flip flip;
        calc_flip(&flip, &board, policy);
        board.move_board(&flip);
    }
    return board;
}

inline bool book_terminal(const Board& board) {
    return !board.get_legal() && !Board{board.opponent, board.player}.get_legal();
}


// The callback must return only a fully completed search at the requested depth.
using BookSearch = std::function<std::optional<Search_result>(const Board&, uint64_t, int, Millis)>;
using BookMoves = std::vector<std::pair<Board, Search_result>>;
enum class BookVerification { incomplete, loss, rejected, approved };

struct BookTrial {
    BookVerification verdict = BookVerification::incomplete;
    BookMoves moves;
    Json totals = Json::object();
};

class BookLearner {
    BookLesson lesson;
    const BookSearch& search;
    const std::function<bool()>& stopping;
    std::vector<ReplayLine> lost_lines;
    std::unordered_map<Board, int, Contest_book_hash> replay_cache;
    std::array<std::optional<int>, 2> baseline_totals;
    int search_count = 0, replay_count = 0, incomplete_search_count = 0;
    int comparison_count = 0, completed_comparison_count = 0;
    Json samples = Json::object();

    std::optional<Search_result> analyze(const Board& board, uint64_t legal, int depth, Millis limit, Millis deadline) {
        limit = std::min(limit, deadline - now_ms());
        if (!legal || limit <= 0 || stopping()) return {};
        ++search_count;
        auto result = search(board, legal, depth, limit);
        if (!result || result->depth != depth || !is_valid_score(result->value) ||
                !is_valid_policy(result->policy) || !(legal & (1ULL << result->policy))) {
            ++incomplete_search_count;
            return {};
        }
        return result;
    }
    std::optional<int> replay(size_t index, const Contest_book& incumbent, const Contest_book& candidate,
            bool use_candidate, bool follow_record, Millis deadline) {
        const auto& line = lost_lines[index];
        const auto& source = lesson.lines[index];
        std::unordered_map<Board, int, Contest_book_hash> recorded;
        for (const auto& ply : line.moves) recorded.emplace(ply.board, ply.policy);
        auto position = opening_position(lesson.start);
        while (!position.board.is_end()) {
            if (stopping() || now_ms() >= deadline) return {};
            const auto& board = position.board;
            auto legal = board.get_legal();
            int policy = HW2;
            if (legal) {
                bool ours = position.turn == source.own;
                Search_result result;
                auto known = recorded.find(board);
                if (ours && use_candidate && candidate.get_search_result(board, &result)) policy = result.policy;
                else if (follow_record && known != recorded.end()) policy = known->second;
                else if (ours && incumbent.get_search_result(board, &result)) policy = result.policy;
                else if (std::has_single_bit(legal)) policy = std::countr_zero(legal);
                else {
                    auto cached = replay_cache.find(board);
                    if (cached != replay_cache.end()) policy = cached->second;
                    else {
                        Millis limit = std::min<Millis>(80, deadline - now_ms());
                        if (limit <= 0) return {};
                        auto move = search(board, legal, 10, limit);
                        if (!move) return {};
                        policy = move->policy;
                        replay_cache.emplace(board, policy);
                    }
                }
            }
            if (!position.play(position.turn, 63 - policy)) return {};
        }
        ++replay_count;
        if (position.board == line.final.board && position.turn == line.final.turn && source.black_score)
            return source.own == 1 ? *source.black_score : -*source.black_score;
        auto difference = position.board.count_player() - position.board.count_opponent();
        return position.turn == source.own ? difference : -difference;
    }

public:
    int eligible = 0, written_black = 0, written_white = 0, unread = 0, unchanged = 0;

    BookLearner(BookLesson lesson, const BookSearch& search, const std::function<bool()>& stopping)
        : lesson(std::move(lesson)), search(search), stopping(stopping) {
        for (const auto& line : this->lesson.lines) lost_lines.push_back(replay_line(this->lesson.start, line.moves));
    }

    // Both players and both legs are eligible. Canonical positions are searched once.
    // Work backwards so short endgames can finish even under the live 240-second budget.
    BookMoves collect(const Contest_book& incumbent, Millis deadline, int depth = 36,
            int exact_empties = 22, Millis per_search = 8000,
            const std::function<int(const Board&, int)>& depth_plan = {}) {
        std::vector<ReplayPly> positions;
        std::unordered_set<Board, Contest_book_hash> seen;
        for (const auto& line : lost_lines) for (const auto& ply : line.moves) {
            const auto legal = ply.board.get_legal();
            if (!legal || std::has_single_bit(legal)) continue;
            if (seen.insert(representative_board(ply.board)).second) positions.push_back(ply);
        }
        std::stable_sort(positions.begin(), positions.end(), [](const auto& a, const auto& b) {
            return a.board.n_discs() > b.board.n_discs();
        });
        eligible = static_cast<int>(positions.size());
        BookMoves results;
        for (const auto& ply : positions) {
            if (stopping() || now_ms() >= deadline) break;
            ++comparison_count;
            const int empties = HW2 - ply.board.n_discs();
            int requested = empties <= exact_empties ? empties : std::min(depth, empties);
            if (depth_plan) requested = depth_plan(ply.board, requested);
            const auto legal = ply.board.get_legal();
            auto best = analyze(ply.board, legal, requested, per_search, deadline);
            if (!best) continue;
            Search_result previous;
            if (incumbent.get_search_result(ply.board, &previous)) {
                // Stored scores can have a different depth/selectivity. Never compare them directly.
                auto old_move = analyze(ply.board, 1ULL << previous.policy, requested, per_search, deadline);
                if (!old_move) continue;
                if (old_move->value >= best->value) best = old_move;
            }
            ++completed_comparison_count;
            if (best->policy == ply.policy) ++unchanged;
            (ply.turn == 1 ? written_black : written_white)++;
            results.emplace_back(ply.board, *best);
            int symmetry;
            auto canonical = representative_board(ply.board, &symmetry);
            samples[canonical.to_str()][std::to_string(convert_coord_to_representative_board(best->policy, symmetry))] =
                {{"value", best->value}, {"depth", best->depth}, {"expanded", false}};
        }
        unread = eligible - static_cast<int>(results.size());
        return results;
    }
    BookVerification verify(const Contest_book& incumbent, const BookMoves& replacements, Millis deadline, Json& totals) {
        if (replacements.empty()) return BookVerification::incomplete;
        Contest_book candidate;
        for (const auto& [board, result] : replacements)
            if (!candidate.set_search_result(board, result)) return BookVerification::rejected;
        for (bool follow_record : {true, false}) {
            auto& baseline = baseline_totals[follow_record];
            if (!baseline) {
                int score = 0;
                for (size_t i = 0; i < lost_lines.size(); ++i) {
                    auto value = replay(i, incumbent, candidate, false, follow_record, deadline);
                    if (!value) return BookVerification::incomplete;
                    score += *value;
                }
                baseline = score;
            }
            std::array<int, 2> total{*baseline, 0};
            bool changed = false;
            for (size_t i = 0; i < lost_lines.size(); ++i) {
                auto value = replay(i, incumbent, candidate, true, follow_record, deadline);
                if (!value) return BookVerification::incomplete;
                total[1] += *value;
                for (const auto& ply : lost_lines[i].moves) {
                    Search_result move;
                    if (ply.turn == lesson.lines[i].own && candidate.get_search_result(ply.board, &move) &&
                            move.policy != ply.policy) changed = true;
                }
            }
            totals[follow_record ? "record" : "search"] = total;
            if (total[1] < 0) return BookVerification::loss;
            if (follow_record ? !changed || total[0] >= 0 : total[1] < total[0]) return BookVerification::rejected;
        }
        return BookVerification::approved;
    }


    const Json& observations() const { return samples; }
    int searches() const { return search_count; }
    int replays() const { return replay_count; }
    int incomplete_searches() const { return incomplete_search_count; }
    int comparisons() const { return comparison_count; }
    int completed_comparisons() const { return completed_comparison_count; }
};

inline const char* verification_name(BookVerification verdict) {
    return verdict == BookVerification::approved ? "approved" : verdict == BookVerification::loss ? "loss" :
        verdict == BookVerification::rejected ? "rejected" : "incomplete";
}

} // namespace flipsight
