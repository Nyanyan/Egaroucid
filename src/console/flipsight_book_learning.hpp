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

    Json add(const BookLesson& lesson) const {
        std::filesystem::create_directories(directory);
        BookWriteLock lock(directory / ".flipsight.lock");
        auto data = read();
        Json lines = Json::array();
        for (const auto& line : lesson.lines) lines.push_back({{"moves", line.moves},
            {"score", line.black_score ? Json(*line.black_score) : Json()}});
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

class BookGraph {
    struct Edge {
        bool expanded = false;
        int value = SCORE_UNDEFINED, depth = -1;
    };
    struct Node {
        std::map<int, Edge> edges;
        std::optional<int> terminal, estimate;
        std::optional<Board> orientation;
    };
    using Scores = std::unordered_map<Board, int, Contest_book_hash>;
    std::unordered_map<Board, Node, Contest_book_hash> nodes;
    Json changes = Json::object();
    Scores scores;

    int edge_value(const Board& board, int policy, const Edge& edge) {
        if (edge.expanded) {
            auto child = representative_board(book_after(board, policy));
            auto value = backed_value(child);
            if (value != SCORE_UNDEFINED) return -value;
        }
        return edge.value;
    }

    int backed_value(const Board& board) {
        auto cached = scores.find(board);
        if (cached != scores.end()) return cached->second;
        auto found = nodes.find(board);
        if (found == nodes.end()) return SCORE_UNDEFINED;
        const auto& node = found->second;
        int value = node.terminal.value_or(SCORE_UNDEFINED);
        if (!node.terminal) for (const auto& [policy, edge] : node.edges) {
            int candidate = edge_value(board, policy, edge);
            if (is_valid_score(candidate) && (!is_valid_score(value) || candidate > value)) value = candidate;
        }
        if (!is_valid_score(value) && node.estimate) value = *node.estimate;
        scores.emplace(board, value);
        return value;
    }

    using Positions = std::unordered_set<Board, Contest_book_hash>;

    std::optional<std::pair<Board, int>> leaf(const Board& board, Positions& seen, const Positions& deferred) {
        if (!seen.insert(board).second) return {};
        auto it = nodes.find(board);
        if (it == nodes.end() || it->second.terminal || book_terminal(board)) return {};
        const auto& node = it->second;
        const bool unavailable = deferred.contains(board);
        std::vector<std::pair<int, int>> ranked;
        for (const auto& [policy, edge] : node.edges) {
            int value = edge_value(board, policy, edge);
            ranked.emplace_back(is_valid_score(value) ? value : -SCORE_MAX - 1, policy);
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& [value, policy] : ranked) {
            if (node.edges.at(policy).expanded) {
                auto next = leaf(representative_board(book_after(board, policy)), seen, deferred);
                if (next) return next;
            } else if (!unavailable) {
                return std::pair{board, policy};
            }
        }
        if (!unavailable && unexplored(board)) return std::pair{board, MOVE_UNDEFINED};
        return {};
    }

    void add_child(const Board& board, int policy) {
        auto child = representative_board(book_after(board, policy));
        auto& node = nodes[child];
        if (child.is_end()) {
            if (!node.terminal) node.terminal = child.count_player() - child.count_opponent();
        }
        else if (!child.get_legal()) {
            node.edges[HW2].expanded = true;
            nodes.try_emplace(representative_board(book_after(child, HW2)));
        }
    }

public:
    void add_line(const ReplayLine& line, const Json& black_score, bool current = false) {
        for (const auto& ply : line.moves) {
            int symmetry;
            auto board = representative_board(ply.board, &symmetry);
            int policy = ply.policy == HW2 ? HW2 : convert_coord_to_representative_board(ply.policy, symmetry);
            auto& node = nodes[board];
            if (current || !node.orientation) node.orientation = ply.board;
            node.edges[policy].expanded = true;
        }
        auto board = representative_board(line.final.board);
        auto& node = nodes[board];
        if (current || !node.orientation) node.orientation = line.final.board;
        if (book_terminal(line.final.board)) {
            auto raw = board.count_player() - board.count_opponent();
            node.terminal = black_score.is_number_integer() ?
                (line.final.turn == 1 ? 1 : -1) * black_score.get<int>() : raw;
        } else {
            ::Search search(&board, MPC_100_LEVEL, false, false);
            node.estimate = search_score_to_disc(mid_evaluate_diff(&search));
        }
    }

    void load_analysis(const Json& analysis) {
        for (const auto& [text, moves] : analysis.items()) {
            Board board;
            if (!board.from_str(text) || !(board == representative_board(board)) || board.is_end())
                throw std::runtime_error("Invalid stored FlipSight analysis position");
            auto legal = board.get_legal();
            for (const auto& [name, sample] : moves.items()) {
                int policy = std::stoi(name);
                int value = sample.at("value").get<int>();
                int depth = sample.at("depth").get<int>();
                if (!is_valid_policy(policy) || !(legal & (1ULL << policy)) || !is_valid_score(value) || depth < 1 || depth > HW2)
                    throw std::runtime_error("Invalid stored FlipSight analysis move");
                auto& edge = nodes[board].edges[policy];
                edge.value = value;
                edge.depth = depth;
                edge.expanded |= sample.at("expanded").get<bool>();
                if (edge.expanded) add_child(board, policy);
            }
        }
    }

    bool has_deviation(const Board& oriented, int depth) const {
        auto found = nodes.find(representative_board(oriented));
        return found != nodes.end() && std::any_of(found->second.edges.begin(), found->second.edges.end(),
            [depth](const auto& item) { return !item.second.expanded && item.second.depth >= depth; });
    }

    uint64_t unexplored(const Board& oriented) const {
        int symmetry;
        auto board = representative_board(oriented, &symmetry);
        uint64_t legal = oriented.get_legal();
        auto found = nodes.find(board);
        if (found != nodes.end()) for (const auto& [policy, edge] : found->second.edges) {
            if (edge.expanded && is_valid_policy(policy))
                legal &= ~(1ULL << convert_coord_from_representative_board(policy, symmetry));
        }
        return legal;
    }

    void observe(const Board& oriented, int policy, int value, int depth, bool expanded) {
        int symmetry;
        auto board = representative_board(oriented, &symmetry);
        auto canonical_policy = convert_coord_to_representative_board(policy, symmetry);
        auto& edge = nodes[board].edges[canonical_policy];
        if (depth >= edge.depth) { edge.value = value; edge.depth = depth; }
        edge.expanded |= expanded;
        if (edge.expanded) add_child(oriented, policy);
        changes[board.to_str()][std::to_string(canonical_policy)] =
            {{"value", edge.value}, {"depth", edge.depth}, {"expanded", edge.expanded}};
        scores.clear();
    }

    const Json& observations() const { return changes; }

    std::optional<std::pair<Board, int>> expansion(const Board& start, const Positions& deferred) {
        Positions seen;
        return leaf(representative_board(start), seen, deferred);
    }

    Board orientation(const Board& canonical) const { return nodes.at(canonical).orientation.value_or(canonical); }

    std::pair<int, int> best(const Board& oriented, uint64_t allowed) {
        int symmetry;
        auto board = representative_board(oriented, &symmetry);
        auto found = nodes.find(board);
        int best_policy = MOVE_UNDEFINED, best_value = -SCORE_MAX - 1;
        if (found != nodes.end()) for (const auto& [policy, edge] : found->second.edges) {
            if (!is_valid_policy(policy)) continue;
            int oriented_policy = convert_coord_from_representative_board(policy, symmetry);
            if (!(allowed & (1ULL << oriented_policy))) continue;
            int value = edge_value(board, policy, edge);
            if (is_valid_score(value) && value > best_value) {
                best_policy = oriented_policy;
                best_value = value;
            }
        }
        return {best_policy, best_value};
    }

    int score(const Board& oriented, int policy) {
        int symmetry;
        auto board = representative_board(oriented, &symmetry);
        auto found = nodes.find(board);
        if (found == nodes.end() || !is_valid_policy(policy)) return SCORE_UNDEFINED;
        policy = convert_coord_to_representative_board(policy, symmetry);
        auto edge = found->second.edges.find(policy);
        return edge == found->second.edges.end() ? SCORE_UNDEFINED : edge_value(board, policy, edge->second);
    }

    void promote(const Board& board, int policy) {
        const auto& edge = nodes.at(board).edges.at(policy);
        observe(board, policy, edge.value, edge.depth, true);
    }
};

// A search returns a result only after completing the requested depth.
using BookSearch = std::function<std::optional<Search_result>(const Board&, uint64_t, int, Millis)>;
using BookMoves = std::vector<std::pair<Board, Search_result>>;
enum class BookVerification { incomplete, loss, rejected, approved };

struct BookTrial {
    BookVerification verdict = BookVerification::incomplete;
    BookMoves moves;
    Json totals = Json::object();

    int score() const {
        int worst = 2 * SCORE_MAX;
        for (const auto& total : totals) worst = std::min(worst, total.at(1).get<int>());
        return worst;
    }
};

class BookLearner {
    struct Comparison {
        std::optional<Search_result> played;
        uint64_t tried = 0;
        bool played_unavailable = false, narrow = false;
    };
    using TrialKey = std::vector<std::tuple<uint64_t, uint64_t, int>>;
    BookLesson lesson;
    const BookSearch& search;
    const std::function<bool()>& stopping;
    BookGraph graph;
    std::vector<ReplayLine> lost_lines;
    std::unordered_map<Board, int, Contest_book_hash> replay_cache;
    std::unordered_map<Board, std::map<int, Comparison>, Contest_book_hash> compared;
    std::unordered_set<Board, Contest_book_hash> deferred_expansions;
    std::array<std::optional<int>, 2> baseline_totals;
    int search_count = 0, replay_count = 0;
    int incomplete_search_count = 0, comparison_count = 0, completed_comparison_count = 0;
    int trial_count = 0;
    bool exhausted = false;

    std::optional<Search_result> analyze(const Board& board, uint64_t legal, int depth, Millis limit, Millis deadline) {
        limit = std::min(limit, deadline - now_ms());
        if (!legal || limit <= 0 || stopping()) return {};
        ++search_count;
        auto result = search(board, legal, depth, limit);
        if (!result) ++incomplete_search_count;
        return result;
    }

    static TrialKey trial_key(const BookMoves& moves) {
        TrialKey key;
        for (const auto& [board, result] : moves) {
            int symmetry;
            auto canonical = representative_board(board, &symmetry);
            key.emplace_back(canonical.player, canonical.opponent,
                convert_coord_to_representative_board(result.policy, symmetry));
        }
        std::sort(key.begin(), key.end());
        return key;
    }

    static BookMoves combine(const BookMoves& previous, BookMoves next) {
        for (const auto& old : previous) {
            if (next.size() == 4) break;
            auto canonical = representative_board(old.first);
            if (std::none_of(next.begin(), next.end(), [&](const auto& move) {
                return representative_board(move.first) == canonical;
            })) next.push_back(old);
        }
        return next;
    }

    bool deviation(const Board& board, int depth, Millis limit, Millis deadline, bool expand) {
        auto result = analyze(board, graph.unexplored(board), depth, limit, deadline);
        if (!result) return false;
        graph.observe(board, result->policy, result->value, result->depth, expand);
        return true;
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
    BookLearner(BookLesson lesson, const BookSearch& search, const std::function<bool()>& stopping)
        : lesson(std::move(lesson)), search(search), stopping(stopping) {
        for (const auto& line : this->lesson.lines) lost_lines.push_back(replay_line(this->lesson.start, line.moves));
        // Capture move hints before the learning searches can displace the match entries.
        for (auto& line : lost_lines) for (auto ply = line.moves.rbegin(); ply != line.moves.rend(); ++ply) {
            uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
            transposition_table.get_moves_any_level(&ply->board, ply->board.hash(), moves);
            for (const auto move : moves) if (is_valid_policy(move)) ply->table_moves |= 1ULL << move;
        }
    }

    void load(const Json& data) {
        for (const auto& record : data.at("records")) {
            const auto start = record.at("start").get<std::string>();
            for (const auto& line : record.at("lines")) {
                graph.add_line(replay_line(start, line.at("moves").get<History>()), line.at("score"));
            }
        }
        for (size_t i = 0; i < lost_lines.size(); ++i) {
            auto score = lesson.lines[i].black_score;
            graph.add_line(lost_lines[i], score ? Json(*score) : Json(), true);
        }
        graph.load_analysis(data.at("analysis"));
    }

    void seed(Millis deadline) {
        std::unordered_set<Board, Contest_book_hash> seen;
        for (const auto& line : lost_lines) {
            int placements = 0;
            for (const auto& ply : line.moves) {
                if (stopping() || now_ms() >= deadline || placements == 16) break;
                if (!is_valid_policy(ply.policy)) continue;
                ++placements;
                if (seen.insert(representative_board(ply.board)).second && !graph.has_deviation(ply.board, 14))
                    deviation(ply.board, 14, 750, deadline, false);
            }
        }
    }

    bool deepen(Millis deadline) {
        auto start = opening_position(lesson.start).board;
        bool progressed = false;
        for (int i = 0; i < 16 && !stopping() && now_ms() < deadline; ++i) {
            auto expansion = graph.expansion(start, deferred_expansions);
            if (!expansion) break;
            auto [board, policy] = *expansion;
            auto parent = graph.orientation(board);
            auto next = parent;
            if (is_valid_policy(policy)) {
                graph.promote(board, policy);
                progressed = true;
                next = book_after(board, policy);
            }
            // A forced pass introduces a child rather than consuming a root search.
            if (!next.get_legal() && !next.is_end()) next.pass();
            bool expanded = deviation(next, 19, 2000, deadline, true);
            if (expanded) {
                progressed = true;
                deviation(next, 19, 2000, deadline, false);
            } else if (now_ms() < deadline) {
                deferred_expansions.insert(representative_board(next));
            }
            if (is_valid_policy(policy)) deviation(parent, 19, 2000, deadline, false);
        }
        return progressed;
    }

    BookMoves compare(Millis deadline, const Contest_book* incumbent = nullptr) {
        struct Difference {
            const ReplayPly* ply;
            uint64_t alternatives;
            int gain;
            bool table_hint;
        };
        std::vector<std::vector<Difference>> by_leg(lost_lines.size());
        auto priority = [](const Difference& choice) {
            const int discs = choice.ply->board.n_discs();
            return std::tuple{choice.gain > 0, discs >= HW2 - 22, choice.gain, choice.table_hint, discs};
        };
        for (size_t i = 0; i < lost_lines.size(); ++i) {
            auto& possible = by_leg[i];
            for (const auto& ply : lost_lines[i].moves) {
                if (ply.turn != lesson.lines[i].own || !is_valid_policy(ply.policy)) continue;
                uint64_t alternatives = ply.board.get_legal() & ~(1ULL << ply.policy);
                Search_result current;
                if (incumbent && incumbent->get_search_result(ply.board, &current)) alternatives &= ~(1ULL << current.policy);
                auto& comparison = compared[ply.board][ply.policy];
                if (comparison.played_unavailable) continue;
                alternatives &= ~comparison.tried;
                if (!alternatives) continue;
                const auto [candidate, value] = graph.best(ply.board, alternatives);
                int old = graph.score(ply.board, ply.policy);
                const bool estimated = is_valid_policy(candidate) && is_valid_score(old);
                if (comparison.narrow) {
                    const auto hints = ply.table_moves & alternatives;
                    int alternative = is_valid_policy(candidate) ? candidate : std::countr_zero(hints ? hints : alternatives);
                    alternatives = 1ULL << alternative;
                }
                possible.push_back({&ply, alternatives, estimated ? value - old : -2 * SCORE_MAX - 1,
                    (ply.table_moves & alternatives) != 0});
            }
            std::stable_sort(possible.begin(), possible.end(), [&](const auto& a, const auto& b) {
                return priority(a) > priority(b);
            });
        }
        BookMoves result;
        std::unordered_set<Board, Contest_book_hash> seen;
        std::vector<int> improvements(by_leg.size());
        for (size_t rank = 0;; ++rank) {
            bool pending = false;
            for (size_t i = 0; i < by_leg.size(); ++i) {
                if (stopping() || now_ms() >= deadline) return result;
                if (improvements[i] == 2 || rank >= by_leg[i].size()) continue;
                pending = true;
                const auto& choice = by_leg[i][rank];
                const auto& ply = *choice.ply;
                if (!seen.insert(representative_board(ply.board)).second) continue;
                ++comparison_count;
                auto& comparison = compared.at(ply.board).at(ply.policy);
                if (!comparison.played) {
                    comparison.played = analyze(ply.board, 1ULL << ply.policy, 22, 8000, deadline);
                    if (!comparison.played) {
                        if (now_ms() < deadline) comparison.played_unavailable = true;
                        continue;
                    }
                    const auto& played = *comparison.played;
                    graph.observe(ply.board, played.policy, played.value, played.depth, false);
                }
                auto alternative = analyze(ply.board, choice.alternatives, 22, 8000, deadline);
                if (!alternative) {
                    if (now_ms() < deadline) {
                        if (std::has_single_bit(choice.alternatives)) comparison.tried |= choice.alternatives;
                        else comparison.narrow = true;
                    }
                    continue;
                }
                graph.observe(ply.board, alternative->policy, alternative->value, alternative->depth, false);
                ++completed_comparison_count;
                // An equally valued move can still leave the known losing line.
                if (alternative->value >= comparison.played->value) {
                    comparison.tried |= 1ULL << alternative->policy;
                    ++improvements[i];
                    result.emplace_back(ply.board, *alternative);
                } else {
                    comparison.tried |= choice.alternatives;
                }
            }
            if (!pending) return result;
        }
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

    BookTrial improve(const Contest_book& incumbent, Millis deadline,
            const std::function<void(const BookTrial&)>& report = {}) {
        BookTrial best_loss;
        std::set<TrialKey> tested;
        const auto replay_reserve = std::clamp<Millis>((deadline - now_ms()) / 4, 0, 15000);
        const auto analysis_deadline = deadline - replay_reserve;
        while (!stopping() && now_ms() < analysis_deadline) {
            const int previous_searches = search_count;
            const bool expanded = deepen(std::min(analysis_deadline, now_ms() + 20000));
            auto next = compare(std::min(analysis_deadline, now_ms() + 35000), &incumbent);
            if (next.empty()) {
                if (!expanded && search_count == previous_searches) {
                    exhausted = now_ms() < analysis_deadline;
                    break;
                }
                continue;
            }
            std::vector<BookMoves> proposals{combine(best_loss.moves, next), next};
            for (const auto& move : next) {
                proposals.push_back(combine(best_loss.moves, {move}));
                proposals.push_back({move});
            }
            for (auto& moves : proposals) {
                if (stopping() || now_ms() >= deadline) return best_loss;
                if (!tested.insert(trial_key(moves)).second) continue;
                ++trial_count;
                BookTrial trial;
                trial.moves = std::move(moves);
                trial.verdict = verify(incumbent, trial.moves, std::min(deadline, now_ms() + 45000), trial.totals);
                if (report) report(trial);
                if (trial.verdict == BookVerification::approved) return trial;
                if (trial.verdict == BookVerification::loss &&
                        (best_loss.verdict != BookVerification::loss || trial.score() > best_loss.score()))
                    best_loss = std::move(trial);
            }
        }
        return best_loss;
    }

    const Json& observations() const { return graph.observations(); }
    int searches() const { return search_count; }
    int replays() const { return replay_count; }
    int incomplete_searches() const { return incomplete_search_count; }
    int comparisons() const { return comparison_count; }
    int completed_comparisons() const { return completed_comparison_count; }
    int trials() const { return trial_count; }
    bool candidates_exhausted() const { return exhausted; }
};

} // namespace flipsight
