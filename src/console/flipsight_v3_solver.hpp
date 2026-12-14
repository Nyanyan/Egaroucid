/* Egaroucid Project: FlipSight v3 Native In-Process Non-Losing Book Solver (CEGAR + Warm TT). GPL-3.0-or-later. */
#pragma once
#include "flipsight_book_learning.hpp"
#include <algorithm>
#include <bit>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace flipsight {

struct V3SolverConfig {
    Millis verify_time_ms = 10000;
    Millis deep_time_ms = 10000;
    int hint_level = 21;
    int max_iters = 12;
    bool run_strong_gate = true;
};

struct V3MoveState {
    int static_val = 0;
    int rank = 0;
    std::optional<int> pinned_val;
    int pinned_rank = 0;
    std::optional<int> refuted_val;
    int refuted_count = 0;
};

struct V3Node {
    std::map<int, V3MoveState> moves; // keyed by representative policy (0..63)
};

class V3BookDAG {
    std::unordered_map<Board, V3Node, Contest_book_hash> nodes;

public:
    static int effective_val(const V3MoveState& mv) {
        int base = (mv.pinned_val && mv.pinned_rank >= mv.rank) ? *mv.pinned_val : mv.static_val;
        if (mv.refuted_val) return std::min(base, *mv.refuted_val);
        return base;
    }

    size_t node_count() const { return nodes.size(); }

    int seed_from_contest_book(const Contest_book& book) {
        int count = 0;
        for (const auto& [rep_board, entry] : book.all_entries()) {
            const int empties = HW2 - rep_board.n_discs();
            const int rank = empties <= 30 ? 100 : (empties <= 45 ? 50 : 35);
            auto& node = nodes[rep_board];
            for (const auto& m : entry.moves) {
                if (!is_valid_policy(m.policy)) continue;
                if (node.moves.find(m.policy) == node.moves.end()) {
                    V3MoveState st;
                    st.static_val = m.value;
                    st.rank = rank;
                    node.moves.emplace(m.policy, st);
                }
            }
            ++count;
        }
        return count;
    }

    void upsert_move(const Board& board, int policy, int val, int rank) {
        int sym = 0;
        Board key = representative_board(board, &sym);
        int rep_pol = convert_coord_to_representative_board(policy, sym);
        auto& node = nodes[key];
        auto it = node.moves.find(rep_pol);
        if (it == node.moves.end()) {
            V3MoveState st;
            st.static_val = val;
            st.rank = rank;
            node.moves.emplace(rep_pol, st);
        } else if (rank >= it->second.rank) {
            it->second.static_val = val;
            it->second.rank = rank;
        }
    }

    void mark_refuted(const Board& board, int policy, int outcome_val) {
        int sym = 0;
        Board key = representative_board(board, &sym);
        int rep_pol = convert_coord_to_representative_board(policy, sym);
        auto& node = nodes[key];
        auto it = node.moves.find(rep_pol);
        if (it == node.moves.end()) {
            V3MoveState st;
            st.static_val = outcome_val;
            st.rank = 20;
            st.refuted_val = outcome_val;
            st.refuted_count = 1;
            node.moves.emplace(rep_pol, st);
        } else {
            auto& mv = it->second;
            mv.refuted_val = mv.refuted_val ? std::min(*mv.refuted_val, outcome_val) : outcome_val;
            mv.refuted_count += 1;
        }
    }

    const V3MoveState* find_move(const Board& board, int policy) const {
        int sym = 0;
        Board key = representative_board(board, &sym);
        auto nit = nodes.find(key);
        if (nit == nodes.end()) return nullptr;
        int rep_pol = convert_coord_to_representative_board(policy, sym);
        auto mit = nit->second.moves.find(rep_pol);
        return mit == nit->second.moves.end() ? nullptr : &mit->second;
    }

    bool has_node(const Board& board) const {
        return nodes.find(representative_board(board)) != nodes.end();
    }

    std::optional<std::tuple<int, int, int>> best_move_info(const Board& rep_board) const {
        auto it = nodes.find(rep_board);
        if (it == nodes.end() || it->second.moves.empty()) return {};
        int best_pol = MOVE_UNDEFINED;
        int best_eff = -999;
        int best_rank = 0;
        std::tuple<int, int, int> best_key{-9999, -9999, -9999};
        for (const auto& [pol, mv] : it->second.moves) {
            int eff = effective_val(mv);
            int rk = std::max(mv.rank, mv.pinned_rank);
            auto k = std::make_tuple(eff, -mv.refuted_count, rk);
            if (best_pol == MOVE_UNDEFINED || k > best_key) {
                best_key = k;
                best_pol = pol;
                best_eff = eff;
                best_rank = rk;
            }
        }
        if (best_pol == MOVE_UNDEFINED) return {};
        return std::make_tuple(best_pol, best_eff, best_rank);
    }

    int minimax_backup() {
        std::vector<std::pair<int, Board>> order;
        order.reserve(nodes.size());
        for (const auto& [b, _] : nodes) order.emplace_back(b.n_discs(), b);
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int updated = 0;
        for (const auto& [_, b] : order) {
            auto& node = nodes.at(b);
            uint64_t legal = b.get_legal();
            for (auto& [pol, mv] : node.moves) {
                if (!is_valid_policy(pol) || !(legal & (1ULL << pol))) continue;
                Board child = book_after(b, pol);
                if (child.is_end()) {
                    mv.pinned_val = -(child.count_player() - child.count_opponent());
                    mv.pinned_rank = 120;
                    ++updated;
                    continue;
                }
                int sign = -1;
                if (!child.get_legal()) {
                    child.pass();
                    sign = 1;
                }
                auto cinfo = best_move_info(representative_board(child));
                if (!cinfo) continue;
                int cval = std::get<1>(*cinfo);
                int crank = std::get<2>(*cinfo);
                if (crank > mv.rank) {
                    mv.pinned_val = sign * cval;
                    mv.pinned_rank = crank;
                    ++updated;
                }
            }
        }
        return updated;
    }

    Contest_book export_contest_book() const {
        Contest_book cb;
        for (const auto& [rep_board, node] : nodes) {
            if (node.moves.empty()) continue;
            uint64_t legal = rep_board.get_legal();
            struct Ranked {
                std::tuple<int, int, int> key;
                int pol;
                int eff;
            };
            std::vector<Ranked> ranked;
            ranked.reserve(node.moves.size());
            for (const auto& [pol, mv] : node.moves) {
                if (!is_valid_policy(pol) || !(legal & (1ULL << pol))) continue;
                int eff = effective_val(mv);
                int rk = std::max(mv.rank, mv.pinned_rank);
                ranked.push_back({std::make_tuple(eff, -mv.refuted_count, rk), pol, eff});
            }
            if (ranked.empty()) continue;
            std::sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) { return a.key > b.key; });
            Contest_book_entry entry;
            entry.value = ranked[0].eff;
            entry.moves.emplace_back(ranked[0].pol, entry.value);
            for (size_t i = 1; i < ranked.size(); ++i) {
                int capped = (ranked[i].eff == entry.value) ? (entry.value - 1) : ranked[i].eff;
                entry.moves.emplace_back(ranked[i].pol, capped);
            }
            cb.set_entry(rep_board, std::move(entry));
        }
        return cb;
    }
};

struct V3RecordedMatch {
    int64_t match_id = 0;
    std::string start;
    std::vector<BookLesson::Line> lines;
};

struct V3PlayedPly {
    int ply = 0;
    int turn = 1;
    Board board;
    uint64_t legal = 0;
    int empties = 0;
    int policy = MOVE_UNDEFINED;
    bool is_weak = false;
    bool from_book = false;
    bool forced_one = false;
    bool is_pass = false;
};

struct V3LegResult {
    int leg = 0;
    int own = 1;
    std::string start;
    int final_weak = 0;
    int weak_book_hits = 0;
    int weak_search_moves = 0;
    Millis elapsed_ms = 0;
    std::vector<V3PlayedPly> plies;
};

struct V3GateResult {
    std::string gate; // "recorded_opp" or "strong_opp"
    int64_t match_id = 0;
    int sum_weak = 0;
    bool passed = false;
    std::vector<V3LegResult> legs;
};

struct V3SolveOutcome {
    bool passed = false;
    bool interrupted = false;
    int iterations = 0;
    size_t book_entries = 0;
    Contest_book final_book;
    Json final_gates = Json::array();
};

using V3TimeSearchFn = std::function<std::optional<Search_result>(const Board&, uint64_t, Millis)>;
using V3HintMovesFn = std::function<std::vector<std::pair<int, int>>(const Board&, uint64_t, int, int)>;

class V3BookSolver {
    std::string canonical_start;
    std::vector<V3RecordedMatch> recorded_matches;
    V3TimeSearchFn time_search;
    V3HintMovesFn hint_moves;
    std::function<bool()> stopping;
    V3SolverConfig cfg;

    static int64_t parse_match_id_from_key(const std::string& key) {
        try {
            auto j = Json::parse(key);
            if (j.is_array() && !j.empty() && j[0].is_number_integer()) return j[0].get<int64_t>();
        } catch (...) {}
        return 0;
    }

    static std::vector<V3RecordedMatch> extract_matches(const Json& archive_data, const BookLesson& current) {
        std::vector<V3RecordedMatch> out;
        bool included_current = false;
        if (archive_data.is_object() && archive_data.contains("records") && archive_data["records"].is_object()) {
            for (const auto& [rkey, rec] : archive_data["records"].items()) {
                if (!rec.is_object() || !rec.contains("start") || !rec.contains("lines")) continue;
                const auto& lines_j = rec["lines"];
                if (!lines_j.is_array() || lines_j.size() != 2) continue;
                std::vector<BookLesson::Line> parsed_lines;
                bool valid = true;
                int weak_sum = 0;
                bool has_scores = true;
                for (const auto& lj : lines_j) {
                    if (!lj.is_object() || !lj.contains("own") || !lj.contains("moves")) { valid = false; break; }
                    int own = lj["own"].is_number_integer() ? lj["own"].get<int>() : 0;
                    if (own != 1 && own != 2) { valid = false; break; }
                    History hist;
                    if (!lj["moves"].is_array() || lj["moves"].empty()) { valid = false; break; }
                    for (const auto& mj : lj["moves"]) {
                        if (!mj.is_array() || mj.size() != 2 || !mj[0].is_number_integer() || !mj[1].is_number_integer()) {
                            valid = false; break;
                        }
                        hist.emplace_back(mj[0].get<int>(), mj[1].get<int>());
                    }
                    if (!valid) break;
                    std::optional<int> bscore;
                    if (lj.contains("score") && lj["score"].is_number_integer()) {
                        bscore = lj["score"].get<int>();
                        weak_sum += (own == 1) ? *bscore : -*bscore;
                    } else {
                        has_scores = false;
                    }
                    parsed_lines.push_back({std::move(hist), own, bscore});
                }
                if (!valid) continue;
                bool is_cur = (rkey == current.match_key);
                bool is_loss = rec.value("lost", false) || (has_scores && weak_sum < 0);
                if (!is_cur && !is_loss) continue;
                if (is_cur) included_current = true;
                out.push_back({parse_match_id_from_key(rkey), rec["start"].get<std::string>(), std::move(parsed_lines)});
            }
        }
        if (!included_current && current.lines.size() == 2) {
            out.push_back({parse_match_id_from_key(current.match_key), current.start, current.lines});
        }
        return out;
    }

    std::optional<int> eval_child_move(const Board& board, int policy) {
        Board child = book_after(board, policy);
        if (child.is_end()) return -(child.count_player() - child.count_opponent());
        uint64_t clegal = child.get_legal();
        if (!clegal) {
            child.pass();
            clegal = child.get_legal();
            auto res = time_search(child, clegal, cfg.deep_time_ms);
            if (!res) return {};
            return res->value;
        }
        auto res = time_search(child, clegal, cfg.deep_time_ms);
        if (!res) return {};
        return -res->value;
    }

    std::optional<V3LegResult> play_leg(
        int leg_idx,
        const std::string& start,
        int own,
        const BookLesson::Line* recorded_line,
        const Contest_book& cand_book
    ) {
        const auto t0 = now_ms();
        std::unordered_map<Board, int, Contest_book_hash> opp_moves;
        if (recorded_line) {
            auto rline = replay_line(start, recorded_line->moves);
            for (const auto& ply : rline.moves) {
                if (ply.turn != own && ply.policy != HW2) {
                    opp_moves.emplace(ply.board, ply.policy);
                }
            }
        }

        auto pos = opening_position(start);
        V3LegResult res;
        res.leg = leg_idx;
        res.own = own;
        res.start = start;
        int ply_num = 0;

        while (!pos.board.is_end()) {
            if (stopping()) return {};
            uint64_t legal = pos.board.get_legal();
            if (!legal) {
                pos.board.pass();
                pos.turn = 3 - pos.turn;
                V3PlayedPly pp;
                pp.ply = ply_num;
                pp.turn = 3 - pos.turn;
                pp.is_pass = true;
                res.plies.push_back(pp);
                continue;
            }
            ++ply_num;
            bool is_weak = (pos.turn == own);
            bool single = std::has_single_bit(legal);
            int chosen = MOVE_UNDEFINED;
            bool from_book = false;

            if (is_weak) {
                if (single) {
                    chosen = std::countr_zero(legal);
                } else {
                    Search_result bres;
                    if (cand_book.get_search_result(pos.board, &bres) && is_valid_policy(bres.policy) &&
                        (legal & (1ULL << bres.policy))) {
                        chosen = bres.policy;
                        from_book = true;
                        ++res.weak_book_hits;
                    } else {
                        auto sres = time_search(pos.board, legal, cfg.verify_time_ms);
                        if (!sres) return {};
                        chosen = sres->policy;
                        ++res.weak_search_moves;
                    }
                }
            } else {
                if (single) {
                    chosen = std::countr_zero(legal);
                } else {
                    auto oit = opp_moves.find(pos.board);
                    if (oit != opp_moves.end() && is_valid_policy(oit->second) && (legal & (1ULL << oit->second))) {
                        chosen = oit->second;
                    } else {
                        auto sres = time_search(pos.board, legal, cfg.verify_time_ms);
                        if (!sres) return {};
                        chosen = sres->policy;
                    }
                }
            }

            V3PlayedPly pp;
            pp.ply = ply_num;
            pp.turn = pos.turn;
            pp.board = pos.board;
            pp.legal = legal;
            pp.empties = HW2 - pos.board.n_discs();
            pp.policy = chosen;
            pp.is_weak = is_weak;
            pp.from_book = from_book;
            pp.forced_one = single;
            res.plies.push_back(pp);

            if (!pos.play(pos.turn, 63 - chosen)) return {};
        }

        int diff = pos.board.count_player() - pos.board.count_opponent();
        res.final_weak = (pos.turn == own) ? diff : -diff;
        res.elapsed_ms = now_ms() - t0;
        return res;
    }

    static Json gates_to_json(const std::vector<V3GateResult>& gates) {
        Json arr = Json::array();
        for (const auto& g : gates) {
            Json legs_j = Json::array();
            for (const auto& l : g.legs) {
                legs_j.push_back({
                    {"leg", l.leg},
                    {"weak_color", l.own == 1 ? "B" : "W"},
                    {"selfplay_final_weak", l.final_weak},
                    {"weak_book_hits", l.weak_book_hits},
                    {"weak_search_moves", l.weak_search_moves},
                    {"elapsed_ms", l.elapsed_ms}
                });
            }
            arr.push_back({
                {"gate", g.gate},
                {"match_id", g.match_id},
                {"sum_weak", g.sum_weak},
                {"passed", g.passed},
                {"legs", legs_j}
            });
        }
        return arr;
    }

    bool audit_and_refine(V3BookDAG& dag, const V3GateResult& failing_gate) {
        for (const auto& leg : failing_gate.legs) {
            if (stopping()) return false;
            const int score_actual = leg.final_weak;

            struct AuditedPly {
                V3PlayedPly pp;
                std::vector<std::pair<int, int>> hints; // (policy, score)
                std::optional<int> played_hint_score;
                std::vector<std::pair<int, int>> alts;
                int alt_gain = -999;
            };

            std::vector<AuditedPly> weak_plies;
            std::vector<size_t> offbook_blunders;
            std::vector<size_t> inbook_candidates;

            for (const auto& pp : leg.plies) {
                if (stopping()) return false;
                if (!pp.is_weak || pp.is_pass || pp.forced_one) continue;
                AuditedPly ap;
                ap.pp = pp;
                if (pp.empties >= 14) {
                    int lvl = (pp.empties <= 18) ? 24 : std::min(cfg.hint_level, 21);
                    ap.hints = hint_moves(pp.board, pp.legal, 6, lvl);
                    if (stopping()) return false;
                    if (!ap.hints.empty()) {
                        for (const auto& [hp, hsc] : ap.hints) {
                            if (hp == pp.policy) { ap.played_hint_score = hsc; break; }
                        }
                        const int best_pol = ap.hints[0].first;
                        const int best_sc = ap.hints[0].second;
                        if (!pp.from_book) {
                            if (!ap.played_hint_score || (best_sc - *ap.played_hint_score >= 2) ||
                                (best_pol != pp.policy && best_sc >= score_actual + 2)) {
                                offbook_blunders.push_back(weak_plies.size());
                            }
                        } else {
                            for (const auto& [hp, hsc] : ap.hints) {
                                if (hp == pp.policy) continue;
                                const auto* mv = dag.find_move(pp.board, hp);
                                if (mv) {
                                    if (mv->refuted_val && *mv->refuted_val <= score_actual) continue;
                                    if (mv->rank >= 60 && V3BookDAG::effective_val(*mv) <= score_actual) continue;
                                }
                                ap.alts.emplace_back(hp, hsc);
                            }
                            if (!ap.alts.empty()) {
                                ap.alt_gain = ap.alts[0].second - score_actual;
                                inbook_candidates.push_back(weak_plies.size());
                            }
                        }
                    }
                }
                weak_plies.push_back(std::move(ap));
            }

            bool fixed_this_leg = false;

            // 1) Off-book blunder: bridge from book exit through first blunder + deep-eval top-3 alternatives
            if (!offbook_blunders.empty()) {
                const auto& twp = weak_plies[offbook_blunders[0]];
                for (const auto& wp : weak_plies) {
                    if (!wp.pp.from_book && wp.pp.ply < twp.pp.ply) {
                        int bsc = wp.played_hint_score.value_or(score_actual);
                        int rank = wp.pp.empties <= 26 ? 100 : 40;
                        dag.upsert_move(wp.pp.board, wp.pp.policy, bsc, rank);
                    }
                }
                dag.mark_refuted(twp.pp.board, twp.pp.policy, score_actual);
                int evaluated = 0;
                for (const auto& [hb, _] : twp.hints) {
                    if (hb == twp.pp.policy) continue;
                    if (stopping()) return false;
                    auto sc_deep = eval_child_move(twp.pp.board, hb);
                    if (!sc_deep) return false;
                    int rank = twp.pp.empties <= 28 ? 100 : 60;
                    dag.upsert_move(twp.pp.board, hb, *sc_deep, rank);
                    if (*sc_deep < score_actual) dag.mark_refuted(twp.pp.board, hb, *sc_deep);
                    if (++evaluated >= 3) break;
                }
                fixed_this_leg = true;
            }

            // 2) In-book blunder / horizon trap (with anti-loop fix)
            std::vector<size_t> promising;
            for (size_t idx : inbook_candidates) {
                if (weak_plies[idx].alt_gain >= 1) promising.push_back(idx);
            }
            if (!promising.empty()) {
                std::sort(promising.begin(), promising.end(), [&](size_t a, size_t b) {
                    return std::make_pair(weak_plies[a].alt_gain, weak_plies[a].pp.ply) >
                           std::make_pair(weak_plies[b].alt_gain, weak_plies[b].pp.ply);
                });
                const size_t limit_p = std::min<size_t>(4, promising.size());
                for (size_t pi = 0; pi < limit_p; ++pi) {
                    const auto& twp = weak_plies[promising[pi]];
                    dag.mark_refuted(twp.pp.board, twp.pp.policy, score_actual);
                    std::optional<int> best_deep;
                    const size_t limit_a = std::min<size_t>(3, twp.alts.size());
                    for (size_t ai = 0; ai < limit_a; ++ai) {
                        if (stopping()) return false;
                        int cb = twp.alts[ai].first;
                        auto sc_deep = eval_child_move(twp.pp.board, cb);
                        if (!sc_deep) return false;
                        int rank = twp.pp.empties <= 28 ? 100 : 60;
                        dag.upsert_move(twp.pp.board, cb, *sc_deep, rank);
                        if (*sc_deep < score_actual) dag.mark_refuted(twp.pp.board, cb, *sc_deep);
                        if (!best_deep || *sc_deep > *best_deep) best_deep = *sc_deep;
                    }
                    if (best_deep && *best_deep >= score_actual) {
                        fixed_this_leg = true;
                        break;
                    }
                }
            }

            // 3) Fallback guarantee (anti-cycle)
            if (!fixed_this_leg) {
                bool fallback_done = false;
                int fallback_evals = 0;
                for (auto it = weak_plies.rbegin(); it != weak_plies.rend(); ++it) {
                    const auto& twp = *it;
                    if (!twp.pp.from_book) continue;
                    dag.mark_refuted(twp.pp.board, twp.pp.policy, score_actual);
                    int cand = MOVE_UNDEFINED;
                    for (const auto& [hb, _] : twp.hints) {
                        if (hb == twp.pp.policy) continue;
                        const auto* mv = dag.find_move(twp.pp.board, hb);
                        if (mv) {
                            if (mv->refuted_val && *mv->refuted_val <= score_actual) continue;
                            if (mv->rank >= 60 && V3BookDAG::effective_val(*mv) <= score_actual) continue;
                        }
                        cand = hb;
                        break;
                    }
                    if (cand != MOVE_UNDEFINED) {
                        if (stopping()) return false;
                        auto sc_deep = eval_child_move(twp.pp.board, cand);
                        if (!sc_deep) return false;
                        ++fallback_evals;
                        int rank = twp.pp.empties <= 28 ? 100 : 60;
                        dag.upsert_move(twp.pp.board, cand, *sc_deep, rank);
                        if (*sc_deep < score_actual) dag.mark_refuted(twp.pp.board, cand, *sc_deep);
                        if (*sc_deep >= score_actual || fallback_evals >= 4) {
                            fallback_done = true;
                            break;
                        }
                    }
                }
                if (!fallback_done) {
                    for (const auto& twp : weak_plies) {
                        if (!twp.pp.from_book) {
                            if (stopping()) return false;
                            auto sres = time_search(twp.pp.board, twp.pp.legal, cfg.deep_time_ms);
                            if (!sres) return false;
                            dag.upsert_move(twp.pp.board, sres->policy, sres->value, 60);
                            break;
                        }
                    }
                }
            }
        }
        dag.minimax_backup();
        return true;
    }

public:
    V3BookSolver(
        const Json& archive_data,
        const BookLesson& current_lesson,
        V3TimeSearchFn time_search_fn,
        V3HintMovesFn hint_moves_fn,
        std::function<bool()> stopping_fn,
        V3SolverConfig config = {}
    ) : recorded_matches(extract_matches(archive_data, current_lesson)),
        time_search(std::move(time_search_fn)),
        hint_moves(std::move(hint_moves_fn)),
        stopping(std::move(stopping_fn)),
        cfg(config) {
        if (!contest_book_representative_start(current_lesson.start, &canonical_start)) {
            canonical_start = current_lesson.start;
        }
    }

    V3SolveOutcome solve(
        const Contest_book& incumbent,
        const std::function<void(int, const Json&, bool)>& on_iter = {}
    ) {
        V3SolveOutcome out;
        V3BookDAG dag;
        dag.seed_from_contest_book(incumbent);
        dag.minimax_backup();

        for (int iter = 1; iter <= cfg.max_iters; ++iter) {
            if (stopping()) { out.interrupted = true; return out; }
            out.iterations = iter;
            Contest_book cand = dag.export_contest_book();

            std::vector<V3GateResult> gates;
            bool all_passed = true;

            // Gate 1: all recorded lost matches on this start
            for (const auto& m : recorded_matches) {
                V3GateResult g;
                g.gate = "recorded_opp";
                g.match_id = m.match_id;
                int sum = 0;
                for (int li = 0; li < 2; ++li) {
                    auto lr = play_leg(li, m.start, m.lines[li].own, &m.lines[li], cand);
                    if (!lr) { out.interrupted = true; return out; }
                    sum += lr->final_weak;
                    g.legs.push_back(std::move(*lr));
                }
                g.sum_weak = sum;
                g.passed = (sum >= 0);
                if (!g.passed) all_passed = false;
                gates.push_back(std::move(g));
            }

            // Gate 2: unconstrained strong opponent from canonical start
            if (cfg.run_strong_gate) {
                V3GateResult g;
                g.gate = "strong_opp";
                g.match_id = 0;
                int sum = 0;
                for (int li = 0; li < 2; ++li) {
                    int own = (li == 0) ? 1 : 2;
                    auto lr = play_leg(li, canonical_start, own, nullptr, cand);
                    if (!lr) { out.interrupted = true; return out; }
                    sum += lr->final_weak;
                    g.legs.push_back(std::move(*lr));
                }
                g.sum_weak = sum;
                g.passed = (sum >= 0);
                if (!g.passed) all_passed = false;
                gates.push_back(std::move(g));
            }

            Json gates_j = gates_to_json(gates);
            if (on_iter) on_iter(iter, gates_j, all_passed);

            if (all_passed) {
                // Record verified off-book Weak moves into DAG so live Weak plays them in 0ms
                for (const auto& g : gates) {
                    for (const auto& leg : g.legs) {
                        for (const auto& pp : leg.plies) {
                            if (pp.is_weak && !pp.is_pass && !pp.from_book && !pp.forced_one && pp.empties >= 16) {
                                if (!dag.has_node(pp.board)) {
                                    dag.upsert_move(pp.board, pp.policy, leg.final_weak, 55);
                                }
                            }
                        }
                    }
                }
                out.final_book = dag.export_contest_book();
                out.book_entries = out.final_book.all_entries().size();
                out.final_gates = std::move(gates_j);
                out.passed = true;
                return out;
            }

            // Pick worst failing gate (prioritize Gate 1 recorded_opp, then Gate 2 strong_opp)
            const V3GateResult* worst = nullptr;
            for (const auto& g : gates) {
                if (g.passed) continue;
                if (!worst) { worst = &g; continue; }
                int p_g = (g.gate == "recorded_opp") ? 0 : 1;
                int p_w = (worst->gate == "recorded_opp") ? 0 : 1;
                if (std::make_pair(p_g, g.sum_weak) < std::make_pair(p_w, worst->sum_weak)) worst = &g;
            }
            if (!worst || !audit_and_refine(dag, *worst)) {
                out.interrupted = true;
                return out;
            }
            out.final_gates = std::move(gates_j);
        }
        return out;
    }
};

} // namespace flipsight
