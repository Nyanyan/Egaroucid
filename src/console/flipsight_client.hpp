/*
    Egaroucid Project
    @file flipsight_client.hpp
        Nonblocking FlipSight match, search, and move lifecycle
    @license GPL-3.0-or-later
*/
#pragma once
#include <condition_variable>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include "flipsight_http.hpp"
#include "flipsight_log.hpp"

namespace flipsight {
struct Reply {
    int status = 0;
    Json data;
    Millis started = 0, received = 0;
    std::string error;
    Millis retry_after = 0;
    bool ok() const { return status == 200 && data.is_object() && data.value("ok", false); }
};
using Call = std::function<Reply(const Json&, std::atomic_bool&)>;

// All poll and move workers share the same cooldown and request budget.
class RequestGate {
    std::mutex mutex;
    std::deque<Millis> history;
    Millis next = 0, cooldown = 0, interval;
public:
    explicit RequestGate(bool low_level) : interval(low_level ? 300 : 0) {}
    bool wait(std::atomic_bool& stop) {
        while (!stop) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto now = now_ms();
                while (!history.empty() && history.front() <= now - 60000) history.pop_front();
                Millis ready = std::max(next, cooldown);
                if (interval && history.size() >= 200) ready = std::max(ready, history.front() + 60000);
                if (now >= ready) {
                    next = now + interval;
                    history.push_back(now);
                    return true;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return false;
    }
    void defer(Millis delay) {
        std::lock_guard<std::mutex> lock(mutex);
        cooldown = std::max(cooldown, now_ms() + std::max<Millis>(1000, delay));
    }
};

inline Reply request(HttpTransport& transport, RequestGate& gate, const Json& body, std::atomic_bool& stop) {
    Reply reply;
    if (!gate.wait(stop)) return reply;
    try {
        auto response = transport.call(body, stop);
        reply.status = response.status;
        reply.started = response.started;
        reply.received = response.received;
        reply.retry_after = response.retry_after;
        if (response.status == 429 || response.status == 503) gate.defer(response.retry_after);
        if (!response.body.empty() && response.status != 401 && response.status != 403) {
            auto data = Json::parse(response.body);
            if (data.is_object()) {
                reply.data = data;
                // Only a known identifier may leave the response parser.
                static const std::set<std::string> codes = {"illegal_move", "stale_revision", "not_your_turn",
                    "leg_finished", "match not running", "match timed out", "stale room revision",
                    "invalid move coordinate", "move outside board", "bot busy", "challenge expired or answered",
                    "engine thread limit exceeded", "both bots must be connected", "unsupported game mode",
                    "bot already has an active match", "bot challenge repeat limit", "site bot variant matches are full"};
                if (data.contains("error") && data["error"].is_string() && codes.count(data["error"].get<std::string>()))
                    reply.error = data["error"].get<std::string>();
            }
        }
    } catch (...) { if (reply.status == 200) reply.status = 0; }
    return reply;
}

struct ClockSync {
    Millis upper_offset = 0, sampled = 0;
    void observe(Millis server, Millis started, Millis received) {
        upper_offset = server - started;
        sampled = received;
    }
    std::optional<Millis> project(Millis server, Millis received) const {
        if (!sampled) return {};
        Millis projected = server - upper_offset;
        if (projected > received + 1000 || received - projected > 120000) return {};
        return std::min(projected, received);
    }
};

// has_value: value is the search (or book) value of policy, so it may be sent as the move's evaluation.
struct MoveResult {
    int policy = 64, value = 0, depth = 0; uint64_t nodes = 0; Millis elapsed = 0; double probability = 0;
    bool has_value = false;
};
// Search(leg, pondering, thread id, searching flag, budget, stop): budget is the clock the time allocation may use
// (game clock minus a margin); the search must end within stop milliseconds (stop <= budget; the server's
// first-move limit can make it shorter).
using Search = std::function<MoveResult(const Leg&, bool, int, bool*, Millis, Millis)>;
using Quota = std::function<void(int, int)>;
using Grow = std::function<void(int)>;
using Age = std::function<void()>;

struct FinishedMatch {
    Json snapshot, record;
    int participant;
    std::string initial_board;
    std::optional<History> opening;
    bool lost = false;
};
using FinishMatch = std::function<void(FinishedMatch)>;

inline bool match_finished_by_discs(const Json& snapshot, const Json& state, const Json& record) {
    const auto status = snapshot.value("status", std::string());
    if (status == "aborted" || status == "timeout" || status == "stopped") return false;
    auto check_reason = [](const Json& obj) -> bool {
        if (!obj.is_object() || !obj.contains("finish_reason") || !obj["finish_reason"].is_string()) return true;
        const auto reason = obj["finish_reason"].get<std::string>();
        return reason.empty() || reason == "discs";
    };
    if (!check_reason(snapshot) || !check_reason(state) || !check_reason(record)) return false;
    if (state.is_object()) {
        const auto st = state.value("status", std::string());
        if (st == "aborted" || st == "timeout" || st == "stopped") return false;
        const auto legs = state.value("legs", Json());
        if (legs.is_array()) {
            for (const auto& leg : legs) {
                if (!leg.is_object()) continue;
                const auto ls = leg.value("status", std::string());
                if (ls == "aborted" || ls == "timeout" || ls == "stopped") return false;
                if (!check_reason(leg)) return false;
            }
        }
    }
    return true;
}

inline bool match_lost(const Json& snapshot, const Json& state, const Json& record, int participant) {
    if (!match_finished_by_discs(snapshot, state, record) || !supported(snapshot)) return false;
    if (record.is_object() && record.contains("result")) return record["result"] == "loss";
    if (!state.is_object()) return false;
    if (snapshot.value("status", std::string()) != "finished" && state.value("status", std::string()) != "finished") return false;
    const auto winner = state.value("winner", Json());
    if (winner.is_number_integer()) return winner == 1 - participant;
    const auto totals = state.value("totals", Json());
    if (totals.is_array() && totals.size() == 2 && totals[0].is_number_integer() && totals[1].is_number_integer())
        return integer(totals[participant]) < integer(totals[1 - participant]);
    // Human matches may have only one board's score.
    const auto legs = state.value("legs", Json());
    if (integer(snapshot.at("id")) > 0 || !legs.is_array() || legs.size() != 1 || !legs[0].is_object() || active(legs[0]))
        return false;
    const auto scores = legs[0].value("result_discs", legs[0].value("discs", Json()));
    int own = black_participant(legs[0], 0) == participant ? 0 : 1;
    return scores.is_array() && scores.size() == 2 && scores[0].is_number_integer() && scores[1].is_number_integer() &&
        integer(scores[own]) < integer(scores[1 - own]);
}

class Controller {
public:
    struct Job {
        Leg leg;
        int id;
        bool pondering, searching = true, sent = false, rejected = false;
        bool move_stream_request = false, move_in_history = false;
        int attempts = 0;
        Millis started = 0, failed_at = 0, ready_at = 0;
        std::atomic_bool cancel{false};
        std::future<MoveResult> search;
        std::future<Reply> send;
        std::optional<MoveResult> result;
    };
private:
    struct Match {
        Json snapshot;
        Millis server_now = -1;
        bool divided = false;
        std::vector<Leg> legs;
        int board_count = 0;
        bool seen_running = false, completed = false;
        bool result_reported = false;
    };
    // Only games that can still require an action belong in the scheduling loops.
    std::map<Millis, Match> matches;
    std::map<Millis, Match> closed_matches;
    std::map<Millis, Millis> conflicts;
    Json bot_info = Json::object();
    std::map<std::string, std::string> bot_names;

    void remember_bot_names(const Json& payload) {
        auto ingest = [&](const char* key) {
            if (!payload.contains(key) || !payload.at(key).is_array()) return;
            for (const auto& b : payload.at(key)) {
                if (!b.is_object() || !b.contains("id")) continue;
                auto name = b.value("name", std::string());
                if (!name.empty()) bot_names[b.at("id").dump()] = std::move(name);
            }
        };
        ingest("bots");
        ingest("record_bots");
    }
    void add_opponent_fields(Json& fields, const Json& snapshot, const Json& state) const {
        const auto bot_a = snapshot.value("bot_a", Json());
        const auto bot_b = snapshot.value("bot_b", Json());
        int own = same_id(bot_a, bot_id) ? 0 : same_id(bot_b, bot_id) ? 1 : -1;
        Json opp_id = (own == 0) ? bot_b : (own == 1 ? bot_a : Json());
        if (!opp_id.is_null()) fields["opponent_bot_id"] = opp_id;
        std::string opp_name;
        if (own == 0) opp_name = snapshot.value("bot_b_name", std::string());
        else if (own == 1) opp_name = snapshot.value("bot_a_name", std::string());
        if (opp_name.empty()) opp_name = snapshot.value("opponent_name", std::string());
        if (opp_name.empty() && snapshot.contains("opponent") && snapshot.at("opponent").is_object())
            opp_name = snapshot.at("opponent").value("name", std::string());
        if (opp_name.empty() && !opp_id.is_null()) {
            auto it = bot_names.find(opp_id.dump());
            if (it != bot_names.end()) opp_name = it->second;
        }
        if (!opp_name.empty()) fields["opponent_name"] = opp_name;
        if (state.is_object() && state.contains("engine_start") && state.at("engine_start").is_array()) {
            for (const auto& entry : state.at("engine_start")) {
                if (!entry.is_object() || !entry.contains("bot_id")) continue;
                bool is_opp = !opp_id.is_null() ? same_id(entry.at("bot_id"), opp_id) : !same_id(entry.at("bot_id"), bot_id);
                if (!is_opp) continue;
                auto eng = entry.value("engine", std::string());
                if (!eng.empty()) fields["opponent_engine"] = eng;
                break;
            }
        }
    }
    bool synchronized = true;
    bool move_events = false;
    bool draining = false;
    std::map<std::pair<Millis, int>, std::unique_ptr<Job>> jobs;
    std::vector<std::unique_ptr<Job>> retired;
    std::map<Millis, std::array<int, 2>> ids;
    Search search_fn;
    Call call_fn;
    Quota quota_fn;
    Grow grow_fn;
    Age age_fn;
    Event log_fn;
    int threads_per_board, level, allocated_threads;
    bool ponder;
    Millis transport_ms = 200;
    std::mt19937 retry_random{std::random_device{}()};

    const Match* last_match(Millis id) const {
        auto live = matches.find(id);
        if (live != matches.end()) return &live->second;
        auto closed = closed_matches.find(id);
        return closed == closed_matches.end() ? nullptr : &closed->second;
    }

    static bool same_round(const Json& a, const Json& b) {
        return a.value("room_created_at", Json()) == b.value("room_created_at", Json()) &&
            a.value("round_no", Json()) == b.value("round_no", Json());
    }

    void close_match(Millis id, const Match& match, bool completed, const Match* previous = nullptr) {
        // Keep ordering and result metadata for late events without retaining full boards or transcripts.
        Json summary = Json::object();
        for (const auto* key : {"round_no", "room_created_at"})
            if (match.snapshot.contains(key)) summary[key] = match.snapshot[key];
        const Json empty;
        const auto& state = match.snapshot.contains("state") ? match.snapshot.at("state") : empty;
        if (state.is_object() && state.contains("revision")) summary["state"]["revision"] = state["revision"];
        if (match.seen_running && state.is_object() && state.contains("legs") && state["legs"].is_array()) {
            auto scores = Json::array();
            for (const auto& leg : state["legs"]) {
                auto result = leg.is_object() && !active(leg) ? leg.value("result_discs", leg.value("discs", Json())) : Json();
                scores.push_back({{"result_discs", std::move(result)}});
            }
            summary["state"]["legs"] = std::move(scores);
        }
        Match closed{std::move(summary), match.server_now, false, {}, match.board_count, match.seen_running,
            completed, match.result_reported};
        if (closed.seen_running && !closed.result_reported) {
            Leg opening;
            auto preserve_opening = [&](const Match& source) {
                for (const auto& leg : source.legs) {
                    if (leg.opening) opening.opening = leg.opening;
                    if (!leg.initial_board.empty()) opening.initial_board = leg.initial_board;
                }
            };
            if (previous) preserve_opening(*previous);
            preserve_opening(match);
            if (opening.opening || !opening.initial_board.empty()) closed.legs.push_back(std::move(opening));
        }
        closed_matches.insert_or_assign(id, std::move(closed));
        matches.erase(id);
    }

    void log(const std::string& event, Json fields = Json::object(), bool error = false) const {
        if (log_fn) log_fn(event, std::move(fields), error);
    }
    static Json job_fields(const Job& job) {
        return {{"match_id", job.leg.match_id}, {"leg", job.leg.index}, {"revision", job.leg.revision},
            {"remaining_ms", std::max<Millis>(0, job.leg.deadline - now_ms())}, {"ponder", job.pondering},
            {"thread_id", job.id}, {"black", job.leg.black}, {"white", job.leg.white},
            {"legal", job.leg.legal}, {"color", job.leg.color}, {"turn", job.leg.turn}};
    }

    static bool ready(const std::future<MoveResult>& future) {
        return future.valid() && future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
    }
    void retire(std::unique_ptr<Job> job) {
        if (!job->pondering && job->leg.deadline <= now_ms()) log("clock_expired", job_fields(*job), true);
        log(job->pondering ? "ponder_stopping" : "job_retired", job_fields(*job));
        job->searching = false;
        // An event can confirm the move before its POST reply reaches us.
        if (!job->move_in_history) job->cancel = true;
        retired.push_back(std::move(job));
    }
    bool id_available(int id) const {
        for (const auto& job : retired) if (job->id == id && !job->move_in_history) return false;
        return true;
    }
    void acknowledge(Job& job, const Reply& reply) {
        auto fields = job_fields(job); fields["http_status"] = reply.status;
        fields["http_ms"] = reply.received - reply.started;
        fields["move"] = job.result->policy == 64 ? -1 : 63 - job.result->policy;
        fields["remaining_source"] = "deadline";
        try {
            const auto& source = reply.data.at("match").at("state").at("legs").at(job.leg.index);
            auto remaining = clock_ms(source.at("clocks_ms").at(job.leg.color - 1));
            if (source.value("turn", Json()) == job.leg.color && source.contains("turn_started_ms"))
                remaining -= std::max<Millis>(0, integer(reply.data.at("server_now_ms")) - integer(source.at("turn_started_ms"))) +
                    std::max<Millis>(0, now_ms() - reply.started);
            fields["remaining_ms"] = std::max<Millis>(0, remaining);
            fields["remaining_source"] = "server";
        } catch (...) {}
        log("move_acknowledged", fields);
        job.sent = true;
        if (reply.received >= reply.started) transport_ms = std::clamp<Millis>(reply.received - reply.started, 50, 5000);
    }
    void confirm_stream_moves(Millis match_id, const Json& state) {
        if (!state.is_object() || !state.contains("legs") || !state["legs"].is_array()) return;
        const auto& sources = state["legs"];
        for (size_t i = 0; i < sources.size(); ++i) {
            auto found = jobs.find({match_id, static_cast<int>(i)});
            if (found == jobs.end()) continue;
            auto& job = *found->second;
            if (!job.move_stream_request || !job.send.valid()) continue;
            const auto& source = sources[i];
            size_t index = job.leg.history.size();
            if (!source.is_object() || !source.contains("history") || !source["history"].is_array() ||
                    source["history"].size() <= index) continue;
            const auto& entry = source["history"][index];
            int square = job.result->policy == 64 ? -1 : 63 - job.result->policy;
            if (entry.is_object() && entry.value("color", Json()) == job.leg.color && entry.value("move", Json()) == square)
                job.move_in_history = true;
        }
    }
    void move_event(const Json& event, Millis received, const FinishMatch& finish) {
        Json fields = Json::object();
        try {
            const auto view = event.value("view", Json());
            if (!view.is_string()) throw std::runtime_error("Invalid move event view");
            if (view != "agent") return;
            if (!synchronized) throw std::runtime_error("Move event before stream state");
            auto id = integer(event.at("match_id"));
            fields["match_id"] = id;
            if (id <= 0) throw std::runtime_error("Move event for a non-bot match");
            auto found = matches.find(id);
            if (draining && found != matches.end() && !active(found->second.snapshot) && !found->second.seen_running) return;
            if (found == matches.end()) throw std::runtime_error("Unknown move event match");
            auto leg = integer(event.at("leg"));
            if (leg < 0 || leg > 1) throw std::runtime_error("Unknown move event leg");
            fields["leg"] = leg;
            auto snapshot = found->second.snapshot;
            const auto& state = snapshot.at("state");
            if (snapshot.value("status", std::string()) != "running" || !active(state) ||
                    state.value("version", Json()) != 1 || !supported(snapshot))
                throw std::runtime_error("Move event for an unsupported or inactive match");
            const auto& legs = state.at("legs");
            if (!legs.is_array() || static_cast<size_t>(leg) >= legs.size())
                throw std::runtime_error("Unknown move event leg");
            auto server = integer(event.at("server_now_ms"));
            if (server < 0 || server > std::numeric_limits<Millis>::max() / 2)
                throw std::runtime_error("Invalid move event server time");
            auto replayed = apply_move_event(legs[static_cast<size_t>(leg)], static_cast<int>(leg), event);
            if (!replayed) return;
            auto projected = clock.project(server, received);
            if (!projected) throw std::runtime_error("Cannot project move event server time");
            snapshot["state"]["legs"][static_cast<size_t>(leg)] = std::move(*replayed);
            update({{"matches", Json::array({std::move(snapshot)})}, {"server_now_ms", server}},
                *projected, received, false, finish, Json(), true);
            return;
        } catch (const Json::exception& error) {
            fields["reason"] = "Malformed move event or leg fields";
            fields["json_error_id"] = error.id;
        } catch (const std::runtime_error& error) {
            fields["reason"] = error.what();
        }
        log("move_stream_resync", std::move(fields), true);
        need_resync = move_resync = true;
    }
    std::array<int, 2> allocate_ids(Millis match_id) {
        if (ids.count(match_id)) return ids.at(match_id);
        std::set<int> used;
        for (const auto& item : ids) { used.insert(item.second[0]); used.insert(item.second[1]); }
        for (int i = 0; i < 16; i += 2) if (!used.count(i) && !used.count(i + 1)) {
            ids[match_id] = {i, i + 1};
            return {i, i + 1};
        }
        throw std::runtime_error("FlipSight supports at most eight concurrent matches");
    }
public:
    Json bot_id;
    bool need_resync = false, move_resync = false, denied = false;
    ClockSync clock;

    Controller(int reported_threads, int fixed_level, bool use_ponder, Search search, Call call, Quota quota,
            Grow grow = [](int) {}, Age age = [] {}, Event logger = {})
        : search_fn(std::move(search)), call_fn(std::move(call)), quota_fn(std::move(quota)),
          grow_fn(std::move(grow)), age_fn(std::move(age)), log_fn(std::move(logger)), threads_per_board(reported_threads), level(fixed_level),
          allocated_threads(2 * reported_threads), ponder(use_ponder) {
        grow_fn(allocated_threads);
    }
    ~Controller() { stop(); }
    size_t job_count() const { return jobs.size(); }
    size_t live_match_count() const { return matches.size(); }
    const Job* job(Millis match_id, int leg) const {
        auto found = jobs.find({match_id, leg});
        return found == jobs.end() ? nullptr : found->second.get();
    }
    bool running() const {
        for (const auto& item : matches)
            if (active(item.second.snapshot)) return true;
        return false;
    }
    static bool match_completed(const Json& snapshot) {
        auto ended = [](const Json& item) {
            auto status = item.value("status", std::string());
            return status == "finished" || status == "aborted" || status == "timeout" || status == "stopped";
        };
        if (ended(snapshot)) return true;
        if (!snapshot.contains("state") || !snapshot["state"].contains("legs")) return false;
        const auto& legs = snapshot["state"]["legs"];
        return legs.is_array() && !legs.empty() && std::all_of(legs.begin(), legs.end(), ended);
    }
    void update(const Json& payload, Millis started, Millis received, bool full = true,
            const FinishMatch& finish = {}, const Json& record = Json(), bool from_move = false) {
        remember_bot_names(payload);
        if (payload.contains("bot")) {
            bot_info = payload.at("bot");
            auto id = payload.at("bot").at("id");
            if (bot_id != id) log("connected", {{"bot_id", id}});
            bot_id = id;
        }
        auto server = integer(payload.at("server_now_ms"));
        if (full) clock.observe(server, started, received);
        for (const auto& snapshot : payload.at("matches")) {
            auto match_id = integer(snapshot.at("id"));
            const Match* previous = last_match(match_id);
            const bool same_game = previous && same_round(snapshot, previous->snapshot);
            if (draining && !active(snapshot) && (!same_game || !previous->seen_running)) continue;
            if (previous && previous->server_now > server) {
                log("stale_snapshot", {{"match_id", match_id}, {"server_now_ms", server},
                    {"current_server_now_ms", previous->server_now}}); continue;
            }
            const Json empty;
            const auto& state = snapshot.contains("state") ? snapshot.at("state") : empty;
            if (previous) {
                const auto& old = previous->snapshot;
                if (match_id < 0) {
                    auto room = snapshot.value("room_created_at", Json()), old_room = old.value("room_created_at", Json());
                    if (room < old_room || (room == old_room && snapshot.value("round_no", 0) < old.value("round_no", 0))) continue;
                }
                const auto& old_state = old.contains("state") ? old.at("state") : empty;
                if (same_game && state.is_object() && old_state.is_object() && state.contains("revision") &&
                        old_state.contains("revision") && integer(state["revision"]) < integer(old_state["revision"])) continue;
            }
            bool ended = match_completed(snapshot);
            const auto status = snapshot.value("status", std::string());
            bool completed = ended || status == "rejected" || status == "expired";
            bool open = !completed && (active(snapshot) || status == "pending");
            if (same_game && previous->completed && !ended) continue;
            auto legs = parse_match(snapshot, bot_id, server, started);
            if (same_game && active(snapshot)) {
                bool stale = false;
                for (auto& leg : legs) for (const auto& old : previous->legs) {
                    if (leg.index != old.index) continue;
                    if (leg.revision < old.revision) stale = true;
                    if (!leg.opening) leg.opening = old.opening;
                    if (leg.initial_board.empty()) leg.initial_board = old.initial_board;
                }
                if (stale) continue;
            }
            if (move_events && same_game) confirm_stream_moves(match_id, state);
            bool divided = same_game && previous->divided;
            divided = divided || !same_line(legs);
            int board_count = static_cast<int>(legs.size());
            if (snapshot.contains("state") && snapshot["state"].is_object() && snapshot["state"].contains("legs"))
                board_count = static_cast<int>(snapshot["state"]["legs"].size());
            if (same_game) board_count = std::max(board_count, previous->board_count);
            bool previous_running = previous && previous->seen_running;
            bool age_previous = previous_running && !previous->completed && (!same_game || completed);
            bool seen_running = (same_game && previous_running) || (!ended && active(snapshot) && !legs.empty());
            for (const auto& leg : legs) {
                bool changed = true;
                if (same_game) for (const auto& old : previous->legs)
                    if (old.index == leg.index && old.same_turn(leg) && old.published == leg.published) changed = false;
                if (changed) {
                    Json fields = {{"match_id", match_id}, {"leg", leg.index}, {"revision", leg.revision},
                        {"turn", leg.turn}, {"color", leg.color}, {"published", leg.published},
                        {"remaining_ms", std::max<Millis>(0, leg.deadline - received)}, {"black", leg.black},
                        {"white", leg.white}, {"legal", leg.legal}};
                    if (from_move) fields["source"] = "move";
                    log("leg_state", std::move(fields));
                }
            }
            if (seen_running && (!same_game || !previous_running)) {
                Json started_fields = {{"match_id", match_id}, {"boards", board_count}, {"round_no", snapshot.value("round_no", Json())}};
                add_opponent_fields(started_fields, snapshot, state);
                log("match_started", std::move(started_fields));
            }
            if (seen_running && state.is_object() && state.contains("legs") && state["legs"].is_array()) {
                const auto& sources = state["legs"];
                for (size_t i = 0; i < sources.size(); ++i) {
                    const auto& source = sources[i];
                    if (!source.is_object()) continue;
                    auto scores = source.value("result_discs", source.value("discs", Json()));
                    if (active(source) || !scores.is_array() || scores.size() != 2 ||
                            !scores[0].is_number_integer() || !scores[1].is_number_integer()) continue;
                    const auto& old_state = same_game && previous->snapshot.contains("state") ? previous->snapshot.at("state") : empty;
                    if (old_state.is_object() && old_state.contains("legs") && old_state["legs"].is_array() &&
                            i < old_state["legs"].size() && !active(old_state["legs"][i]) &&
                            old_state["legs"][i].value("result_discs", old_state["legs"][i].value("discs", Json())) == scores) continue;
                    int participant = same_id(snapshot.value("bot_a", Json()), bot_id) ? 0 : 1;
                    int own = participant == black_participant(source, static_cast<int>(i)) ? 0 : 1;
                    log("leg_finished", {{"match_id", match_id}, {"leg", i}, {"revision", source.value("revision", Json(0))},
                        {"value", integer(scores[own]) - integer(scores[1 - own])}, {"result_discs", scores}});
                }
            }
            if (age_previous) {
                Json fields = {{"match_id", match_id}, {"status", snapshot.value("status", std::string())},
                    {"finish_reason", state.is_object() ? state.value("finish_reason", Json()) : Json()}};
                auto totals = state.is_object() ? state.value("totals", Json()) : Json();
                if (ended && totals.is_array() && totals.size() == 2 && totals[0].is_number_integer() && totals[1].is_number_integer()) {
                    int own = same_id(snapshot.value("bot_a", Json()), bot_id) ? 0 : 1;
                    fields["final_value"] = integer(totals[own]) - integer(totals[1 - own]);
                }
                add_opponent_fields(fields, snapshot, state);
                log("match_finished", fields);
            }
            bool result_reported = same_game && previous->result_reported;
            if (finish && ended && !result_reported && snapshot.value("status", std::string()) != "aborted" && supported(snapshot)) {
                int participant = same_id(snapshot.value("bot_a", Json()), bot_id) ? 0 :
                    same_id(snapshot.value("bot_b", Json()), bot_id) ? 1 : -1;
                const auto result = record.is_object() ? record.value("result", Json()) : Json();
                bool result_known = result.is_null() ? snapshot.value("status", std::string()) == "finished" ||
                    (state.is_object() && state.value("status", std::string()) == "finished") :
                    result == "win" || result == "draw" || result == "loss";
                if (participant >= 0 && result_known) {
                    FinishedMatch completed{snapshot, record, participant, {}, {}, match_lost(snapshot, state, record, participant)};
                    if (same_game) for (const auto& leg : previous->legs) {
                        if (!leg.initial_board.empty()) completed.initial_board = leg.initial_board;
                        if (leg.opening) completed.opening = leg.opening;
                    }
                    // A final match event can supply a record after a finished snapshot.
                    result_reported = record.is_object() || completed.lost;
                    finish(std::move(completed));
                }
            }
            Match next{snapshot, server, divided, legs, board_count, seen_running, false, result_reported};
            if (open) {
                if (previous && !matches.contains(match_id)) closed_matches.erase(match_id);
                matches.insert_or_assign(match_id, std::move(next));
            } else close_match(match_id, next, completed, same_game ? previous : nullptr);
            if (age_previous) age_fn();
            for (const auto& leg : legs) {
                if (!leg.published) log("leg_unpublished", {{"match_id", match_id}, {"leg", leg.index}, {"revision", leg.revision}});
                auto existing = jobs.find({match_id, leg.index});
                if (existing == jobs.end() || !existing->second->leg.same_turn(leg)) continue;
                auto& job = *existing->second;
                job.leg.deadline = leg.deadline;
                job.leg.clock_deadline = leg.clock_deadline;
            }
            auto conflict = conflicts.find(match_id);
            if (conflict != conflicts.end() && received > conflict->second) conflicts.erase(conflict);
        }
        if (full) std::erase_if(conflicts, [&](const auto& entry) { return received > entry.second; });
    }
    void disconnected() { synchronized = false; }
    void drain() { draining = true; }
    bool pending(Millis match_id) const {
        auto found = matches.find(match_id);
        return found != matches.end() && found->second.snapshot.value("status", std::string()) == "pending";
    }
    std::optional<Json> pending_challenge(const std::set<Millis>& accepted = {}) const {
        if (!synchronized || draining) return {};
        // Pending accepts reserve capacity until the stream acknowledges or removes the challenge.
        int capacity = std::clamp(bot_info.value("max_games", 2), 1, 8);
        const Json* candidate = nullptr;
        for (const auto& item : matches) {
            const auto& match = item.second.snapshot;
            if (active(match) && (same_id(match.value("bot_a", Json()), bot_id) || same_id(match.value("bot_b", Json()), bot_id))) {
                --capacity;
            } else if (match.value("status", std::string()) == "pending") {
                if (accepted.count(item.first)) --capacity;
                else if (!candidate && supported(match) && same_id(match.value("bot_b", Json()), bot_id)) candidate = &match;
            }
        }
        if (capacity <= 0 || !candidate) return {};
        return Json{{"action", "agent_accept"}, {"match_id", candidate->at("id")}};
    }
    void event(const Json& event, Millis received, Millis started = 0, const FinishMatch& finish = {}) {
        auto type = event.value("type", std::string());
        if (type == "hello") {
            if (event.value("api", 0) != 2) throw std::runtime_error("FlipSight API v2 is required");
            if (bot_id != event.at("bot_id")) log("connected", {{"bot_id", event.at("bot_id")}});
            bot_id = event.at("bot_id");
            clock.observe(integer(event.at("server_now_ms")), started ? started : received, received);
            move_events = event.value("moves", Json()) == true;
            synchronized = false;
            return;
        }
        if (type == "move" && move_events) {
            if (!move_resync) move_event(event, received, finish);
            return;
        }
        if (type != "match" && type != "state") return;
        if (event.value("view", std::string()) != "agent") return;
        if (bot_id.is_null()) { need_resync = true; return; }
        auto projected = clock.project(integer(event.at("server_now_ms")), received);
        if (!projected) { log("stream_clock_refresh"); need_resync = true; return; }
        if (type == "state") {
            update(event, *projected, received, true, finish);
            std::set<Millis> present;
            for (const auto& match : event.at("matches")) {
                auto id = integer(match.at("id"));
                auto live = matches.find(id);
                if (!draining || active(match) || (live != matches.end() && same_round(match, live->second.snapshot))) present.insert(id);
            }
            for (auto it = matches.begin(); it != matches.end();) {
                const auto& [id, match] = *it++;
                if (present.count(id)) continue;
                if (match.seen_running) age_fn();
                log("match_removed", {{"match_id", id}});
                close_match(id, match, true);
            }
            synchronized = true;
            return;
        }
        if (!synchronized) return;
        log("stream_match", {{"match_id", event.at("match").value("id", Json())}, {"server_now_ms", event.at("server_now_ms")},
            {"lag_ms", received - *projected}});
        update({{"matches", Json::array({event.at("match")})}, {"server_now_ms", event.at("server_now_ms")}},
            *projected, received, false, finish, event.value("record", Json()));
    }
    void tick(Millis now = now_ms()) {
        // A 409 discards only that move. Fresh news of the same match cancels this recovery request.
        for (auto i = conflicts.begin(); i != conflicts.end();) {
            if (now - i->second >= 1000) { need_resync = true; i = conflicts.erase(i); }
            else ++i;
        }
        for (auto i = retired.begin(); i != retired.end();) {
            auto& job = **i;
            bool search_done = !job.search.valid() || ready(job.search);
            bool send_done = !job.send.valid() || job.send.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
            if (search_done && send_done) {
                log("job_stopped", job_fields(job));
                if (job.search.valid()) try { job.search.get(); } catch (...) {}
                if (job.send.valid()) try {
                    auto reply = job.send.get();
                    if (job.move_stream_request && reply.ok()) acknowledge(job, reply);
                } catch (...) {}
                i = retired.erase(i);
            } else ++i;
        }
        // Keep computed moves across reconnects; fresh state decides whether they can be reused.
        if (!synchronized) return;
        std::map<std::pair<Millis, int>, std::pair<Leg, bool>> desired;
        int active_boards = 0;
        for (const auto& item : matches) {
            const auto& match = item.second;
            if (!active(match.snapshot)) continue;
            // Keep the pair's allocation until the entire match finishes, including hidden legs.
            active_boards += match.board_count;
            std::vector<Leg> live;
            for (const auto& leg : match.legs) if (leg.running && leg.published && now < leg.deadline) live.push_back(leg);
            if (live.empty()) continue;
            bool ours = std::any_of(live.begin(), live.end(), [](const Leg& leg) { return leg.ours(); });
            bool selected_ponder = false;
            // When the line is shared, pondering the most advanced position is sufficient.
            std::stable_sort(live.begin(), live.end(), [](const Leg& a, const Leg& b) { return a.history.size() > b.history.size(); });
            for (const auto& leg : live) {
                bool pondering = !leg.ours();
                if (pondering && (!ponder || (!match.divided && (ours || selected_ponder)))) continue;
                desired[{item.first, leg.index}] = {leg, pondering};
                if (pondering) selected_ponder = true;
            }
        }
        int required_threads = std::max(2 * threads_per_board, active_boards * threads_per_board);
        if (required_threads > allocated_threads) {
            grow_fn(required_threads);
            allocated_threads = required_threads;
            log("threads_grown", {{"threads", allocated_threads}, {"active_boards", active_boards}});
        }
        for (auto i = jobs.begin(); i != jobs.end();) {
            auto found = desired.find(i->first);
            if (found == desired.end() || !i->second->leg.same_turn(found->second.first) ||
                    i->second->pondering != found->second.second) {
                retire(std::move(i->second));
                i = jobs.erase(i);
            } else ++i;
        }
        // Release IDs only after every old search and HTTP request has finished.
        for (auto i = ids.begin(); i != ids.end();) {
            bool used = false;
            for (const auto& entry : desired) if (entry.first.first == i->first) used = true;
            for (const auto& old : retired) if (old->leg.match_id == i->first) used = true;
            if (!used) i = ids.erase(i); else ++i;
        }
        for (const auto& entry : desired) {
            if (jobs.count(entry.first)) continue;
            auto allocated = allocate_ids(entry.first.first);
            int id = allocated[entry.first.second];
            if (!id_available(id)) continue;
            auto job = std::make_unique<Job>();
            job->leg = entry.second.first;
            job->pondering = entry.second.second;
            job->id = id;
            job->started = now;
            jobs.emplace(entry.first, std::move(job));
        }
        for (const auto& allocation : ids) {
            auto match = matches.find(allocation.first);
            if (match == matches.end()) {
                // A finished match can still own thread IDs while its cancelled workers exit.
                for (int id : allocation.second) quota_fn(id, 0);
                continue;
            }
            std::array<bool, 2> thinking{}, pondering{};
            for (int i = 0; i < 2; ++i) {
                auto entry = jobs.find({allocation.first, i});
                if (entry != jobs.end() && !entry->second->sent && !entry->second->result) {
                    (entry->second->pondering ? pondering : thinking)[i] = true;
                }
            }
            bool shared = !match->second.divided && !(thinking[0] && thinking[1]);
            int boards = match->second.board_count;
            auto plan = thread_plan(threads_per_board * std::max(1, boards), shared, thinking, pondering);
            if (!shared && boards == 2) {
                for (auto& count : plan) if (count) count = threads_per_board;
            }
            for (int i = 0; i < 2; ++i) quota_fn(allocation.second[i], std::max(0, plan[i] - 1));
        }
        for (auto& entry : jobs) {
            auto& job = *entry.second;
            if (!job.search.valid() && !job.result && !job.sent) {
                // The time allocation sees the game clock; the first-move limit only stops the search.
                auto budget = search_budget(job.leg.clock_deadline - now);
                auto stop = std::min(budget, search_budget(job.leg.deadline - now));
                auto fields = job_fields(job); fields["budget_ms"] = budget; fields["level"] = level;
                if (stop < budget) fields["stop_ms"] = stop;
                log(job.pondering ? "ponder_started" : "search_started", fields);
                job.search = std::async(std::launch::async, [this, &job, budget, stop, leg = job.leg] {
                    return search_fn(leg, job.pondering, job.id, &job.searching, budget, stop);
                });
            }
            if (ready(job.search)) {
                try {
                    auto result = job.search.get();
                    if (!job.pondering) {
                        if (result.policy != 64 && (result.policy < 0 || result.policy >= 64 ||
                                !(job.leg.legal & (1ULL << result.policy))))
                            throw std::runtime_error("Illegal FlipSight search result");
                        if (result.policy == 64 && job.leg.legal != 0)
                            throw std::runtime_error("Illegal FlipSight pass");
                        job.result = result;
                        auto fields = job_fields(job);
                        fields["move"] = result.policy == 64 ? -1 : 63 - result.policy;
                        fields["value"] = result.value; fields["depth"] = result.depth;
                        fields["nodes"] = result.nodes; fields["probability"] = result.probability;
                        fields["elapsed_ms"] = now_ms() - job.started;
                        fields["engine_elapsed_ms"] = result.elapsed;
                        log("search_finished", fields);
                        job.ready_at = send_at(level, job.started, job.leg.deadline,
                            64 - std::popcount(job.leg.black | job.leg.white), transport_ms);
                        if (job.ready_at > now) {
                            auto waiting = job_fields(job); waiting["wait_ms"] = job.ready_at - now;
                            log("move_pacing", waiting);
                        }
                    } else job.sent = true;
                } catch (...) { log("search_failed", job_fields(job), true); job.sent = true; need_resync = true; }
            }
            if (job.send.valid() && job.send.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                Reply reply;
                try { reply = job.send.get(); } catch (...) {}
                if (reply.status == 401 || reply.status == 403) denied = true;
                if (reply.ok()) {
                    acknowledge(job, reply);
                } else {
                    auto fields = job_fields(job); fields["http_status"] = reply.status;
                    fields["code"] = reply.error; fields["attempt"] = job.attempts;
                    log("move_failed", fields, true);
                    job.failed_at = now_ms();
                    job.rejected = reply.error == "illegal_move" || (reply.status >= 400 && reply.status < 500 &&
                        reply.status != 408 && reply.status != 409 && reply.status != 429);
                    if (reply.status == 409) {
                        job.sent = true;
                        conflicts[job.leg.match_id] = job.failed_at;
                    } else if (job.rejected || denied) {
                        job.sent = true;
                    } else {
                        // Retry this board on its own; other boards retain their valid state and keep moving.
                        double unit = std::generate_canonical<double, 32>(retry_random);
                        Millis base = job.attempts <= 4 ? 200 + static_cast<Millis>(unit * 300) :
                            std::min<Millis>(30000, 1000LL << std::min(job.attempts - 4, 5)) + static_cast<Millis>(unit * 1000);
                        Millis delay = std::max(base, reply.retry_after);
                        Millis left = job.leg.deadline - now;
                        if (left < 100) job.sent = true;
                        else {
                            if (delay >= left) delay = std::min(base, left / 2);
                            job.ready_at = now + delay;
                        }
                    }
                }
            }
            // Pacing delays only this move. Other searches, moves, and polls keep running.
            Millis emergency = std::max<Millis>(100, transport_ms * 2);
            bool can_send = now >= job.ready_at || (job.attempts == 0 && job.leg.deadline - now < emergency + 1000);
            if (job.result && !job.sent && !job.send.valid() && can_send && !job.cancel &&
                    now < job.leg.deadline && !(job.leg.match_id < 0 && job.result->policy == 64)) {
                ++job.attempts;
                auto body = job.leg.move_request(job.result->policy,
                    job.result->has_value ? std::optional<int>(job.result->value) : std::nullopt);
                auto fields = job_fields(job); fields["move"] = body["move"]; fields["attempt"] = job.attempts;
                if (body.contains("eval")) fields["eval"] = body["eval"];
                log("move_sending", fields);
                job.move_stream_request = move_events && job.leg.match_id > 0;
                job.send = std::async(std::launch::async, [this, &job, body] { return call_fn(body, job.cancel); });
            }
        }
    }
    void stop() {
        for (auto& item : jobs) retire(std::move(item.second));
        jobs.clear();
        for (auto& job : retired) {
            job->cancel = true;
            if (job->search.valid()) try { job->search.get(); } catch (...) {}
            if (job->send.valid()) try { job->send.get(); } catch (...) {}
        }
        retired.clear();
    }
};
} // namespace flipsight
