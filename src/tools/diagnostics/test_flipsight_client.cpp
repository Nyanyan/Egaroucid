// Issue #667: exercise the native lifecycle with deterministic offline engines/APIs.
#include <iostream>
#include "../../console/flipsight_client.hpp"
using namespace flipsight;

void require(bool condition, const char* text) { if (!condition) throw std::runtime_error(text); }
Json fixture() {
    std::vector<int> cells(64, 0);
    cells[27] = cells[36] = 2; cells[28] = cells[35] = 1;
    Json leg = {{"board", cells}, {"turn", 1}, {"revision", 0}, {"status", "active"},
        {"clocks_ms", {60000, 60000}}, {"turn_started_ms", 100000}, {"history", Json::array()},
        {"legal_moves", {19, 26, 37, 44}}};
    Json match = {{"id", 123}, {"bot_a", 1}, {"bot_b", 2}, {"status", "running"},
        {"state", {{"version", 1}, {"status", "active"}, {"started_ms", 100000}, {"legs", {leg, leg}}}}};
    return {{"ok", true}, {"bot", {{"id", 1}, {"max_games", 2}}}, {"matches", {match}}, {"server_now_ms", 100000}};
}
void play(Json& leg, int square, int participant) {
    int color = leg.at("turn").get<int>();
    auto cells = leg.at("board").get<std::vector<int>>();
    for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
        if (!dr && !dc) continue;
        int row = square / 8 + dr, col = square % 8 + dc;
        std::vector<int> captured;
        while (row >= 0 && row < 8 && col >= 0 && col < 8 && cells[row * 8 + col] == 3 - color) {
            captured.push_back(row * 8 + col); row += dr; col += dc;
        }
        if (row >= 0 && row < 8 && col >= 0 && col < 8 && cells[row * 8 + col] == color)
            for (int flip : captured) cells[flip] = color;
    }
    cells[square] = color;
    leg["board"] = cells;
    leg["turn"] = 3 - color;
    leg["revision"] = leg["revision"].get<int>() + 1;
    leg["history"].push_back({{"color", color}, {"move", square}, {"participant", participant}});
    uint64_t black = 0, white = 0;
    for (int i = 0; i < 64; ++i) {
        if (cells[i] == 1) black |= 1ULL << (63 - i);
        if (cells[i] == 2) white |= 1ULL << (63 - i);
    }
    auto legal = legal_moves(black, white, 3 - color);
    leg["legal_moves"] = Json::array();
    for (int i = 0; i < 64; ++i) if (legal & (1ULL << (63 - i))) leg["legal_moves"].push_back(i);
}
void settle(Controller& controller, const std::function<bool()>& done, Millis advance = 0) {
    auto end = now_ms() + 3000;
    while (!done() && now_ms() < end) {
        controller.tick(now_ms() + advance);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    require(done(), "asynchronous operation did not complete");
}
MoveResult first_move(const Leg& leg) {
    for (int i = 0; i < 64; ++i) if (leg.legal & (1ULL << i)) return {i, 2, 3};
    return {};
}
Json move_event_fixture() {
    return {{"type", "move"}, {"view", "agent"}, {"match_id", 123}, {"leg", 0}, {"index", 0},
        {"moves", {"d3"}}, {"turn", 2}, {"revision", 18}, {"clocks_ms", {54000, 48000}},
        {"turn_started_ms", 100350}, {"server_now_ms", 100400}};
}

Json move_stream_state() {
    auto data = fixture();
    data["type"] = "state"; data["view"] = "agent";
    auto& legs = data["matches"][0]["state"]["legs"];
    legs.erase(1); legs[0].erase("legal_moves");
    legs[0]["revision"] = 17;
    return data;
}

void check_move_stream() {
    auto began = now_ms();
    const Json hello = {{"type", "hello"}, {"api", 2}, {"bot_id", 2}, {"moves", true}, {"server_now_ms", 100000}};
    auto state = move_stream_state();
    state["bot"]["id"] = 2;
    auto delta = move_event_fixture();
    Json acknowledged, sent, leg_state;
    std::atomic_bool post_entered{false}, release_post{false};
    int delta_logs = 0, leg_results = 0, final_score = 0;
    auto api = [&](const Json& body, std::atomic_bool& cancel) {
        sent = body;
        post_entered = true;
        while (!release_post && !cancel) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (cancel) return Reply{};
        return Reply{200, {{"ok", true}, {"match_id", 123}, {"status", "running"}, {"leg", 0},
            {"revision", 19}, {"turn", 1}}, began + 451, began + 452, {}};
    };
    Controller controller(1, -1, false,
        [](const Leg&, bool, int, bool*, Millis, Millis) { return MoveResult{45, 2, 3}; },
        api, [](int, int) {}, [](int) {}, [] {},
        [&](const std::string& event, Json fields, bool) {
            if (event == "leg_state" && fields.value("source", std::string()) == "move") {
                ++delta_logs;
                leg_state = fields;
            }
            if (event == "move_acknowledged") acknowledged = fields;
            if (event == "leg_finished") ++leg_results;
            if (event == "match_finished") final_score = fields.at("final_value").get<int>();
        });
    controller.event(hello, began + 5, began);
    controller.event(state, began + 7);
    controller.tick(began + 7);
    require(controller.job_count() == 0, "new format began searching on the opponent's turn");
    controller.event(delta, began + 450);
    settle(controller, [&] { return post_entered.load(); }, 450);
    auto bit = [](int square) { return 1ULL << (63 - square); };
    const auto* job = controller.job(123, 0);
    require(job && !job->pondering && job->leg.revision == 18 && job->leg.turn == 2 &&
        job->leg.black == (bit(19) | bit(27) | bit(28) | bit(35)) && job->leg.white == bit(36) &&
        job->leg.legal == (bit(18) | bit(20) | bit(34)), "move delta gave the engine the wrong position or revision");
    require(job->leg.deadline == began + 30000 && job->leg.clock_deadline == began + 48350 &&
        leg_state.at("remaining_ms") == 29550, "move delta lost clock projection or the first-move deadline");
    require(sent.at("revision") == 18 && sent.at("move") == 18, "agent_move used the wrong revision or square");
    controller.event(delta, began + 455);
    require(delta_logs == 1 && !controller.need_resync, "a duplicate delta was applied or caused a resync");

    // Our move overlaps the previous event. Let the stream supersede the job before the short POST reply arrives.
    delta["moves"] = {"d3", "c3"}; delta["turn"] = 1; delta["revision"] = 19;
    delta["server_now_ms"] = 100460;
    controller.event(delta, began + 465);
    controller.tick(began + 465);
    require(!controller.job(123, 0), "our move delta left the previous search active");
    release_post = true;
    settle(controller, [&] { return !acknowledged.is_null(); });
    require(acknowledged.at("remaining_source") == "deadline" && acknowledged.at("revision") == 18 &&
        delta_logs == 2 && !controller.need_resync, "short agent_move success was not acknowledged after the stream advanced");

    auto finished = state["matches"][0];
    auto& end_state = finished["state"];
    auto& end_leg = end_state["legs"][0];
    end_leg["status"] = "finished"; end_leg["result_discs"] = {40, 24}; end_leg["turn"] = nullptr;
    end_state["totals"] = {40, 24};
    finished["status"] = "finished";
    const Json record = {{"result", "loss"}, {"kifu", "d3c3"}};
    const Json last = {{"type", "match"}, {"view", "agent"}, {"match", finished}, {"record", record}, {"server_now_ms", 100470}};
    int lessons = 0;
    auto finish = [&](FinishedMatch input) {
        ++lessons;
        require(input.lost && input.record == record && input.snapshot == finished && input.participant == 1 &&
            input.initial_board == std::string(27, '-') + "OX------XO" + std::string(27, '-') + " X",
            "final full match lost the record, result or book-learning start board");
    };
    controller.event(last, began + 470, 0, finish);
    controller.event(last, began + 470, 0, finish);
    require(lessons == 1 && leg_results == 1 && final_score == -16 && !controller.running(),
        "full finish after deltas did not report the leg and match exactly once");
}

void check_move_stream_rejections() {
    auto begin = now_ms();
    Json hello = {{"type", "hello"}, {"api", 2}, {"bot_id", 1}, {"moves", true}, {"server_now_ms", 100000}};
    auto state = move_stream_state();
    auto delta = move_event_fixture();
    auto rejects = [&](const Json& patch, const char* reason, Json snapshot, bool send_state = true) {
        int resyncs = 0;
        std::string logged_reason;
        Controller controller(1, -1, false, {}, {}, [](int, int) {}, [](int) {}, [] {},
            [&](const std::string& event, Json fields, bool error) {
                if (event == "move_stream_resync" && error) {
                    ++resyncs; logged_reason = fields.at("reason").get<std::string>();
                }
            });
        controller.event(hello, begin, begin);
        if (send_state) controller.event(snapshot, begin);
        auto bad = delta;
        bad.update(patch);
        controller.event(bad, begin + 400);
        controller.event(bad, begin + 400);
        require(controller.need_resync && controller.move_resync && resyncs == 1 && logged_reason == reason, reason);
    };
    rejects(Json::object(), "Move event before stream state", state, false);
    rejects({{"match_id", 456}}, "Unknown move event match", state);
    rejects({{"leg", 1}}, "Unknown move event leg", state);
    rejects({{"index", 1}}, "Gap in move history", state);
    rejects({{"moves", {"d3", "a1"}}}, "Illegal move on the known board", state);
    rejects({{"moves", {"pass"}}}, "Pass with legal moves available", state);
    rejects({{"turn", 1}}, "Move event turn disagrees with replay", state);
    rejects({{"revision", 16}}, "Move event revision went backwards", state);
    rejects({{"moves", {"D3"}}}, "Invalid move coordinate", state);
    rejects({{"index", "0"}}, "Invalid FlipSight integer", state);
    rejects({{"view", nullptr}}, "Invalid move event view", state);
    rejects({{"clocks_ms", {54000}}}, "Invalid move event clocks", state);
    auto played = state;
    play(played["matches"][0]["state"]["legs"][0], 19, 0);
    rejects({{"moves", {"c4"}}}, "Move event disagrees with known history", played);
    auto variant = state;
    variant["matches"][0]["state"]["blocked_squares"] = {0};
    rejects(Json::object(), "Move event for an unsupported or inactive match", variant);

    Controller legacy(1, -1, false, {}, {}, [](int, int) {});
    hello["moves"] = false;
    legacy.event(hello, begin, begin);
    legacy.event(state, begin);
    legacy.event(delta, begin + 400);
    require(legacy.running() && !legacy.need_resync, "old-format hello changed handling of the stream");
    Controller mixed(1, -1, false, {}, {}, [](int, int) {});
    hello["moves"] = true;
    mixed.event(hello, begin, begin);
    mixed.event({{"type", "state"}, {"view", "agent"}, {"bot", {{"id", 1}}}, {"matches", Json::array()},
        {"server_now_ms", 100000}}, begin);
    mixed.event({{"type", "match"}, {"view", "agent"}, {"match", variant["matches"][0]}, {"server_now_ms", 100001}}, begin + 1);
    require(!mixed.running() && !mixed.need_resync, "variant full-match events must be skipped as before");
    auto human = state["matches"][0];
    human["id"] = -4; human["room_created_at"] = "2026-11-30 12:00:00"; human["round_no"] = 3;
    mixed.event({{"type", "match"}, {"view", "agent"}, {"match", human}, {"server_now_ms", 100002}}, begin + 2);
    require(mixed.running() && !mixed.need_resync, "human full-match events must still be playable with moves enabled");
}

int main() {
    check_move_stream();
    check_move_stream_rejections();
    std::map<int, int> quotas;
    auto quota = [&](int id, int count) { quotas[id] = count; };
    auto instant = [](const Leg& leg, bool, int, bool*, Millis, Millis) { return first_move(leg); };
    auto success = [](const Json&, std::atomic_bool&) { return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}}; };
    {
        auto data = fixture();
        Controller controller(4, -1, true, instant, success, quota);
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(controller.job_count() == 1 && quotas[0] == 7 && quotas[1] == 0, "shared game must use all threads without duplicate ponder");
        controller.stop();
    }
    {
        auto data = fixture();
        play(data["matches"][0]["state"]["legs"][1], 19, 1);
        std::atomic<int> entered{0};
        std::atomic_bool release{false};
        auto blocking = [&](const Leg& leg, bool, int, bool*, Millis, Millis) {
            entered.fetch_add(1);
            while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return first_move(leg);
        };
        Controller controller(4, -1, false, blocking, success, quota);
        controller.update(data, now_ms(), now_ms()); controller.tick();
        auto end = now_ms() + 1000;
        while (entered < 2 && now_ms() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        bool both_started = entered == 2;
        release = true;
        require(both_started && quotas[0] == 3 && quotas[1] == 3, "both own turns must start concurrently with half the threads");
        controller.stop();
    }
    {
        auto data = fixture();
        play(data["matches"][0]["state"]["legs"][0], 19, 0);
        play(data["matches"][0]["state"]["legs"][1], 26, 1);
        Controller controller(4, -1, true, instant, success, quota);
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(controller.job_count() == 2 && controller.job(123, 0)->pondering && !controller.job(123, 1)->pondering,
            "divergence must run search and ponder together");
        require(quotas[0] == 3 && quotas[1] == 3, "divergence quota");
        controller.stop();
    }
    {
        auto data = fixture();
        std::atomic<int> calls{0};
        Json original;
        // Keep the response helper independent of cancellation for this fake API.
        auto api = [&](const Json& body, std::atomic_bool&) {
            if (calls++ == 0) { original = body; return Reply{}; }
            require(original == body, "retry changed the computed move/revision");
            return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}};
        };
        Controller controller(4, -1, false, instant, api, quota);
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(123, 0); return j && j->attempts == 1 && j->ready_at > now_ms(); });
        for (int i = 0; i < 5; ++i) controller.tick();
        require(calls == 1 && !controller.need_resync, "a transient move must wait locally without resyncing all boards");
        data["server_now_ms"] = 100001;
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(123, 0); return j && j->sent; }, 1000);
        require(calls == 2, "an unchanged revision should retry exactly once");
        controller.stop();
    }
    {
        auto data = fixture();
        play(data["matches"][0]["state"]["legs"][0], 19, 0);
        play(data["matches"][0]["state"]["legs"][1], 26, 1);
        Controller controller(2, -1, false, instant, success, quota);
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(controller.job_count() == 1 && quotas[0] == 0 && quotas[1] == 1,
            "a diverged board must keep M threads even when the other board is not pondering");
        controller.stop();
    }
    {
        auto data = fixture();
        std::atomic<int> calls{0};
        auto illegal = [&](const Json&, std::atomic_bool&) {
            ++calls; return Reply{409, {}, now_ms(), now_ms(), "illegal_move"};
        };
        Controller controller(1, -1, false, instant, illegal, quota);
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(123, 0); return j && j->rejected; });
        data["server_now_ms"] = 100001;
        controller.update(data, now_ms(), now_ms());
        for (int i = 0; i < 5; ++i) controller.tick(now_ms() + 2000);
        require(calls == 1, "illegal move was replayed");
        controller.stop();
    }
    {
        auto data = fixture();
        play(data["matches"][0]["state"]["legs"][0], 19, 0);
        play(data["matches"][0]["state"]["legs"][0], 18, 1);
        std::atomic<int> calls{0};
        Controller controller(2, 3, false, instant, [&](const Json&, std::atomic_bool&) {
            ++calls; return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}};
        }, quota);
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(123, 0); return j && j->result.has_value(); });
        auto job = controller.job(123, 0);
        require(job && calls == 0, "low level sent before pacing delay");
        settle(controller, [&] { auto j = controller.job(123, 0); return j && j->sent; }, 1100);
        require(calls == 1, "paced move not sent");
        auto older = fixture(); older["server_now_ms"] = 99999;
        controller.update(older, now_ms(), now_ms());
        controller.tick();
        require(controller.job(123, 0)->sent, "stale state restarted a sent search");
        auto missing = data; missing["matches"] = Json::array(); missing["server_now_ms"] = 100002;
        controller.update(missing, now_ms(), now_ms()); controller.tick();
        require(controller.job_count() == 1, "temporary omission discarded an active game");
        data["matches"][0]["status"] = "finished"; data["server_now_ms"] = 100003;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(controller.job_count() == 0, "finished game left a search alive");
    }
    {
        auto data = fixture();
        Controller controller(1, -1, false, instant, success, quota);
        controller.update(data, now_ms(), now_ms());
        data["matches"] = Json::array({{{"id", 124}, {"bot_a", 2}, {"bot_b", 1}, {"status", "pending"}, {"state", nullptr}}});
        controller.update(data, now_ms(), now_ms());
        require(controller.pending_challenge().has_value(), "standard pending challenge rejected");
        data["matches"][0]["game_mode"] = "anti";
        controller.update(data, now_ms(), now_ms());
        require(!controller.pending_challenge(), "unsupported challenge accepted");
        ClockSync clock; clock.observe(10000, 100, 300);
        require(clock.project(10500, 800) == 600, "stream clock did not retain network delay");
        require(!clock.project(200000, 1000), "future stream clock accepted");
    }
    {
        auto data = fixture();
        Controller controller(2, 10, false, instant, success, quota);
        controller.update(data, 100, 100);
        Json event = {{"type", "match"}, {"view", "agent"}, {"match", data["matches"][0]}, {"server_now_ms", 100100}};
        controller.event(event, 3000);
        require(!controller.need_resync, "stream events must not cause periodic polling or reconnects");
        event["server_now_ms"] = 300000;
        controller.event(event, 200100);
        require(!controller.need_resync, "a healthy stream must not require HTTP clock samples every two minutes");
    }
    {
        // A searched move carries its evaluation (discs, the bot's side) in agent_move.
        auto data = fixture();
        std::mutex sent_mutex;
        Json sent;
        auto capture = [&](const Json& body, std::atomic_bool&) {
            std::lock_guard<std::mutex> lock(sent_mutex);
            if (sent.is_null()) sent = body;
            return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}};
        };
        auto valued = [](const Leg& leg, bool, int, bool*, Millis, Millis) {
            auto result = first_move(leg); result.value = -5; result.has_value = true; return result;
        };
        Controller controller(2, -1, false, valued, capture, quota);
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { std::lock_guard<std::mutex> lock(sent_mutex); return !sent.is_null(); });
        {
            std::lock_guard<std::mutex> lock(sent_mutex);
            require(sent.value("eval", 0) == -5, "a searched bot-match move must carry its evaluation");
        }
        controller.stop();
    }
    {
        auto data = fixture();
        Json acknowledged;
        auto reply_with_clock = [match = data["matches"][0]](const Json& body, std::atomic_bool&) mutable {
            play(match["state"]["legs"][0], body.at("move").get<int>(), 0);
            match["state"]["legs"][0]["clocks_ms"][0] = 43210;
            return Reply{200, {{"ok", true}, {"match", match}, {"server_now_ms", 100001}}, now_ms(), now_ms(), {}};
        };
        Controller controller(2, -1, false, instant, reply_with_clock, quota, [](int) {}, [] {},
            [&](const std::string& event, Json fields, bool) { if (event == "move_acknowledged") acknowledged = std::move(fields); });
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { return !acknowledged.is_null(); });
        require(acknowledged.at("remaining_ms") == 43210 && acknowledged.at("remaining_source") == "server" &&
                acknowledged.contains("move"), "played-move output must use the server's remaining clock and actual move");
        controller.stop();
    }
    {
        auto data = fixture();
        Controller controller(1, -1, false, instant, success, quota);
        controller.update(data, now_ms(), now_ms()); controller.tick();
        data["matches"][0]["state"]["legs"][0]["revision"] = 1;
        data["server_now_ms"] = 100001;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        settle(controller, [&] { auto job = controller.job(123, 0); return job && job->leg.revision == 1; });
        require(controller.job(123, 0)->leg.published, "v2 snapshot must remain playable with a short history");
        controller.stop();
    }
    {
        auto data = fixture();
        data["matches"][0]["id"] = -10;
        data["matches"][0]["round_no"] = 1;
        data["matches"][0]["room_created_at"] = "first-room";
        Controller controller(1, -1, false, instant, success, quota);
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(-10, 0); return j && j->sent; });
        data["matches"][0]["round_no"] = 2;
        data["matches"][0]["room_created_at"] = "second-room";
        data["server_now_ms"] = 100002;
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(-10, 0); return j && j->leg.round == 2 && j->sent; });
        controller.stop();
    }
    {
        auto data = fixture();
        std::vector<int> allocations;
        std::atomic_bool release{false};
        auto blocking = [&](const Leg& leg, bool, int, bool*, Millis, Millis) {
            while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return first_move(leg);
        };
        Controller controller(2, -1, false, blocking, success, quota,
            [&](int total) { allocations.push_back(total); });
        controller.update(data, now_ms(), now_ms()); controller.tick();
        auto original = controller.job(123, 0);
        Json pair = data["matches"][0]; pair["id"] = 124;
        data["matches"].push_back(pair); data["server_now_ms"] = 100001;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        bool pair_ok = allocations == std::vector<int>{4, 8} && quotas[0] == 3 && quotas[2] == 3;
        Json normal = pair; normal["id"] = -125;
        normal["state"]["legs"].erase(1);
        data["matches"].push_back(normal); data["server_now_ms"] = 100002;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        bool normal_ok = allocations == std::vector<int>{4, 8, 10} && quotas[0] == 3 && quotas[2] == 3 && quotas[4] == 1;
        bool original_kept = original == controller.job(123, 0);
        data["matches"][1]["status"] = "finished"; data["server_now_ms"] = 100003;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        bool no_shrink = allocations == std::vector<int>{4, 8, 10};
        release = true;
        controller.stop();
        require(pair_ok && normal_ok && original_kept && no_shrink,
            "live match admission must grow by 2M/M and retain existing searches and per-match quotas");
    }
    {
        auto data = fixture();
        int ages = 0;
        Controller controller(2, -1, false, instant, success, quota, [](int) {}, [&] { ++ages; });
        controller.update(data, now_ms(), now_ms()); controller.tick();
        data["matches"][0]["state"]["legs"][0]["status"] = "finished";
        data["server_now_ms"] = 100001;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(ages == 0 && controller.running(), "one finished leg must not age a paired match");
        data["matches"][0]["state"]["legs"][1]["status"] = "finished";
        data["server_now_ms"] = 100002;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(ages == 1 && !controller.running() && !controller.job_count(), "both finished legs must age exactly once");
        data["matches"][0]["status"] = "finished"; data["server_now_ms"] = 100003;
        controller.update(data, now_ms(), now_ms());
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(ages == 1, "duplicate finish snapshots aged the same match twice");
        auto late = fixture(); late["server_now_ms"] = 100003;
        controller.update(late, now_ms(), now_ms()); controller.tick();
        require(ages == 1 && !controller.running(), "late running snapshot resurrected a completed match");
        auto history = fixture(); history["matches"][0]["id"] = 999;
        history["matches"][0]["status"] = "finished"; history["server_now_ms"] = 100004;
        controller.update(history, now_ms(), now_ms());
        require(ages == 1, "historical finished matches must not age the table on startup");
        auto normal = fixture(); normal["matches"][0]["id"] = -10;
        normal["matches"][0]["round_no"] = 1;
        normal["matches"][0]["state"]["legs"].erase(1); normal["server_now_ms"] = 100005;
        controller.update(normal, now_ms(), now_ms()); controller.tick();
        normal["matches"][0]["status"] = "finished"; normal["server_now_ms"] = 100006;
        controller.update(normal, now_ms(), now_ms()); controller.tick();
        require(ages == 2, "a normal game must age once on completion");
        normal["matches"][0]["status"] = "running"; normal["matches"][0]["round_no"] = 2;
        normal["server_now_ms"] = 100007;
        controller.update(normal, now_ms(), now_ms()); controller.tick();
        normal["matches"][0]["round_no"] = 3; normal["server_now_ms"] = 100008;
        controller.update(normal, now_ms(), now_ms()); controller.tick();
        require(ages == 3, "room round rollover must complete the preceding round once");
        normal["matches"][0]["status"] = "aborted"; normal["server_now_ms"] = 100009;
        controller.update(normal, now_ms(), now_ms()); controller.tick();
        require(ages == 4, "aborted active game must age once");
        controller.stop();
    }
    {
        auto data = fixture();
        int ages = 0;
        Json other = data["matches"][0]; other["id"] = 124;
        data["matches"].push_back(other);
        Controller controller(2, -1, false, instant, success, quota, [](int) {}, [&] { ++ages; });
        controller.update(data, now_ms(), now_ms()); controller.tick();
        auto running_job = controller.job(124, 0);
        data["matches"][0]["status"] = "finished"; data["server_now_ms"] = 100001;
        controller.update(data, now_ms(), now_ms()); controller.tick();
        require(ages == 1 && running_job == controller.job(124, 0), "aging a completed match must preserve another active match");
        controller.stop();
    }
    {
        auto data = fixture();
        auto match = data["matches"][0];
        const History opening{{1, 19}, {2, 18}};
        match["state"]["opening_history"] = {{{"color", 1}, {"move", 19}}, {{"color", 2}, {"move", 18}}};
        int ages = 0, losses = 0;
        Controller controller(1, 1, false, instant, success, quota, [](int) {}, [&] { ++ages; });
        const auto local = now_ms();
        auto update = [&](const Json& snapshot, Millis server, const Json& record = Json()) {
            data["matches"] = Json::array({snapshot});
            data["server_now_ms"] = server;
            controller.update(data, local, local, false, [&](FinishedMatch result) {
                if (!result.lost) return;
                require(result.opening == opening, "late result lost the cached opening");
                ++losses;
            }, record);
        };
        update(match, 100000);
        auto finished = match;
        finished["status"] = "finished";
        finished["state"].erase("opening_history");
        update(finished, 100001);
        for (int id = 1000; id < 2024; ++id) {
            auto other = match; other["id"] = id;
            update(other, 100002 + id * 2);
            other["status"] = "finished";
            update(other, 100003 + id * 2);
        }
        require(controller.live_match_count() == 0 && ages == 1025, "finished games accumulated in the scheduling loop");
        update(match, 105000);
        require(!controller.running(), "old match became active again after many completions");
        update(finished, 105001, {{"result", "loss"}});
        update(finished, 105002, {{"result", "loss"}});
        require(losses == 1 && ages == 1025, "late loss must be handled once without aging again");

        auto pending = match; pending["id"] = 124; pending["bot_b"] = 1; pending["bot_a"] = 2; pending["status"] = "pending";
        update(pending, 105003);
        require(controller.pending(124) && controller.pending_challenge().has_value(), "history blocked a new challenge");
        pending["status"] = "expired";
        update(pending, 105004);
        require(!controller.pending(124) && controller.live_match_count() == 0, "expired challenge remained in the scheduling loop");

        match["id"] = 125;
        for (auto& leg : match["state"]["legs"]) {
            leg["clocks_ms"] = {310, 310};
            leg["turn_started_ms"] = 105005;
        }
        update(match, 105005);
        require(controller.live_match_count() == 1, "live game was lost after pruning history");
        auto sent = [&] { auto job = controller.job(125, 0); return job && job->sent; };
        const auto end = now_ms() + 3000;
        // Keep the game clock at 310 ms while waiting for the asynchronous workers.
        while (!sent() && now_ms() < end) {
            controller.tick(local);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(sent(), "a low-level result with 310 ms left must be sent after many completions");
    }
    {
        auto data = fixture(); data["bot"]["id"] = 2;
        std::vector<std::string> events;
        Controller controller(2, 10, false, instant, success, quota, [](int) {}, [] {},
            [&](const std::string& event, Json, bool) { events.push_back(event); });
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(123, 1); return j && j->sent; }, 1100);
        auto& finished = data["matches"][0]["state"]["legs"][0];
        finished = {{"status", "finished"}, {"turn", nullptr}, {"clocks_ms", nullptr}};
        auto& live = data["matches"][0]["state"]["legs"][1];
        play(live, 19, 1); play(live, 18, 0);
        live["history"].push_back({{"auto", true}, {"participant", nullptr}, {"color", 2}, {"move", -1}});
        data["server_now_ms"] = 100001;
        controller.update(data, now_ms(), now_ms());
        settle(controller, [&] { auto j = controller.job(123, 1); return j && j->leg.revision == 2 && j->sent; }, 1100);
        require(std::count(events.begin(), events.end(), "search_finished") == 2 &&
                std::count(events.begin(), events.end(), "move_acknowledged") == 2,
            "a finished leg or an auto-pass must not stall the next move; both moves must be logged");
        controller.stop();
    }
    {
        auto path = std::filesystem::temp_directory_path() / ("egaroucid_flipsight_log_" + std::to_string(now_ms()) + ".jsonl");
        std::ostringstream output, errors;
        {
            SessionLog log(path, "fsbm_PRIVATE_TEST_TOKEN", output, errors);
            std::thread a([&] {
                log.write("search_finished", {{"match_id", 123}, {"leg", 0}, {"revision", 2}, {"value", 2}, {"depth", 10}, {"probability", 99.9}});
                log.write("search_finished", {{"match_id", 123}, {"leg", 1}, {"revision", 3}, {"value", -1}, {"depth", 10}, {"probability", 100}});
                log.write("leg_state", {{"match_id", 123}, {"black", 1122}});
            });
            std::thread b([&] { log.write("move_failed", {{"http_status", 409}, {"detail", "fsbm_PRIVATE_TEST_TOKEN fsbm_OTHER_SECRET"}}, true); });
            a.join(); b.join();
            log.write("leg_finished", {{"match_id", 123}, {"leg", 0}, {"revision", 50}, {"value", 4}});
            log.write("match_finished", {{"match_id", 123}, {"final_value", 7}});
        }
        std::ifstream input(path);
        std::string line, saved;
        int records = 0;
        while (std::getline(input, line)) {
            auto record = Json::parse(line);
            require(record.contains("event") && record.contains("time") && record.contains("severity"), "log record missing metadata");
            saved += line; ++records;
        }
        input.close(); std::filesystem::remove(path);
        require(records == 6 && output.str().find("\n") != std::string::npos && errors.str().find("move_failed") != std::string::npos,
            "logger must flush events to the file and route normal/error events to stdout/stderr");
        require(output.str().find(" 123: leg0=+2@r2[depth=10@99.9%](search) leg1=-1@r3[depth=10@100%](search); match_eval=+1(latest).\n") !=
                std::string::npos && output.str().find("Match finished: match 123. leg0=+4@r50[depth=final](final)") != std::string::npos &&
                output.str().find("Evaluation") == std::string::npos && output.str().find("bot disc difference") == std::string::npos,
            "evaluation lines must start with the match id and carry no 'Evaluation match' or '[bot disc difference]' labels");
        require(output.str().find("match_eval=+1(latest)") != std::string::npos &&
                output.str().find("match_eval=+7(final)") != std::string::npos && output.str().find("depth=final") != std::string::npos,
            "console must show per-board evaluations and the bot's match total, including final results");
        require(output.str().find("10@99.9%") != std::string::npos && saved.find("99.9") != std::string::npos,
            "fractional search probabilities must be preserved in the console and session log");
        require(output.str().find("leg_state") == std::string::npos && output.str().find("1122") == std::string::npos &&
                saved.find("leg_state") != std::string::npos, "detailed events must be saved without flooding the console");
        require((saved + output.str() + errors.str()).find("fsbm_") == std::string::npos, "logger exposed a bot credential");
    }
    {
        RequestGate gate(true);
        std::atomic_bool stop(false);
        auto start = now_ms();
        require(gate.wait(stop) && gate.wait(stop) && gate.wait(stop), "request gate refused active requests");
        require(now_ms() - start >= 600, "low-level request spacing was not enforced");
        gate.defer(60000);
        stop = true;
        require(!gate.wait(stop), "cancellation ignored while waiting for HTTP cooldown");
    }
    std::cout << "PASS: shared/divergent games, simultaneous searches, ponder, move recovery, pacing, stale/missing states, admission, clocks\n";
}
