// API v2 lifecycle without a token, network access, or engine resources.
#include "../../console/flipsight_session.hpp"
#include <iostream>
using namespace flipsight;

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
Json match_fixture() {
    std::vector<int> board(64); board[27] = board[36] = 2; board[28] = board[35] = 1;
    Json leg = {{"board", board}, {"turn", 1}, {"revision", 1}, {"status", "active"}, {"history", Json::array()},
        {"clocks_ms", {60000, 60000}}, {"turn_started_ms", 100000}, {"legal_moves", {19, 26, 37, 44}}};
    return {{"id", 123}, {"bot_a", 2}, {"bot_b", 1}, {"status", "pending"},
        {"state", {{"version", 1}, {"revision", 1}, {"status", "active"}, {"legs", {leg, leg}}}}};
}

void check_book_pause() {
    std::atomic_int connections{0}, accepts{0}, reports{0};
    std::atomic_bool first_closed{false};
    int lessons = 0, archived = 0;
    bool aging_held = false;
    bool failed = false;
    auto call = [&](const Json& body, std::atomic_bool&) {
        if (body.at("action") == "agent_accept") ++accepts;
        return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}};
    };
    auto logger = [&](const std::string& event, Json, bool) {
        if (event == "match_finished") ++reports;
        if (event == "book_generation_failed") failed = true;
    };
    Controller controller(1, -1, false, [](const Leg&, bool, int, bool*, Millis, Millis) {
        return MoveResult{44, 0, 1};
    }, call, [](int, int) {}, [](int) {}, [] {}, logger);
    auto start = now_ms();
    auto stream = [&](std::atomic_bool& stop, const std::function<void(const Json&)>& consume, const std::atomic_bool& reconnect) {
        int connection = ++connections;
        auto server_time = [&] { return 100000 + now_ms() - start; };
        auto running = match_fixture(); running["status"] = "running";
        auto other = running; other["id"] = 124;
        auto pending = match_fixture(); pending["id"] = 125;
        auto lost = running; lost["status"] = "finished";
        consume({{"type", "hello"}, {"api", 2}, {"bot_id", 1}, {"server_now_ms", server_time()}});
        consume({{"type", "state"}, {"view", "agent"}, {"bot", {{"id", 1}, {"max_games", 3}}},
            {"matches", connection == 1 ? Json::array({running, other}) : Json::array({lost, pending})},
            {"server_now_ms", server_time()}});
        auto publish_match = [&](const Json& match, const Json& record = Json()) {
            consume({{"type", "match"}, {"view", "agent"}, {"match", match}, {"record", record}, {"server_now_ms", server_time()}});
        };
        if (connection == 1) {
            publish_match(lost, {{"result", "loss"}});
            publish_match(lost, {{"result", "loss"}});
            publish_match(pending);
            while (!stop && !reconnect && reports < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            other["status"] = "finished";
            publish_match(other, {{"result", "draw"}});
        }
        while (!stop && !reconnect) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (connection == 1) first_closed = true;
        return HttpResponse{200};
    };
    const auto learn = [&](const FinishedMatch& loss) {
        ++lessons;
        if (!first_closed || connections != 1 || accepts || reports != 2 || !aging_held || loss.participant != 1 ||
                loss.snapshot.at("id") != 123 || loss.initial_board.empty()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (connections == 1 && !accepts) throw std::runtime_error("simulated generation failure");
    };
    int result = run_session(controller, call, stream, Json::object(), logger,
        [&] { return accepts > 0 || now_ms() - start > 4000; }, {}, learn,
        [&](const FinishedMatch& match) { if (match.record == Json{{"result", "draw"}}) ++archived; },
        [&](bool held) { aging_held = held; });
    require(result == 0 && lessons == 1 && archived == 1 && !aging_held && failed && accepts == 1 && connections == 2,
        "a loss must block new admissions, drain existing matches, close the stream, learn once and reconnect after failure");
}

void check_move_resync() {
    std::atomic_int connections{0};
    int move_hellos = 0, bad_events = 0, recovered = 0;
    auto started = now_ms();
    auto call = [](const Json&, std::atomic_bool&) { return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}}; };
    auto logger = [&](const std::string& event, Json fields, bool error) {
        if (event == "stream_connected" && fields.value("moves", false)) ++move_hellos;
        if (event == "move_stream_resync" && error && fields.at("reason") == "Gap in move history") ++bad_events;
        if (event == "leg_state" && fields.value("source", std::string()) == "move") ++recovered;
    };
    Controller controller(1, -1, false, [](const Leg& leg, bool, int, bool*, Millis, Millis) {
        if (leg.legal & (1ULL << 45)) return MoveResult{45, 0, 1};
        return MoveResult{};
    }, call, [](int, int) {}, [](int) {}, [] {}, logger);
    auto policy = ClosingPolicy{};
    policy.resync_merge_ms = 120;
    Millis second_start = 0, third_start = 0;
    auto stream = [&](std::atomic_bool& stop, const std::function<void(const Json&)>& consume, const std::atomic_bool& reconnect) {
        int connection = ++connections;
        auto server = 100000 + now_ms() - started;
        if (connection == 2) second_start = server;
        if (connection == 3) third_start = server;
        consume({{"type", "hello"}, {"api", 2}, {"bot_id", 1}, {"moves", true}, {"server_now_ms", server}});
        auto match = match_fixture();
        match["status"] = "running";
        match["state"]["legs"].erase(1);
        match["state"]["legs"][0].erase("legal_moves");
        consume({{"type", "state"}, {"view", "agent"}, {"bot", {{"id", 1}}}, {"matches", {match}},
            {"server_now_ms", server}});
        Json event = {{"type", "move"}, {"view", "agent"}, {"match_id", 123}, {"leg", 0},
            {"index", connection < 3 ? 1 : 0}, {"moves", {"d3"}}, {"revision", 2}, {"turn", 2},
            {"clocks_ms", {60000, 59000}}, {"turn_started_ms", server}, {"server_now_ms", server}};
        consume(event);
        if (connection < 3) consume(event);
        while (!stop && !reconnect) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return HttpResponse{200};
    };
    int result = run_session(controller, call, stream, Json::object(), logger,
        [&] { return recovered || now_ms() - started > 7500; }, policy);
    require(result == 0 && bad_events == 2 && recovered == 1 && connections == 3 && move_hellos == 3 &&
        third_start - second_start >= policy.resync_merge_ms,
        "bad deltas must log once per stream and reconnect with backoff before taking a fresh state");
}

int main() try {
    check_book_pause();
    check_move_resync();
    std::atomic<int> environments{0}, accepts{0}, moves{0}, connections{0}, searches{0};
    int old_hellos = 0;
    std::atomic_bool finished(false);
    Json original;
    auto call = [&](const Json& body, std::atomic_bool&) {
        auto action = body.at("action").get<std::string>();
        if (action == "agent_environment") ++environments;
        else if (action == "agent_accept") ++accepts;
        else if (action == "agent_move") {
            if (++moves == 1) { original = body; return Reply{}; }
            require(body == original, "reconnected move changed revision or coordinate");
        } else throw std::runtime_error("v2 sent an obsolete or unexpected action");
        return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}};
    };
    auto stream = [&](std::atomic_bool& stop, const std::function<void(const Json&)>& consume, const std::atomic_bool& reconnect) {
        int connection = ++connections;
        Millis server = 100000 + connection * 100;
        consume({{"type", "hello"}, {"api", 2}, {"bot_id", 1}, {"moves", false}, {"server_now_ms", server}});
        auto match = match_fixture();
        if (connection > 1) match["status"] = "running";
        consume({{"type", "state"}, {"view", "agent"}, {"ok", true}, {"bot", {{"id", 1}}},
            {"matches", {match}}, {"server_now_ms", server + 1}});
        if (connection == 1) {
            while (!stop && !accepts) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            match["status"] = "running";
            consume({{"type", "match"}, {"view", "agent"}, {"match", match}, {"server_now_ms", server + 2}});
            while (!stop && moves < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            match["status"] = "finished"; match["state"]["revision"] = 2;
            consume({{"type", "match"}, {"view", "agent"}, {"match", match}, {"record", {{"result", "loss"}}}, {"server_now_ms", server + 2}});
            while (!stop) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else {
            while (!stop && moves < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            match["status"] = "finished"; match["state"]["revision"] = 2;
            consume({{"type", "match"}, {"view", "agent"}, {"match", match}, {"record", {{"result", "loss"}}}, {"server_now_ms", server + 2}});
            while (!stop) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return HttpResponse{200};
    };
    auto logger = [&](const std::string& event, Json fields, bool) {
        if (event == "match_finished") finished = true;
        if (event == "stream_connected" && fields.value("moves", true) == false) ++old_hellos;
    };
    Controller controller(2, -1, false, [&](const Leg& leg, bool, int, bool*, Millis, Millis) {
        ++searches;
        for (int i = 0; i < 64; ++i) if (leg.legal & (1ULL << i)) return MoveResult{i, 2, 10};
        return MoveResult{};
    }, call, [](int, int) {}, [](int) {}, [] {}, logger);
    auto began = now_ms();
    int result = run_session(controller, call, stream, {{"engine_threads", 2}}, logger,
        [&] { return finished || now_ms() - began > 8000; });
    require(result == 0 && finished && environments == 1 && accepts == 1 && moves == 2 && connections == 1 &&
        searches == 1 && old_hellos == 1,
        "v2 must report environment once, accept stream challenges and retry a transient move without reconnecting");
    Controller admission(2, -1, false, {}, call, [](int, int) {});
    auto pending = match_fixture(), other = pending; other["id"] = 124;
    admission.update({{"bot", {{"id", 1}, {"max_games", 1}}}, {"matches", {pending, other}},
        {"server_now_ms", 100000}}, now_ms(), now_ms());
    require(!admission.pending_challenge({123}), "in-flight admissions exceeded the website match limit");

    auto match = match_fixture(); match["status"] = "running";
    Controller ordering(2, -1, false, {}, call, [](int, int) {});
    auto update = [&](Json value, Millis server) { ordering.update({{"bot", {{"id", 1}}}, {"matches", {value}}, {"server_now_ms", server}}, now_ms(), now_ms()); };
    match["state"]["revision"] = 10; update(match, 100000);
    auto stale = match; stale["status"] = "finished"; stale["state"]["revision"] = 9; update(stale, 100001);
    require(ordering.running(), "stale match revision overwrote a live match");
    ordering.event({{"type", "state"}, {"view", "agent"}, {"bot", {{"id", 1}}}, {"matches", Json::array()},
        {"server_now_ms", 100002}}, now_ms());
    require(!ordering.running(), "reconnect state left an absent match alive");
    auto human = match_fixture(); human["id"] = -4; human["status"] = "running";
    human["room_created_at"] = "2026-11-21 12:00:00"; human["round_no"] = 4;
    human["state"]["legs"].erase(1);
    update(human, 100003);
    auto old_room = human; old_room["room_created_at"] = "2026-11-20 12:00:00";
    old_room["round_no"] = 100; old_room["status"] = "finished"; update(old_room, 100004);
    require(ordering.running(), "an old human room overwrote its replacement");
    auto old_round = human; old_round["round_no"] = 3; old_round["status"] = "finished"; update(old_round, 100005);
    require(ordering.running(), "an old human round overwrote the current round");
    human["round_no"] = 5; human["state"]["revision"] = 0; human["status"] = "finished"; update(human, 100006);
    require(!ordering.running(), "a new human round with a lower revision was rejected");

    int ages = 0, leg_results = 0, final_value = 0;
    Controller scoring(2, -1, false, {}, call, [](int, int) {}, [](int) {}, [&] { ++ages; },
        [&](const std::string& event, Json fields, bool) {
            if (event == "leg_finished") ++leg_results;
            if (event == "match_finished") final_value = fields.at("final_value").get<int>();
        });
    match["state"]["revision"] = 1;
    scoring.update({{"bot", {{"id", 1}}}, {"matches", {match}}, {"server_now_ms", 100000}}, now_ms(), now_ms());
    match["state"]["revision"] = 2; match["state"]["totals"] = {60, 68};
    match["state"]["legs"][0]["status"] = "timeout"; match["state"]["legs"][0]["result_discs"] = {0, 64};
    match["state"]["legs"][1]["status"] = "stopped"; match["state"]["legs"][1]["discs"] = {4, 60};
    scoring.update({{"matches", {match}}, {"server_now_ms", 100001}}, now_ms(), now_ms());
    require(!scoring.running() && ages == 1 && leg_results == 2 && final_value == 8,
        "timeout/stopped results must use result_discs or discs and age the completed pair once");
    auto no_moves = match_fixture(); no_moves["status"] = "running";
    std::vector<int> pass_board(64); pass_board[0] = 2; pass_board[1] = 1;
    for (auto& leg : no_moves["state"]["legs"]) { leg["board"] = pass_board; leg["legal_moves"] = Json::array(); }
    int pass_calls = 0;
    auto pass_api = [&](const Json& body, std::atomic_bool&) {
        require(body.at("move") == -1, "paired no-move position must send an explicit pass");
        ++pass_calls; return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}};
    };
    auto pass_search = [](const Leg&, bool, int, bool*, Millis, Millis) { return MoveResult{}; };
    Controller passes(2, -1, false, pass_search, pass_api, [](int, int) {});
    passes.update({{"bot", {{"id", 1}}}, {"matches", {no_moves}}, {"server_now_ms", 100000}}, now_ms(), now_ms());
    auto deadline = now_ms() + 500;
    while (now_ms() < deadline) {
        passes.tick();
        auto job = passes.job(123, 1); if (job && job->sent) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    passes.stop(); require(pass_calls == 1, "paired pass was not sent exactly once");
    std::atomic_bool stop(false), reconnect(false);
    {
        StreamWatchdog watchdog(stop, &reconnect, 100);
        for (int i = 0; i < 4; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(30)); watchdog.received(); }
        require(!watchdog.cancelled, "ping events did not keep the stream alive");
        reconnect = true;
        auto deadline = now_ms() + 500;
        while (!watchdog.cancelled && now_ms() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(watchdog.cancelled, "resynchronization did not cancel the old connection");
    }
    reconnect = false;
    {
        StreamWatchdog watchdog(stop, &reconnect, 60);
        auto deadline = now_ms() + 500;
        while (!watchdog.cancelled && now_ms() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(watchdog.cancelled, "silent stream did not time out");
    }
    {
        // The closing line (2026-11-22): "replaced" waits 30-60 s, then doubles from the third close in 10 minutes up
        // to 15 minutes; a connection held for 10 minutes starts the count again.
        ReplacedBackoff backoff;
        require(backoff.next(0, 0.0) == 30000 && backoff.next(1000, 0.5) == 45000, "first replaced closes must wait 30-60 s");
        require(backoff.next(2000, 0.0) == 60000 && backoff.next(3000, 0.0) == 120000, "repeated replaced closes must double the wait");
        Millis wait = 0;
        for (int i = 0; i < 10; ++i) wait = backoff.next(4000 + i, 0.999);
        require(wait >= 450000 && wait < 900000, "replaced wait must stay under 15 minutes");
        backoff.connection_ended(599999);
        require(backoff.next(5000, 0.0) == 450000, "a short connection must keep the doubled wait");
        backoff.connection_ended(600000);
        require(backoff.next(700000, 0.0) == 30000, "a connection held for 10 minutes must reset the replaced count");
        require(std::string(stream_path()) == "/flipsight_api/bot-stream?state=1&moves=1",
            "the stream must request the initial state and move events");
        require(closing_reason("server_shutdown") == "server_shutdown" && closing_reason(Json()) == "?" &&
            closing_reason("re placed\n") == "replaced", "closing reasons must be short plain text");

        // run_session: after "replaced" the next connection waits; after "overflow" it comes at once.
        ClosingPolicy policy; policy.replaced_wait_ms = 300; policy.resync_wait_ms = 20;
        std::vector<Millis> opened, closed;
        std::mutex times;
        std::atomic<int> replaced_logs{0}, overflow_logs{0};
        auto closing_stream = [&](std::atomic_bool& stop, const std::function<void(const Json&)>& consume, const std::atomic_bool&) {
            int connection;
            { std::lock_guard<std::mutex> lock(times); opened.push_back(now_ms()); connection = static_cast<int>(opened.size()); }
            Millis server = 200000 + connection * 1000;
            consume({{"type", "hello"}, {"api", 2}, {"bot_id", 1}, {"server_now_ms", server}});
            consume({{"type", "state"}, {"view", "agent"}, {"ok", true}, {"bot", {{"id", 1}}},
                {"matches", Json::array()}, {"server_now_ms", server + 1}});
            if (connection <= 2) {
                consume({{"type", "closing"}, {"reason", connection == 1 ? "replaced" : "overflow"}, {"server_now_ms", server + 2}});
                std::lock_guard<std::mutex> lock(times); closed.push_back(now_ms());
                return HttpResponse{200};
            }
            while (!stop) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return HttpResponse{200};
        };
        auto ok_call = [](const Json&, std::atomic_bool&) { return Reply{200, {{"ok", true}}, now_ms(), now_ms(), {}}; };
        auto closing_log = [&](const std::string& event, Json fields, bool) {
            if (event == "stream_replaced") ++replaced_logs;
            if (event == "stream_closing" && fields.value("reason", std::string()) == "overflow") ++overflow_logs;
        };
        Controller idle(1, -1, false, {}, ok_call, [](int, int) {});
        auto started = now_ms();
        int closing_result = run_session(idle, ok_call, closing_stream, {{"engine_threads", 1}}, closing_log, [&] {
            std::lock_guard<std::mutex> lock(times); return opened.size() >= 3 || now_ms() - started > 5000;
        }, policy);
        require(closing_result == 0 && opened.size() == 3 && closed.size() == 2, "closing lines must end the stream and reconnect");
        require(opened[1] - closed[0] >= 300, "a replaced stream reconnected before the replaced wait");
        require(opened[2] - closed[1] < 250, "an overflow close must reconnect at once");
        require(replaced_logs == 1 && overflow_logs == 1, "closing reasons must be logged");
    }
    std::cout << "PASS: v2 hello/state/match, stream admission, one environment report, reconnect recovery, revision ordering "
        "and closing-line waits\n";
} catch (const std::exception& error) { std::cerr << "FAIL: " << error.what() << '\n'; return 1; }
