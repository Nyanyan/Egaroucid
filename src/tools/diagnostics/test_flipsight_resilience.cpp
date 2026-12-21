// Offline recovery tests: no sockets, engine, resources or real credentials.
#include "../../console/flipsight_session.hpp"
#include <iostream>
using namespace flipsight;
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
Reply success() { return {200, {{"ok", true}}, now_ms(), now_ms(), {}}; }
Json match_fixture(Millis id = 123) {
    std::vector<int> board(64); board[27] = board[36] = 2; board[28] = board[35] = 1;
    Json leg = {{"board", board}, {"turn", 1}, {"revision", 1}, {"status", "active"}, {"history", Json::array()},
        {"clocks_ms", {60000, 60000}}, {"turn_started_ms", 100000}, {"legal_moves", {19, 26, 37, 44}}};
    return {{"id", id}, {"bot_a", 2}, {"bot_b", 1}, {"status", "pending"},
        {"state", {{"version", 1}, {"revision", 1}, {"status", "active"}, {"legs", {leg, leg}}}}};
}
void hello(const std::function<void(const Json&)>& consume, Millis server) {
    consume({{"type", "hello"}, {"api", 2}, {"bot_id", 1}, {"state_follows", true}, {"server_now_ms", server}});
}
void state(const std::function<void(const Json&)>& consume, Millis server, Json matches = Json::array()) {
    consume({{"type", "state"}, {"view", "agent"}, {"bot", {{"id", 1}, {"max_games", 2}}},
        {"matches", matches}, {"server_now_ms", server}});
}
void check_budget_and_jitter() {
    ClosingPolicy policy;
    require(policy.resync_budget == 5 && policy.resync_window_ms == 600000 && policy.resync_merge_ms == 3000 &&
        policy.state_wait_ms == 3000 && policy.environment_retry_ms == 30000, "official recovery defaults changed");
    ResyncBudget budget;
    require(budget.request(0, false, false) == ResyncBudget::in_flight && budget.count() == 0, "down stream consumed budget");
    require(budget.request(0, true, false) == ResyncBudget::start, "first resync was delayed");
    require(budget.request(2999, true, false) == ResyncBudget::merged && budget.count() == 1, "nearby requests were not merged");
    require(budget.request(3000, true, true) == ResyncBudget::in_flight && budget.count() == 1, "in-flight resync was counted twice");
    for (int i = 1; i < 5; ++i) require(budget.request(i * 3000, true, false) == ResyncBudget::start, "budget rejected an allowed resync");
    require(budget.request(15000, true, false) == ResyncBudget::exhausted && budget.count() == 5, "sixth resync exceeded budget");
    require(budget.request(599999, true, false) == ResyncBudget::exhausted, "budget expired too early");
    require(budget.request(600000, true, false) == ResyncBudget::start && budget.count() == 5, "rolling window did not release its oldest entry");
    for (int base : {1, 2, 4, 8, 16, 30, 60}) {
        auto floor = std::min(30, base) * 1000LL;
        require(stream_retry_delay(base, 0) == floor && stream_retry_delay(base, .5) == floor + 500 &&
            stream_retry_delay(base, .999999) == floor + 999, "ordinary backoff jitter or 30-second base cap changed");
    }
}
void check_command_queue(bool expire, bool retry_after = false) {
    std::atomic_int environments{0}, first_accepts{0}, second_accepts{0};
    std::vector<Millis> reports;
    std::atomic<Millis> second_at{0}, retried_at{0};
    auto started = now_ms();
    auto call = [&](const Json& command, std::atomic_bool&) {
        if (command.at("action") == "agent_environment") {
            reports.push_back(now_ms()); ++environments;
            Reply reply;
            if (retry_after) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); reply.retry_after = 80; }
            return reply; // Persistent failure must leave admissions running.
        }
        if (command.at("match_id") == 123) {
            if (++first_accepts == 1) return Reply{503};
            retried_at = now_ms();
        } else { ++second_accepts; second_at = now_ms(); }
        return success();
    };
    auto stream = [&](std::atomic_bool& stop, const std::function<void(const Json&)>& consume, const std::atomic_bool& reconnect) {
        hello(consume, 100000);
        state(consume, 100000, {match_fixture(), match_fixture(124)});
        if (expire) {
            while (!stop && first_accepts == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            state(consume, 100001);
        }
        while (!stop && !reconnect) {
            consume({{"type", "ping"}, {"server_now_ms", 100000 + now_ms() - started}});
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return HttpResponse{200};
    };
    Controller controller(1, -1, false, {}, call, [](int, int) {});
    ClosingPolicy policy; policy.environment_retry_ms = 40;
    int result = run_session(controller, call, stream, Json::object(), [](const std::string&, Json, bool) {},
        [&] { return now_ms() - started > (expire ? 400 : 650); }, policy);
    require(result == 0 && environments >= 3 && (expire || second_accepts == 1), "environment/accept retry held another admission");
    for (size_t i = 1; i < reports.size(); ++i) require(reports[i] - reports[i - 1] >= (retry_after ? 100 : 40),
        "environment retried before its interval or the response's Retry-After deadline");
    if (expire) require(first_accepts == 1, "expired challenge was retried");
    else require(first_accepts == 2 && second_at < retried_at, "a failed acceptance blocked the next challenge");
}
void check_state_timeout(bool supply_state) {
    std::atomic_int connections{0}, requested{0}, skipped{0};
    auto started = now_ms();
    auto call = [](const Json&, std::atomic_bool&) { return success(); };
    auto stream = [&](std::atomic_bool& stop, const std::function<void(const Json&)>& consume, const std::atomic_bool& reconnect) {
        ++connections;
        hello(consume, 100000 + now_ms() - started);
        if (supply_state) state(consume, 100000 + now_ms() - started);
        while (!stop && !reconnect) {
            consume({{"type", "ping"}, {"server_now_ms", 100000 + now_ms() - started}});
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return HttpResponse{200};
    };
    auto log = [&](const std::string& event, Json, bool) {
        if (event == "stream_resync_requested") ++requested;
        if (event == "stream_resync_skipped") ++skipped;
    };
    Controller controller(1, -1, false, {}, call, [](int, int) {});
    ClosingPolicy policy; policy.state_wait_ms = 40; policy.resync_merge_ms = 10; policy.resync_wait_ms = 1;
    int result = run_session(controller, call, stream, Json::object(), log,
        [&] { return skipped > 0 || now_ms() - started > (supply_state ? 160 : 2000); }, policy);
    require(result == 0, "state deadline session failed");
    if (supply_state) require(connections == 1 && requested == 0, "valid state failed to cancel its deadline");
    else require(connections == 6 && requested == 5 && skipped == 1, "state timeout must use the common five-resync budget and then skip");
}
void check_retry_branch() {
    std::atomic_bool logged{false}; std::atomic<Millis> delay{0};
    auto call = [](const Json&, std::atomic_bool&) { return success(); };
    auto stream = [](std::atomic_bool&, const std::function<void(const Json&)>&, const std::atomic_bool&) { return HttpResponse{500}; };
    auto log = [&](const std::string& event, Json fields, bool) {
        if (event == "stream_retry") { delay = fields.at("retry_ms").get<Millis>(); logged = true; }
    };
    Controller controller(1, -1, false, {}, call, [](int, int) {});
    auto started = now_ms();
    int result = run_session(controller, call, stream, Json::object(), log, [&] { return logged || now_ms() - started > 1000; });
    require(result == 0 && logged && delay >= 1000 && delay < 2000, "stream failures did not use jittered backoff");
}
void check_other_board(int status, bool fresh_news = false) {
    std::atomic_bool failed{false}; std::atomic_int good_moves{0}, failed_moves{0}; Json original;
    auto call = [&](const Json& body, std::atomic_bool&) {
        if (body.at("leg") == 0) { ++good_moves; return success(); }
        if (++failed_moves == 1) { original = body; failed = true; return Reply{status}; }
        require(body == original, "local retry changed the move or revision"); return success();
    };
    auto search = [&](const Leg& leg, bool, int, bool* searching, Millis, Millis) {
        if (leg.index == 0) while (!failed && *searching) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        for (int i = 0; i < 64; ++i) if (leg.legal & (1ULL << i)) return MoveResult{i, 0, 1};
        return MoveResult{};
    };
    Controller controller(1, -1, false, search, call, [](int, int) {});
    auto match = match_fixture(); match["status"] = "running";
    // bot_b is black on leg 1; make it black on leg 0 too for this scheduling fixture.
    match["state"]["legs"][0]["black_participant"] = 1;
    auto data = Json{{"bot", {{"id", 1}}}, {"matches", {match}}, {"server_now_ms", 100000}};
    controller.update(data, now_ms(), now_ms());
    auto end = now_ms() + 1500;
    while (now_ms() < end && (good_moves == 0 || (status != 409 && failed_moves < 2))) {
        controller.tick(); std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(good_moves == 1 && failed && !controller.need_resync, "a failed board stopped the other board");
    if (status == 409) {
        auto job = controller.job(123, 1);
        // Collect the completed HTTP response before reading its conflict timestamp.
        controller.tick();
        require(job && job->sent && failed_moves == 1, "409 move was not dropped");
        if (fresh_news) {
            data["server_now_ms"] = 100001;
            controller.update(data, job->failed_at + 1, job->failed_at + 1);
        }
        controller.tick(job->failed_at + 1001);
        require(controller.need_resync != fresh_news, "409 must request resync only after one second without match news");
    } else require(failed_moves == 2, "transient move was not retried independently");
    controller.stop();
}
int main() try {
    check_budget_and_jitter();
    check_command_queue(false); check_command_queue(true);
    check_command_queue(false, true);
    check_state_timeout(false); check_state_timeout(true); check_retry_branch();
    for (int status : {0, 408, 429, 503}) check_other_board(status);
    check_other_board(409); check_other_board(409, true);
    std::cout << "PASS: scheduled environment/admission retries, rolling resync budget, board-local failures, state deadline and jitter\n";
} catch (const std::exception& error) { std::cerr << "FAIL: " << error.what() << '\n'; return 1; }
