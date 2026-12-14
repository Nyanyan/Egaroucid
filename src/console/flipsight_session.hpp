/* Egaroucid Project: FlipSight API v2 stream session. GPL-3.0-or-later. */
#pragma once
#include <random>
#include "flipsight_client.hpp"

namespace flipsight {
using Stream = std::function<HttpResponse(std::atomic_bool&, const std::function<void(const Json&)>&, const std::atomic_bool&)>;
using Learn = std::function<void(const FinishedMatch&)>;

// Waits after the server's closing line, the last line before it closes the stream (FlipSight API, 2026-11-22).
// "replaced": another connector opened a stream with this bot token and the server closed this one. Reconnecting at
// once would close that one in turn, and the two would keep closing each other (and pass the 10 stream connections in
// 10 minutes that automatic matching allows). So wait replaced_wait_ms to twice that; from the replaced_repeat-th close
// within replaced_window_ms on, each close doubles the wait, at most replaced_max_ms. A connection that stays up for
// replaced_clear_ms starts the count again. These are the values of the official connector 1.5.4.
// "overflow" (unsent lines were dropped) and "server_shutdown": reconnect after resync_wait_ms and take the new state.
struct ClosingPolicy {
    Millis replaced_wait_ms = 30000, replaced_max_ms = 900000, replaced_window_ms = 600000, replaced_clear_ms = 600000;
    int replaced_repeat = 3;
    Millis resync_wait_ms = 200;
    Millis resync_window_ms = 600000, resync_merge_ms = 3000, state_wait_ms = 3000;
    size_t resync_budget = 5;
    Millis environment_retry_ms = 30000;
};

// Counts voluntary resyncs only. Transport failures and server closing lines use their own waits.
class ResyncBudget {
    ClosingPolicy policy;
    std::deque<Millis> requested;
public:
    enum Decision { start, merged, in_flight, exhausted };
    explicit ResyncBudget(const ClosingPolicy& value = {}) : policy(value) {}
    Decision request(Millis now, bool healthy, bool reconnecting) {
        while (!requested.empty() && now - requested.front() >= policy.resync_window_ms) requested.pop_front();
        if (!healthy || reconnecting) return in_flight;
        if (!requested.empty() && now - requested.back() < policy.resync_merge_ms) return merged;
        if (requested.size() >= policy.resync_budget) return exhausted;
        requested.push_back(now);
        return start;
    }
    size_t count() const { return requested.size(); }
};

inline Millis stream_retry_delay(int backoff, double random01) {
    return std::min(30, backoff) * 1000LL + std::clamp<Millis>(static_cast<Millis>(random01 * 1000), 0, 999);
}

class ReplacedBackoff {
    ClosingPolicy policy;
    std::deque<Millis> closes;
    int level = 0;
public:
    explicit ReplacedBackoff(const ClosingPolicy& closing = {}) : policy(closing) {}
    // connected_ms: how long the connection that just ended had been up after its hello (0 without hello).
    void connection_ended(Millis connected_ms) {
        if (connected_ms >= policy.replaced_clear_ms) { closes.clear(); level = 0; }
    }
    size_t recent_closes() const { return closes.size(); }
    // Counts a "replaced" close at local time now and returns the wait; random01 in [0, 1) spreads two copies apart.
    Millis next(Millis now, double random01) {
        while (!closes.empty() && now - closes.front() >= policy.replaced_window_ms) closes.pop_front();
        closes.push_back(now);
        if (level || static_cast<int>(closes.size()) >= policy.replaced_repeat) ++level;
        double base = std::min(policy.replaced_max_ms / 2.0, policy.replaced_wait_ms * std::ldexp(1.0, std::min(level, 30)));
        return static_cast<Millis>(base * (1.0 + std::clamp(random01, 0.0, 1.0)));
    }
};

inline int run_session(Controller& controller, const Call& call, const Stream& stream,
        const Json& environment, const Event& log, const std::function<bool()>& interrupted,
        const ClosingPolicy& closing_policy = {}, const Learn& learn = {}, const Learn& archive = {},
        const std::function<void(bool)>& hold_aging = {}, const std::atomic_bool* disconnect_requested = nullptr) {
    auto operator_requested = [&] { return disconnect_requested && disconnect_requested->load(); };
    struct Update { Json event; Millis started, received; bool during_disconnect; };
    std::atomic_bool stop(false), reconnect(false), denied(false);
    std::atomic_bool accept_cancel(false);
    std::mutex mutex;
    std::condition_variable wake;
    bool accepting = false, stream_open = false, stream_healthy = false, stream_paused = false, drain_running = false;
    ResyncBudget resync_budget(closing_policy);
    bool resync_pending = false;
    std::optional<Millis> state_due;
    std::deque<Update> incoming;
    struct Command { Json body; Millis ready_at = 0; int attempts = 0; };
    std::deque<Command> commands{{Json{{"action", "agent_environment"}, {"environment", environment}}}};
    std::set<Millis> pending_accepts;
    std::deque<FinishedMatch> pending_books;
    FinishMatch completed;
    if (learn || archive) completed = [&](FinishedMatch match) {
        if (learn && match.lost) {
            if (pending_books.empty() && hold_aging) hold_aging(true);
            pending_books.push_back(std::move(match));
            std::lock_guard<std::mutex> lock(mutex);
            accept_cancel = true;
            std::erase_if(commands, [](const Command& command) { return command.body.at("action") == "agent_accept"; });
            wake.notify_all();
        } else if (archive) {
            try { archive(match); }
            catch (const std::exception& error) {
                log("book_record_failed", {{"match_id", match.snapshot.at("id")}, {"reason", error.what()}}, true);
            }
        }
    };
    auto publish = [&](Json event, Millis started = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        const bool requested = operator_requested();
        if (incoming.size() < 128) incoming.push_back({std::move(event), started, now_ms(), requested});
        else { incoming.clear(); incoming.push_back({{{"type", "resync_required"}}, 0, now_ms(), requested}); }
        wake.notify_all();
    };
    controller.disconnected();
    std::thread command_worker([&] {
        try {
            while (!stop) {
                Command scheduled;
                bool acceptance;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    while (!stop) {
                        auto ready = std::find_if(commands.begin(), commands.end(), [](const Command& c) { return c.ready_at <= now_ms(); });
                        if (ready != commands.end()) {
                            scheduled = std::move(*ready); commands.erase(ready);
                            break;
                        }
                        if (commands.empty()) wake.wait(lock);
                        else {
                            auto first = std::min_element(commands.begin(), commands.end(),
                                [](const Command& a, const Command& b) { return a.ready_at < b.ready_at; });
                            wake.wait_for(lock, std::chrono::milliseconds(std::max<Millis>(1, first->ready_at - now_ms())));
                        }
                    }
                    if (stop) break;
                    const auto& command = scheduled.body;
                    acceptance = command.at("action") == "agent_accept";
                    if (acceptance && (accept_cancel || operator_requested() || !pending_accepts.count(integer(command.at("match_id"))))) continue;
                    accepting = acceptance;
                }
                const auto& command = scheduled.body;
                auto& cancel = acceptance ? accept_cancel : stop;
                if (!stop && !cancel && !(acceptance && operator_requested())) {
                    const auto attempted_at = now_ms();
                    Reply reply;
                    try { reply = call(command, cancel); } catch (...) {}
                    if (reply.status == 401 || reply.status == 403) { denied = true; stop = true; wake.notify_all(); break; }
                    if (!cancel && !reply.ok()) {
                        bool transient = reply.status == 0 || reply.status == 408 || reply.status == 429 || reply.status >= 500;
                        if (!transient) {
                            log("command_failed", {{"action", command.at("action")}, {"http_status", reply.status}}, true);
                            if (acceptance) publish({{"type", "command_rejected"}, {"match_id", command.at("match_id")}});
                        } else {
                            Millis delay = acceptance ? std::min<Millis>(30000, 250LL << std::min(scheduled.attempts++, 7))
                                : closing_policy.environment_retry_ms;
                            const auto finished_at = now_ms();
                            scheduled.ready_at = acceptance ? finished_at + std::max(delay, reply.retry_after) :
                                std::max(attempted_at + delay, finished_at + reply.retry_after);
                            log("command_retry", {{"action", command.at("action")}, {"http_status", reply.status},
                                {"retry_ms", std::max<Millis>(0, scheduled.ready_at - finished_at)}}, true);
                            std::lock_guard<std::mutex> lock(mutex);
                            if (!acceptance || (!accept_cancel && pending_accepts.count(integer(command.at("match_id")))))
                                commands.push_back(std::move(scheduled));
                        }
                    }
                }
                std::lock_guard<std::mutex> lock(mutex);
                accepting = false;
                wake.notify_all();
            }
        } catch (...) { log("command_failed", Json::object(), true); stop = true; wake.notify_all(); }
    });
    std::thread stream_worker([&] {
        int backoff = 1;
        ReplacedBackoff replaced(closing_policy);
        std::mt19937 random(std::random_device{}());
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        while (!stop) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                while (!stop) {
                    if (stream_paused || (operator_requested() && !drain_running)) {
                        wake.wait(lock);
                        continue;
                    }
                    break;
                }
                if (stop) break;
                reconnect = false;
                stream_open = true;
                stream_healthy = false;
            }
            auto began = now_ms();
            Millis retry = 0;
            Millis server_retry = 0, connected_at = 0;
            std::string closing;
            try {
                auto response = stream(stop, [&](const Json& event) {
                    const auto type = event.value("type", std::string());
                    // The server closes the connection right after its closing line; only the reason is needed.
                    if (type == "closing") { closing = closing_reason(event.value("reason", Json())); return; }
                    if (type == "hello") {
                        if (!connected_at) connected_at = now_ms();
                        backoff = 1;
                        std::lock_guard<std::mutex> lock(mutex);
                        stream_healthy = true;
                    }
                    publish(event, began);
                }, reconnect);
                if (response.status == 401 || response.status == 403) { denied = true; stop = true; }
                server_retry = response.retry_after;
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (!stop && !stream_paused && !reconnect) log("stream_failed", Json::object(), true);
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                stream_open = false;
                stream_healthy = false;
                wake.notify_all();
                if (stream_paused && (operator_requested() || (closing.empty() && !server_retry))) {
                    backoff = 1;
                    continue;
                }
            }
            publish({{"type", "disconnected"}});
            if (stop) break;
            auto ended = now_ms();
            replaced.connection_ended(connected_at ? ended - connected_at : 0);
            if (closing == "replaced") {
                retry = replaced.next(ended, unit(random));
                backoff = 1;
                log("stream_replaced", {{"retry_ms", retry}, {"recent_closes", replaced.recent_closes()},
                    {"window_minutes", closing_policy.replaced_window_ms / 60000}}, true);
            } else if (closing == "overflow" || closing == "server_shutdown") {
                retry = closing_policy.resync_wait_ms;
                backoff = 1;
                log("stream_closing", {{"reason", closing}, {"retry_ms", retry}}, true);
            } else if (reconnect) {
                retry = std::max(closing_policy.resync_wait_ms, server_retry);
                log("stream_resync", {{"retry_ms", retry}}, true);
            } else {
                retry = std::max(stream_retry_delay(backoff, unit(random)), server_retry);
                Json fields = {{"retry_ms", retry}};
                if (!closing.empty()) fields["reason"] = closing;
                log("stream_retry", fields, true);
            }
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait_for(lock, std::chrono::milliseconds(retry), [&] { return stop.load(); });
            }
            if (!reconnect && closing != "replaced" && closing != "overflow" && closing != "server_shutdown") backoff = std::min(30, backoff * 2);
        }
    });
    auto stop_network = [&] {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true; reconnect = true; accept_cancel = true;
        }
        wake.notify_all();
        controller.stop();
        if (command_worker.joinable()) command_worker.join();
        if (stream_worker.joinable()) stream_worker.join();
    };
    bool awaiting_hello = true;
    bool draining = false, waiting_logged = false, graceful = false;
    bool pause_practice_sent = false;
    std::optional<Millis> pause_ready_at;
    auto queue_environment = [&](bool practice_mode) {
        if (!environment.is_object()) return;
        Json env = environment;
        env["practice"] = practice_mode;
        std::lock_guard<std::mutex> lock(mutex);
        std::erase_if(commands, [](const Command& c) { return c.body.at("action") == "agent_environment"; });
        commands.push_front({Json{{"action", "agent_environment"}, {"environment", std::move(env)}}});
        wake.notify_all();
    };
    auto begin_drain = [&] {
        if (draining) return;
        draining = true;
        controller.drain();
        std::lock_guard<std::mutex> lock(mutex);
        accept_cancel = true;
        std::erase_if(commands, [](const Command& command) { return command.body.at("action") == "agent_accept"; });
        wake.notify_all();
    };
    auto finish_disconnect = [&](size_t remaining_books) {
        if (graceful) return;
        graceful = true;
        if (remaining_books) log("disconnect_book_pending", {{"matches", remaining_books}}, false);
        stop_network();
        log("disconnected", Json::object(), false);
    };
    std::set<Millis> accepted;
    int result = 0;
    try {
        while (!stop && !interrupted()) {
            std::deque<Update> updates;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait_for(lock, std::chrono::milliseconds(10), [&] { return stop || !incoming.empty(); });
                incoming.swap(updates);
            }
            for (const auto& update : updates) {
                if (update.during_disconnect) begin_drain();
                const auto type = update.event.value("type", std::string());
                if (type == "command_rejected") {
                    accepted.erase(integer(update.event.at("match_id")));
                    if (!draining) controller.need_resync = true;
                    continue;
                }
                if (type == "disconnected" || type == "resync_required") {
                    controller.disconnected(); awaiting_hello = true;
                    state_due.reset();
                    if (type == "resync_required") controller.need_resync = true;
                    continue;
                }
                if (awaiting_hello && type != "hello") continue;
                try {
                    controller.event(update.event, update.received, update.started, completed);
                    if (type == "hello") {
                        awaiting_hello = false;
                        state_due = update.received + closing_policy.state_wait_ms;
                        log("stream_connected", {{"api", 2}, {"moves", update.event.value("moves", Json()) == true}}, false);
                    } else if (type == "state" && update.event.value("view", std::string()) == "agent" && !controller.need_resync) {
                        state_due.reset();
                        resync_pending = false;
                    }
                } catch (const Json::exception& error) {
                    log("invalid_server_state", {{"source", "stream"}, {"json_error_id", error.id}}, true);
                    controller.need_resync = true;
                } catch (...) {
                    log("invalid_server_state", {{"source", "stream"}}, true);
                    controller.need_resync = true;
                }
                if (controller.move_resync) break;
            }
            if (operator_requested() && !draining) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    // Apply events received before the request before deciding which matches to finish.
                    if (!incoming.empty() && !incoming.front().during_disconnect) continue;
                }
                begin_drain();
            }
            if (state_due && now_ms() >= *state_due) {
                state_due.reset();
                controller.need_resync = true;
                log("stream_state_timeout", {{"wait_ms", closing_policy.state_wait_ms}}, true);
            }
            if (std::exchange(controller.need_resync, false) || resync_pending) {
                std::lock_guard<std::mutex> lock(mutex);
                controller.move_resync = false;
                auto decision = resync_budget.request(now_ms(), stream_open && stream_healthy, reconnect);
                resync_pending = decision == ResyncBudget::merged;
                if (decision == ResyncBudget::start) {
                    controller.disconnected(); awaiting_hello = true; reconnect = true;
                    state_due.reset();
                    log("stream_resync_requested", {{"recent_reconnects", resync_budget.count()}}, true);
                } else if (decision == ResyncBudget::exhausted) {
                    log("stream_resync_skipped", {{"recent_reconnects", resync_budget.count()},
                        {"window_ms", closing_policy.resync_window_ms}}, true);
                }
            }
            if (controller.denied) { denied = true; break; }
            const bool running = controller.running();
            if (draining) {
                std::lock_guard<std::mutex> lock(mutex);
                if (running != drain_running) {
                    drain_running = running;
                    wake.notify_all();
                }
            }
            if (draining && running && !waiting_logged) {
                waiting_logged = true;
                log("disconnect_waiting_for_match", Json::object(), false);
            }
            if ((draining || !pending_books.empty()) && !running) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (accepting || !incoming.empty()) continue;
                    if (stream_open && !pause_practice_sent && !interrupted()) {
                        pause_practice_sent = true;
                        // Hold auto-matching before closing the stream so a match cannot be assigned in flight.
                        pause_ready_at = now_ms() + 1500;
                        if (environment.is_object()) {
                            Json env = environment;
                            env["practice"] = true;
                            std::erase_if(commands, [](const Command& c) { return c.body.at("action") == "agent_environment"; });
                            commands.push_front({Json{{"action", "agent_environment"}, {"environment", std::move(env)}}});
                            wake.notify_all();
                        }
                        continue;
                    }
                    if (stream_open && pause_ready_at && now_ms() < *pause_ready_at && !interrupted()) continue;
                    stream_paused = true;
                    reconnect = true;
                    // The next iteration drains any final events received while the stream was closing.
                    if (stream_open || accepting || !incoming.empty()) continue;
                }
                pause_practice_sent = false;
                pause_ready_at.reset();
                controller.disconnected();
                awaiting_hello = true;
                controller.stop();
                size_t remaining_books = pending_books.size();
                for (const auto& loss : pending_books) {
                    if ((!graceful && stop) || interrupted()) break;
                    if (operator_requested()) finish_disconnect(remaining_books);
                    try { learn(loss); }
                    catch (const std::exception& error) {
                        log("book_generation_failed", {{"match_id", loss.snapshot.at("id")}, {"reason", error.what()}}, true);
                    } catch (...) {
                        log("book_generation_failed", {{"match_id", loss.snapshot.at("id")}}, true);
                    }
                    --remaining_books;
                }
                pending_books.clear();
                if (hold_aging) hold_aging(false);
                if (operator_requested() && !interrupted() && (!stop || graceful)) {
                    finish_disconnect(0);
                    break;
                }
                queue_environment(environment.is_object() ? environment.value("practice", false) : false);
                std::lock_guard<std::mutex> lock(mutex);
                accepted.clear();
                accept_cancel = false;
                if (!interrupted()) stream_paused = false;
                wake.notify_all();
                continue;
            }
            if (pause_practice_sent && running) {
                // A match arrived during the pre-close settle window; restore rated environment and finish it first.
                pause_practice_sent = false;
                pause_ready_at.reset();
                queue_environment(environment.is_object() ? environment.value("practice", false) : false);
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stream_paused) {
                    // A match was already starting when the stream closed. Finish it before learning.
                    controller.disconnected();
                    awaiting_hello = true;
                    stream_paused = false;
                    wake.notify_all();
                }
            }
            controller.tick();
            std::erase_if(accepted, [&](Millis id) { return !controller.pending(id); });
            {
                std::lock_guard<std::mutex> lock(mutex);
                pending_accepts = accepted;
                std::erase_if(commands, [&](const Command& c) { return c.body.at("action") == "agent_accept" &&
                    !pending_accepts.count(integer(c.body.at("match_id"))); });
            }
            if (!operator_requested() && !awaiting_hello && pending_books.empty()) {
                auto challenge = controller.pending_challenge(accepted);
                if (challenge && accepted.insert(integer(challenge->at("match_id"))).second) {
                    std::lock_guard<std::mutex> lock(mutex);
                    pending_accepts.insert(integer(challenge->at("match_id")));
                    commands.push_back({*challenge}); wake.notify_all();
                }
            }
        }
    } catch (...) { log("client_failed", Json::object(), true); result = 1; }
    if (stop && !graceful && !interrupted() && !denied) result = 1;
    stop_network();
    if (!pending_books.empty() && hold_aging) hold_aging(false);
    if (denied) { log("authentication_denied", Json::object(), true); result = 1; }
    log("stopped", {{"exit_code", result}}, false);
    return result;
}
} // namespace flipsight
