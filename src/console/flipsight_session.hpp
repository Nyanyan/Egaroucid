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
    Millis move_resync_interval_ms = 90000;
};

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
    bool accepting = false, stream_open = false, stream_paused = false, drain_running = false;
    bool move_resync_pending = false;
    std::optional<Millis> last_move_reconnect;
    auto move_retry_delay = [&]() -> Millis {
        if (!move_resync_pending || !last_move_reconnect) return 0;
        return std::max<Millis>(0, *last_move_reconnect + closing_policy.move_resync_interval_ms - now_ms());
    };
    std::deque<Update> incoming;
    std::deque<Json> commands{Json{{"action", "agent_environment"}, {"environment", environment}}};
    std::deque<FinishedMatch> pending_books;
    FinishMatch completed;
    if (learn || archive) completed = [&](FinishedMatch match) {
        if (learn && match.lost) {
            if (pending_books.empty() && hold_aging) hold_aging(true);
            pending_books.push_back(std::move(match));
            std::lock_guard<std::mutex> lock(mutex);
            accept_cancel = true;
            std::erase_if(commands, [](const Json& command) { return command.at("action") == "agent_accept"; });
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
        else { incoming.clear(); incoming.push_back({{{"type", "resync_required"}}, 0, now_ms(), requested}); reconnect = true; }
        wake.notify_all();
    };
    controller.disconnected();
    std::thread command_worker([&] {
        try {
            while (!stop) {
                Json command;
                bool acceptance;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    wake.wait(lock, [&] { return stop || !commands.empty(); });
                    if (stop) break;
                    command = std::move(commands.front()); commands.pop_front();
                    acceptance = command.at("action") == "agent_accept";
                    if (acceptance && (accept_cancel || operator_requested())) continue;
                    accepting = acceptance;
                }
                auto& cancel = acceptance ? accept_cancel : stop;
                int attempt = 0;
                while (!stop && !cancel && !(acceptance && operator_requested())) {
                    Reply reply;
                    try { reply = call(command, cancel); } catch (...) {}
                    if (cancel) break;
                    if (reply.status == 401 || reply.status == 403) { denied = true; stop = true; wake.notify_all(); break; }
                    if (reply.ok()) break;
                    bool transient = reply.status == 0 || reply.status == 408 || reply.status == 429 || reply.status >= 500;
                    if (!transient) {
                        log("command_failed", {{"action", command.at("action")}, {"http_status", reply.status}}, true);
                        if (command.at("action") == "agent_accept") publish({{"type", "command_rejected"}, {"match_id", command.at("match_id")}});
                        break;
                    }
                    Millis delay = std::max<Millis>(reply.retry_after, std::min<Millis>(30000, 250LL << std::min(attempt++, 7)));
                    log("command_retry", {{"action", command.at("action")}, {"http_status", reply.status}, {"retry_ms", delay}}, true);
                    std::unique_lock<std::mutex> lock(mutex);
                    wake.wait_for(lock, std::chrono::milliseconds(delay), [&] { return stop || cancel; });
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
                    auto delay = move_retry_delay();
                    if (!delay) break;
                    wake.wait_for(lock, std::chrono::milliseconds(delay));
                }
                if (stop) break;
                if (move_resync_pending) {
                    last_move_reconnect = now_ms();
                    move_resync_pending = false;
                }
                reconnect = false;
                stream_open = true;
            }
            auto began = now_ms();
            Millis retry = backoff * 1000;
            Millis server_retry = 0, connected_at = 0;
            Millis move_delay = 0;
            std::string closing;
            try {
                auto response = stream(stop, [&](const Json& event) {
                    const auto type = event.value("type", std::string());
                    // The server closes the connection right after its closing line; only the reason is needed.
                    if (type == "closing") { closing = closing_reason(event.value("reason", Json())); return; }
                    if (type == "hello" && !connected_at) connected_at = now_ms();
                    publish(event, began);
                }, reconnect);
                if (response.status == 401 || response.status == 403) { denied = true; stop = true; }
                server_retry = response.retry_after;
                retry = std::max(retry, response.retry_after);
            } catch (...) { if (!stop) log("stream_failed", Json::object(), true); }
            {
                std::lock_guard<std::mutex> lock(mutex);
                stream_open = false;
                move_delay = move_retry_delay();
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
                retry = std::max(move_delay, replaced.next(ended, unit(random)));
                backoff = 1;
                log("stream_replaced", {{"retry_ms", retry}, {"recent_closes", replaced.recent_closes()},
                    {"window_minutes", closing_policy.replaced_window_ms / 60000}}, true);
            } else if (closing == "overflow" || closing == "server_shutdown") {
                retry = std::max(move_delay, closing_policy.resync_wait_ms);
                backoff = 1;
                log("stream_closing", {{"reason", closing}, {"retry_ms", retry}}, true);
            } else {
                if (ended - began >= 30000) { backoff = 1; retry = std::max<Millis>(1000, server_retry); }
                retry = std::max(retry, move_delay);
                Json fields = {{"retry_ms", retry}};
                if (!closing.empty()) fields["reason"] = closing;
                log("stream_retry", fields, true);
            }
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait_for(lock, std::chrono::milliseconds(retry), [&] { return stop.load(); });
            }
            if (closing != "replaced" && closing != "overflow" && closing != "server_shutdown") backoff = std::min(30, backoff * 2);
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
    auto begin_drain = [&] {
        if (draining) return;
        draining = true;
        controller.drain();
        std::lock_guard<std::mutex> lock(mutex);
        accept_cancel = true;
        std::erase_if(commands, [](const Json& command) { return command.at("action") == "agent_accept"; });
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
                    continue;
                }
                if (awaiting_hello && type != "hello") continue;
                try {
                    controller.event(update.event, update.received, update.started, completed);
                    if (type == "hello") {
                        awaiting_hello = false;
                        log("stream_connected", {{"api", 2}, {"moves", update.event.value("moves", Json()) == true}}, false);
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
            if (controller.need_resync) {
                std::lock_guard<std::mutex> lock(mutex);
                controller.need_resync = false;
                // A first malformed delta can recover promptly. Space repeated recovery connections
                // even if the previous stream closed before the controller saw the malformed event.
                if (std::exchange(controller.move_resync, false)) move_resync_pending = true;
                controller.disconnected(); awaiting_hello = true; reconnect = true;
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
                    stream_paused = true;
                    reconnect = true;
                    // The next iteration drains any final events received while the stream was closing.
                    if (stream_open || accepting || !incoming.empty()) continue;
                }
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
                std::lock_guard<std::mutex> lock(mutex);
                accepted.clear();
                accept_cancel = false;
                if (!interrupted()) stream_paused = false;
                wake.notify_all();
                continue;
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
            if (!operator_requested() && !awaiting_hello && pending_books.empty()) {
                auto challenge = controller.pending_challenge(accepted);
                if (challenge && accepted.insert(integer(challenge->at("match_id"))).second) {
                    std::lock_guard<std::mutex> lock(mutex);
                    commands.push_back(*challenge); wake.notify_all();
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
