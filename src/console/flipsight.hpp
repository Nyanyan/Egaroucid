/*
    Egaroucid Project
    @file flipsight.hpp
        Native FlipSight bot client (issue #667)
    @license GPL-3.0-or-later
*/
#pragma once
#include <csignal>
#include <iostream>
#ifndef _WIN32
#include <unistd.h>
#endif
#include "flipsight_session.hpp"
#include "flipsight_book_learning.hpp"
#include "flipsight_input.hpp"
#include "option.hpp"
#include "info.hpp"

namespace flipsight {
inline volatile std::sig_atomic_t interrupted = 0;
inline void interrupt(int) { interrupted = 1; }

// Runs search() and clears *searching after limit_ms unless search() returns first.
template<class F> Search_result search_with_stop(Millis limit_ms, bool* searching, F search) {
    std::mutex mutex;
    std::condition_variable wake;
    bool complete = false;
    std::thread stopper([&] {
        std::unique_lock<std::mutex> lock(mutex);
        if (!wake.wait_for(lock, std::chrono::milliseconds(limit_ms), [&] { return complete; })) *searching = false;
    });
    auto finish = [&] {
        { std::lock_guard<std::mutex> lock(mutex); complete = true; }
        wake.notify_all(); stopper.join();
    };
    Search_result result;
    try { result = search(); } catch (...) { finish(); throw; }
    finish();
    return result;
}

// budget: the clock the time allocation may use; stop: the search must end by then (the server's first-move
// limit can make it shorter than budget).
inline MoveResult engine_search(const Leg& leg, bool pondering, int id, bool* searching,
        Millis budget, Millis stop, const Options& options, FlipSightBook* book = nullptr) {
    Board board;
    board.player = leg.turn == 1 ? leg.black : leg.white;
    board.opponent = leg.turn == 1 ? leg.white : leg.black;
    if (board.get_legal() != leg.legal) throw std::runtime_error("Invalid FlipSight legal moves");
    if (pondering) {
        if (!board.is_end()) ai_ponder(board, options.show_log, id, searching);
        return {};
    }
    if (!leg.legal) return {64, 0, 0};
    Search_result result;
    if (!options.flipsight_no_book && book && book->find(leg, board, &result))
        return {result.policy, result.value, result.depth, 0, 0, result.probability, true};
    stop = std::min(stop, budget);
    if (options.flipsight_fixed_level) {
        // ai_common's finite-time path searches by time and ignores the requested level.
        // Keep the normal level path and interrupt it only when the game clock requires it.
        result = search_with_stop(stop, searching, [&] {
            return ai_searching_thread_id(board, options.level, !options.nobook, 0,
                options.n_threads > 1, options.show_log, id, searching);
        });
    } else {
        // The time allocation gets the game clock and the leg's start position, so the first own moves of a
        // FlipSight leg get the same first-move shares as the first moves of a GGS game (IS_GGS_TOURNAMENT
        // builds; time_management.hpp calc_time_limit_ply).
        AI_Time_Limit_Match_Context context;
        context.initial_n_empties = leg.start_empties;
        auto timed = [&] {
            return ai_time_limit(board, !options.nobook, 0, options.n_threads > 1, options.show_log,
                static_cast<uint64_t>(budget), id, searching, &context);
        };
        result = stop < budget ? search_with_stop(stop, searching, timed) : timed();
    }
    // An interrupted or extremely short search can finish before depth one; its fallback move has no value.
    bool has_value = true;
    if (!is_valid_policy(result.policy) || !(leg.legal & (1ULL << result.policy))) {
        has_value = false;
        for (int i = 0; i < 64; ++i) if (leg.legal & (1ULL << i)) { result.policy = i; break; }
    }
    return {result.policy, result.value, result.depth, result.nodes, static_cast<Millis>(result.time), result.probability,
        has_value};
}

inline constexpr int FLIPSIGHT_BOOK_THREAD_ID = 16; // Live matches use IDs 0 through 15.

inline void generate_book(FlipSightBook& book, const FinishedMatch& loss, const Event& log) {
    const auto began = now_ms();
    auto match_id = loss.snapshot.at("id");
    auto lesson = book_lesson(loss);
    if (lesson.lines.empty()) {
        log("book_generation_skipped", {{"match_id", match_id}, {"reason", "No usable game record"}}, false);
        return;
    }
    BookArchive archive(book, lesson.start);
    if (integer(match_id) > 0 && lesson.lines.size() != 2) {
        archive.add(lesson);
        log("book_generation_skipped", {{"match_id", match_id}, {"reason", "Paired replay requires both boards"}}, false);
        return;
    }
    const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    const BookSearch search = [&](const Board& board, uint64_t legal, int depth, Millis limit) -> std::optional<Search_result> {
        bool searching = true;
        const int empties = HW2 - board.n_discs();
        depth = std::min(depth, empties);
        const bool exact = depth == empties;
        const int selectivity = exact || depth <= 14 ? MPC_100_LEVEL : depth >= 22 ? MPC_98_LEVEL : MPC_88_LEVEL;
        const bool parallel = threads > 1;
        auto result = search_with_stop(limit, &searching, [&] {
            auto copy = board;
            ::Search search_state(&copy, selectivity, parallel, false);
            search_state.thread_id = FLIPSIGHT_BOOK_THREAD_ID;
            auto [value, policy] = first_nega_scout_legal(&search_state, -SCORE_MAX, SCORE_MAX, depth,
                exact, {}, legal, tim(), &searching);
            Search_result result;
            if (searching && is_valid_score(value) && is_valid_policy(policy) && (legal & (1ULL << policy))) {
                result.value = value;
                result.policy = policy;
                result.depth = depth;
                result.is_end_search = exact;
                result.probability = SELECTIVITY_PERCENTAGE[selectivity];
            }
            return result;
        });
        if (result.depth != depth) return {};
        return result;
    };
    const std::function<bool()> stopping = [] { return interrupted != 0; };
    BookLearner learner(lesson, search, stopping);
    thread_pool.grow(threads - 1);
    thread_pool.set_max_thread_size(FLIPSIGHT_BOOK_THREAD_ID, threads - 1);
    auto incumbent = book.load(lesson.start);
    learner.load(archive.add(lesson));
    log("book_generation_started", {{"match_id", match_id}, {"boards", lesson.lines.size()}, {"threads", threads},
        {"budget_ms", 240000}}, false);
    learner.seed(began + 25000);
    auto trial = learner.improve(incumbent, began + 235000, [&](const BookTrial& candidate) {
        const auto verdict = candidate.verdict == BookVerification::approved ? "approved" :
            candidate.verdict == BookVerification::loss ? "loss" :
            candidate.verdict == BookVerification::rejected ? "rejected" : "incomplete";
        log("book_candidate_checked", {{"match_id", match_id}, {"candidate", learner.trials()},
            {"verdict", verdict}, {"totals", candidate.totals}, {"positions", candidate.moves.size()},
            {"elapsed_ms", now_ms() - began}}, false);
    });
    archive.add_analysis(learner.observations());
    if (interrupted) return;
    Json fields = {{"match_id", match_id}, {"searches", learner.searches()}, {"replays", learner.replays()},
        {"incomplete_searches", learner.incomplete_searches()}, {"comparisons", learner.comparisons()},
        {"completed_comparisons", learner.completed_comparisons()},
        {"positions", trial.moves.size()}, {"totals", trial.totals}, {"candidates", learner.trials()},
        {"candidates_exhausted", learner.candidates_exhausted()},
        {"elapsed_ms", now_ms() - began}};
    if (now_ms() >= began + 240000) {
        fields["reason"] = "Book generation time budget expired";
        log("book_generation_skipped", fields, false);
    } else if (trial.verdict == BookVerification::loss) {
        fields["path"] = book.save_question(lesson, trial.moves, incumbent).string();
        log("book_generation_question", fields, false);
    } else if (trial.verdict == BookVerification::approved) {
        fields["path"] = book.publish(lesson, trial.moves, &incumbent).string();
        log("book_generation_finished", fields, false);
    } else {
        if (learner.trials() > 0) {
            fields["reason"] = "No tested candidate qualified for play";
        } else if (learner.comparisons() == 0) {
            fields["reason"] = "No played-move comparisons were started";
        } else if (learner.completed_comparisons() == 0) {
            fields["reason"] = "No played-move comparison completed";
        } else {
            fields["reason"] = "Completed comparisons found no better move";
        }
        log("book_generation_skipped", fields, false);
    }
}

class TableAger {
    std::mutex mutex;
    std::condition_variable wake;
    size_t pending = 0;
    bool stopping = false, held = false, aging = false;
    bool previous_auto_reset;
    std::thread worker;
public:
    explicit TableAger(bool show_log, Event log = {}) : previous_auto_reset(transposition_table_auto_reset_importance) {
        // FlipSight ages once per completed match instead of at the occupancy threshold.
        transposition_table_auto_reset_importance = false;
        try {
            worker = std::thread([this, show_log, log] {
                while (true) {
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        wake.wait(lock, [&] { return stopping || (pending && !held); });
                        if (!pending) return;
                        --pending;
                        aging = true;
                    }
                    auto started = now_ms();
                    transposition_table.reset_importance_concurrent();
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        aging = false;
                    }
                    wake.notify_all();
                    if (log) log("table_aged", {{"elapsed_ms", now_ms() - started}}, false);
                    else if (show_log) std::cerr << "[FlipSight] transposition table aged after match completion\n";
                }
            });
        } catch (...) { transposition_table_auto_reset_importance = previous_auto_reset; throw; }
    }
    void enqueue() {
        { std::lock_guard<std::mutex> lock(mutex); ++pending; }
        wake.notify_all();
    }
    void hold(bool value) {
        std::unique_lock<std::mutex> lock(mutex);
        held = value;
        if (held) wake.wait(lock, [&] { return !aging; });
        else wake.notify_all();
    }
    ~TableAger() {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        wake.notify_all();
        worker.join();
        transposition_table_auto_reset_importance = previous_auto_reset;
    }
};

inline int run(Options* options, const Event& log, const std::filesystem::path& request_file) {
    if (options->flipsight_no_stream) {
        log("unsupported_option", {{"reason", "-flipsightnostream is unavailable: API v2 requires bot-stream"}}, true);
        return 1;
    }
    Endpoint endpoint(options->flipsight_api);
    // Validate the credential before starting workers or marking the bot online.
    HttpTransport validate(options->flipsight_api, options->flipsight_token);
    interrupted = 0;
    auto old_int = std::signal(SIGINT, interrupt);
    auto old_term = std::signal(SIGTERM, interrupt);
    DisconnectInput disconnect(request_file, log);
    RequestGate gate(options->flipsight_fixed_level && options->level <= 10);
    std::mutex transport_mutex;
    std::vector<std::unique_ptr<HttpTransport>> transports;
    auto call = [&](const Json& body, std::atomic_bool& cancel) {
        std::unique_ptr<HttpTransport> transport;
        {
            std::lock_guard<std::mutex> lock(transport_mutex);
            if (!transports.empty()) { transport = std::move(transports.back()); transports.pop_back(); }
        }
        if (!transport) transport = std::make_unique<HttpTransport>(options->flipsight_api, options->flipsight_token);
        Json fields = {{"action", body.at("action")}};
        for (const auto* key : {"match_id", "leg", "revision", "move", "eval"}) if (body.contains(key)) fields[key] = body[key];
        log("api_request", fields, false);
        auto started = now_ms();
        auto reply = request(*transport, gate, body, cancel);
        fields["http_status"] = reply.status; fields["elapsed_ms"] = now_ms() - started;
        fields["gate_wait_ms"] = reply.started ? std::max<Millis>(0, reply.started - started) : 0;
        fields["http_ms"] = reply.received - reply.started;
        fields["code"] = reply.error; fields["cancelled"] = cancel.load(); fields["retry_after_ms"] = reply.retry_after;
        log(reply.ok() ? "api_response" : "api_failed", fields, !reply.ok() && !cancel);
        {
            std::lock_guard<std::mutex> lock(transport_mutex);
            transports.push_back(std::move(transport));
        }
        return reply;
    };
    TableAger ager(options->show_log, log);
    FlipSightBook book(options->flipsight_book_dir, options->show_log);
    Controller controller(options->flipsight_threads, options->flipsight_fixed_level ? options->level : -1,
        !options->flipsight_no_ponder,
        [&](const Leg& leg, bool ponder, int id, bool* searching, Millis budget, Millis stop) {
            return engine_search(leg, ponder, id, searching, budget, stop, *options, &book);
        }, call, [](int id, int helpers) {
            if (thread_pool.get_max_thread_size(id) != helpers) thread_pool.set_max_thread_size(id, helpers);
        }, [&](int total_threads) {
            thread_pool.grow(total_threads - 1);
            log("threads_allocated", {{"threads", total_threads}}, false);
        }, [&] { ager.enqueue(); }, log);
    Json environment = {{"engine", std::string(EGAROUCID_NAME) + " " + EGAROUCID_VERSION},
        {"engine_threads", options->flipsight_threads},
#ifdef _WIN32
        {"os", "Windows"}
#elif __APPLE__
        {"os", "Darwin"}
#else
        {"os", "Linux"}
#endif
    };
    environment["practice"] = false;
    environment["ponder"] = !options->flipsight_no_ponder;
#if USE_CHANGEABLE_HASH_LEVEL
    auto hash_level = options->hash_level;
#else
    auto hash_level = DEFAULT_HASH_LEVEL;
#endif
    environment["hash_mb"] = ((hash_sizes[hash_level] + TRANSPOSITION_TABLE_N_LOOP - 1) * sizeof(Hash_node) + 1048575) / 1048576;
    auto stream = [&](std::atomic_bool& stop, const std::function<void(const Json&)>& consume, const std::atomic_bool& reconnect) {
        HttpTransport transport(options->flipsight_api, options->flipsight_token);
        return transport.stream(stop, consume, &reconnect);
    };
    Json configuration = {{"reported_threads", options->flipsight_threads}, {"search_threads", options->n_threads},
        {"level", options->flipsight_fixed_level ? options->level : -1}, {"ponder", !options->flipsight_no_ponder}};
#if USE_CHANGEABLE_HASH_LEVEL
    configuration["hash_level"] = options->hash_level;
#endif
    log("ready", configuration, false);
    Learn learn, archive;
    if (!options->flipsight_no_new_book) {
        learn = [&](const FinishedMatch& loss) { generate_book(book, loss, log); };
        archive = [&](const FinishedMatch& match) {
            auto lesson = book_lesson(match);
            if (!lesson.lines.empty()) BookArchive(book, lesson.start).add(lesson);
        };
    }
    int result = run_session(controller, call, stream, environment, log, [] { return interrupted != 0; }, {}, learn, archive,
        [&](bool held) { ager.hold(held); }, &disconnect.flag());
    std::signal(SIGINT, old_int);
    std::signal(SIGTERM, old_term);
    return result;
}
} // namespace flipsight

inline int flipsight_client(Options* options) {
    try {
        auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        // Bots started together (start_all_levels.bat) can start in the same millisecond; the process ID keeps their
        // default log files apart.
#ifdef _WIN32
        auto process = static_cast<unsigned long>(GetCurrentProcessId());
#else
        auto process = static_cast<unsigned long>(getpid());
#endif
        auto path = options->flipsight_log_file.empty() ?
            std::filesystem::path(options->flipsight_log_dir) /
                ("flipsight_" + std::to_string(stamp) + "_" + std::to_string(process) + ".jsonl") :
            std::filesystem::path(options->flipsight_log_file);
        path = std::filesystem::absolute(path);
        auto request = path;
        request += ".fsdisconnect." + std::to_string(process) + ".request";
        flipsight::SessionLog session(path, options->flipsight_token);
        flipsight::Event log = [&](const std::string& event, flipsight::Json fields, bool error) { session.write(event, std::move(fields), error); };
        log("session_started", {{"log_file", path.string()}, {"disconnect_request_file", request.string()}}, false);
        try { return flipsight::run(options, log, request); }
        catch (...) { log("startup_failed", {{"reason", "Invalid connection settings or HTTPS initialization failed"}}, true); return 1; }
    } catch (...) { std::cerr << "[FlipSight] Cannot initialize session logging; check the log directory.\n"; return 1; }
}
