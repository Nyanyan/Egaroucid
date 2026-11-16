// Issue #667: verify the actual console engine adapter without connecting to FlipSight.
#define main egaroucid_console_main
#include "../../Egaroucid_for_Console.cpp"
#undef main
#include <cassert>

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "Usage: test_flipsight_engine <directory-containing-resources>\n"; return 1; }
    std::string binary_path = std::filesystem::absolute(argv[1]).string() + "/";
    if (!std::filesystem::exists(binary_path + "resources/eval.egev2") ||
            !std::filesystem::exists(binary_path + "resources/eval_move_ordering_end.egev"))
        throw std::runtime_error("Native engine test requires the console evaluation files in bin/resources");
    std::vector<std::string> arguments = {"test", "-flipsight", "offline-test-token", "-level", "3",
        "-fsthread", "2", "-thread", "9", "-hash", "20", "-nobook"};
    std::vector<char*> raw;
    for (auto& text : arguments) raw.push_back(text.data());
    auto options = get_options(get_commandline_options(static_cast<int>(raw.size()), raw.data()), binary_path);
    if (options.flipsight_threads != 2 || options.n_threads != 4)
        throw std::runtime_error("-fsthread must control FlipSight startup independently of -thread");
    init_console(options, binary_path);
    if (thread_pool.size() != 3) throw std::runtime_error("FlipSight must start with 2M search threads");
    thread_pool.set_max_thread_size(0, 2);
    std::promise<void> started_work, release_work;
    auto release = release_work.get_future().share();
    bool pushed = false;
    auto running_work = thread_pool.push(0, &pushed, [&] { started_work.set_value(); release.wait(); });
    if (!pushed) throw std::runtime_error("Could not start worker before pool growth");
    started_work.get_future().wait();
    thread_pool.grow(7);
    bool preserved = thread_pool.size() == 7 && thread_pool.get_max_thread_size(0) == 2 &&
        thread_pool.get_n_using_thread(0) == 1 &&
        running_work.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready;
    bool second_pushed = false;
    auto additional_work = thread_pool.push(0, &second_pushed, [] { return 42; });
    release_work.set_value();
    running_work.get();
    if (!preserved || !second_pushed || additional_work.get() != 42)
        throw std::runtime_error("Growing the pool must preserve running tasks and thread-ID accounting");
    Board board; board.reset();
    flipsight::Leg leg;
    leg.match_id = 123; leg.color = leg.turn = 1; leg.running = true;
    leg.black = board.player; leg.white = board.opponent; leg.legal = board.get_legal();
    leg.deadline = flipsight::now_ms() + 60000;
    for (int id = 0; id < 2; ++id) thread_pool.set_max_thread_size(id, 1);
    bool searching[2] = {true, true};
    auto a = std::async(std::launch::async, [&] { return flipsight::engine_search(leg, false, 0, &searching[0], 1000, options); });
    auto b = std::async(std::launch::async, [&] { return flipsight::engine_search(leg, false, 1, &searching[1], 1000, options); });
    auto first = a.get(), second = b.get();
    if (first.depth != 3 || second.depth != 3 || !(leg.legal & (1ULL << first.policy)) ||
            !(leg.legal & (1ULL << second.policy))) throw std::runtime_error("fixed-level concurrent engine search failed");
    transposition_table.init();
    options.level = 10;
    auto level10_start = flipsight::now_ms();
    auto level10 = flipsight::engine_search(leg, false, 0, &searching[0], 3000, options);
    if (level10.depth != 10 || !(leg.legal & (1ULL << level10.policy))) throw std::runtime_error("level 10 search did not finish normally");
    std::cout << "Level 10 initial-position search: " << flipsight::now_ms() - level10_start << " ms\n";
    options.level = 60;
    auto started = flipsight::now_ms();
    auto timed = flipsight::engine_search(leg, false, 0, &searching[0], 10, options);
    if (!(leg.legal & (1ULL << timed.policy)) || flipsight::now_ms() - started > 3000)
        throw std::runtime_error("fixed level did not honor the available time");
    options.flipsight_fixed_level = false;
    searching[0] = true;
    auto automatic = flipsight::engine_search(leg, false, 0, &searching[0], 30, options);
    if (!(leg.legal & (1ULL << automatic.policy))) throw std::runtime_error("game-clock search failed");
    options.flipsight_fixed_level = true; options.level = 0;
    searching[0] = true;
    auto random = flipsight::engine_search(leg, false, 0, &searching[0], 100, options);
    if (!(leg.legal & (1ULL << random.policy))) throw std::runtime_error("level zero failed");
    Hash_node sample;
    sample.init();
    auto node = &sample;
    node->lock.lock();
    node->board = board;
    node->data.reg_new_data(5, MPC_100_LEVEL, -SCORE_MAX, SCORE_MAX, 7, first.policy);
    std::promise<void> aging_started;
    auto aging = std::async(std::launch::async, [&] {
        aging_started.set_value(); age_transposition_nodes(node, 1);
    });
    aging_started.get_future().wait();
    bool respected_lock = aging.wait_for(std::chrono::milliseconds(30)) != std::future_status::ready;
    node->lock.unlock();
    aging.get();
    int lower = -SCORE_MAX, upper = SCORE_MAX;
    uint_fast8_t moves[N_TRANSPOSITION_MOVES];
    node->data.get_bounds(&lower, &upper); node->data.get_moves(moves);
    if (!respected_lock || node->data.get_importance() != 0 || node->data.get_depth() != 5 ||
            lower != 7 || upper != 7 || moves[0] != first.policy || !(node->board == board))
        throw std::runtime_error("Concurrent aging must respect node locks and preserve cached search data");
    transposition_table.init();
    Search cached(&board, MPC_100_LEVEL, false, false);
    transposition_table.reg(&cached, 0, 5, -SCORE_MAX, SCORE_MAX, 7, first.policy, 1);
    transposition_table.reset_importance_concurrent();
    lower = -SCORE_MAX; upper = SCORE_MAX;
    transposition_table.get(&cached, 0, 5, &lower, &upper, moves);
    if (lower != 7 || upper != 7 || moves[0] != first.policy)
        throw std::runtime_error("Aging must retain transposition-table bounds and moves");
    bool previous_reset = transposition_table_auto_reset_importance;
    {
        flipsight::TableAger ager(false);
        if (transposition_table_auto_reset_importance) throw std::runtime_error("FlipSight must age at match completion");
        searching[0] = true;
        auto ponder = std::async(std::launch::async, [&] { return flipsight::engine_search(leg, true, 0, &searching[0], 1000, options); });
        ager.enqueue();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        searching[0] = false;
        if (ponder.wait_for(std::chrono::seconds(3)) != std::future_status::ready) throw std::runtime_error("ponder did not stop");
        ponder.get();
    }
    if (transposition_table_auto_reset_importance != previous_reset) throw std::runtime_error("Aging policy not restored after client shutdown");
    std::cout << "PASS: native fixed-level, simultaneous roots, time cap, game-clock search, level zero, ponder cancellation\n";
}
