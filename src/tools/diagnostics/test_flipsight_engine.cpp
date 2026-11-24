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
    if (options.flipsight_book_dir != binary_path + "resources/cbook" || options.flipsight_no_book || options.flipsight_no_new_book)
        throw std::runtime_error("FlipSight books must be enabled in resources/cbook by default");
    arguments.insert(arguments.end(), {"-fsnobook", "-fsnonewbook", "-fsbookdir", "custom book directory"});
    raw.clear();
    for (auto& text : arguments) raw.push_back(text.data());
    const auto disabled = get_options(get_commandline_options(static_cast<int>(raw.size()), raw.data()), binary_path);
    if (!disabled.flipsight_no_book || !disabled.flipsight_no_new_book || disabled.flipsight_book_dir != "custom book directory")
        throw std::runtime_error("FlipSight book overrides must be parsed independently");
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
    auto a = std::async(std::launch::async, [&] { return flipsight::engine_search(leg, false, 0, &searching[0], 1000, 1000, options); });
    auto b = std::async(std::launch::async, [&] { return flipsight::engine_search(leg, false, 1, &searching[1], 1000, 1000, options); });
    auto first = a.get(), second = b.get();
    if (first.depth != 3 || second.depth != 3 || !(leg.legal & (1ULL << first.policy)) ||
            !(leg.legal & (1ULL << second.policy))) throw std::runtime_error("fixed-level concurrent engine search failed");
    {
        // Simulate a reconnect after the first move from a nonstandard opening.
        flipsight::BookPosition opening;
        flipsight::History history{{1, 19}, {2, 18}};
        for (auto [color, square] : history)
            if (!opening.play(color, square)) throw std::runtime_error("invalid test opening");
        auto later = opening;
        int move = std::countr_zero(later.board.get_legal());
        if (!later.play(1, 63 - move)) throw std::runtime_error("invalid test match move");
        int policy = std::countr_zero(later.board.get_legal());
        auto random_leg = leg;
        random_leg.turn = 2;
        random_leg.black = later.board.opponent;
        random_leg.white = later.board.player;
        random_leg.legal = later.board.get_legal();
        random_leg.opening = history;
        random_leg.start_empties = 58;
        auto dir = std::filesystem::current_path() / ("flipsight_book_" + std::to_string(flipsight::now_ms()));
        std::filesystem::create_directory(dir);
        auto path = contest_book_path_for_start(dir.string(), opening.text());
        std::ofstream(path) << "# contest_book_v1\n" << later.text() << " 12 " << idx_to_coord(policy) << ":12\n";
        flipsight::FlipSightBook book(dir.string(), false);
        auto selected = flipsight::engine_search(random_leg, false, 0, &searching[0], 1000, 1000, options, &book);
        options.flipsight_no_book = true;
        auto disabled = flipsight::engine_search(random_leg, false, 0, &searching[0], 1000, 1000, options, &book);
        options.flipsight_no_book = false;
        if (selected.depth != SEARCH_BOOK || selected.policy != policy || !selected.has_value || selected.value != 12 ||
                disabled.depth == SEARCH_BOOK) throw std::runtime_error("FlipSight contest book lookup or -fsnobook failed");

        // The final stream event carries a game record with separate opening and leg histories.
        using flipsight::Json;
        flipsight::LostMatch loss{{{"id", 123}, {"state", Json::object()}},
            {{"opening_squares", {19, 18}}, {"opening_colors", "BW"}, {"legs", {
                {{"my_color", "B"}, {"squares", {63 - move}}, {"colors", "B"}},
                {{"my_color", "W"}, {"squares", {63 - move}}, {"colors", "B"}}
            }}}, 0, {}, {}};
        const auto lesson = flipsight::book_lesson(loss);
        if (lesson.start != opening.text() || lesson.positions.size() != 2 || !(lesson.positions[0] == opening.board) ||
                !(lesson.positions[1] == later.board)) throw std::runtime_error("could not replay FlipSight's final record");
        // Keep a separate existing entry through two publications and read the result through Contest_book.
        Search_result unrelated;
        unrelated.policy = first.policy;
        unrelated.value = -64;
        if (book.publish(lesson, {{board, unrelated}}) != path)
            throw std::runtime_error("generation did not update the existing book path");
        bool generated = false;
        flipsight::generate_book(book, loss, options, [&](const std::string& event, Json fields, bool) {
            if (event == "book_generation_finished") generated = fields["positions"] == 2;
        });
        Contest_book reloaded;
        Search_result stored;
        const bool published = generated && reloaded.init(path.string(), false) && reloaded.size() == 3 &&
            reloaded.get_search_result(board, &stored) && stored.value == -64 &&
            reloaded.get_search_result(opening.board, &stored);
        auto updated = flipsight::engine_search(random_leg, false, 0, &searching[0], 1000, 1000, options, &book);
        std::filesystem::remove(path);
        const auto new_path = book.publish(lesson, {{board, unrelated}});
        std::string representative;
        const bool named_for_start = contest_book_representative_start(lesson.start, &representative) &&
            new_path.filename().string() == contest_book_sanitize_name(representative) + CONTEST_BOOK_EXTENSION;
        bool valid_headers;
        {
            std::ifstream input(new_path);
            std::string type, initial, seen, used, cutoff;
            std::getline(input, type); std::getline(input, initial); std::getline(input, seen);
            std::getline(input, used); std::getline(input, cutoff);
            valid_headers = type == "# contest_book_v1" && initial == "# initial " + representative &&
                seen == "# records_seen 2" && used == "# records_used 2" && cutoff == "# cut_empty 59";
        }
        std::filesystem::remove(new_path);
        std::filesystem::remove(dir / ".flipsight.lock");
        std::filesystem::remove(dir);
        if (!published || !named_for_start || !valid_headers || updated.depth != SEARCH_BOOK ||
                !reloaded.get_search_result(later.board, &stored) ||
                updated.policy != stored.policy || updated.value != stored.value)
            throw std::runtime_error("generated book did not reload or preserve existing entries");
    }
    transposition_table.init();
    options.level = 10;
    auto level10_start = flipsight::now_ms();
    auto level10 = flipsight::engine_search(leg, false, 0, &searching[0], 3000, 3000, options);
    if (level10.depth != 10 || !(leg.legal & (1ULL << level10.policy))) throw std::runtime_error("level 10 search did not finish normally");
    std::cout << "Level 10 initial-position search: " << flipsight::now_ms() - level10_start << " ms\n";
    options.level = 60;
    auto started = flipsight::now_ms();
    auto timed = flipsight::engine_search(leg, false, 0, &searching[0], 10, 10, options);
    if (!(leg.legal & (1ULL << timed.policy)) || flipsight::now_ms() - started > 3000)
        throw std::runtime_error("fixed level did not honor the available time");
    options.flipsight_fixed_level = false;
    searching[0] = true;
    auto automatic = flipsight::engine_search(leg, false, 0, &searching[0], 30, 30, options);
    if (!(leg.legal & (1ULL << automatic.policy))) throw std::runtime_error("game-clock search failed");
#if IS_GGS_TOURNAMENT
    {
        // FlipSight legs start after an 8-move opening (52 empties). The first-move share of the GGS time
        // allocation (14% of the clock) must follow the leg's start, not the GGS s8r14 start (50 empties).
        Board opening; opening.reset();
        for (int i = 0; i < 8; ++i) {
            uint64_t legal = opening.get_legal(); int policy = 0;
            while (!(legal & (1ULL << policy))) ++policy;
            Flip flip; calc_flip(&flip, &opening, policy); opening.move_board(&flip);
        }
        uint64_t leg_start = calc_time_limit_ply(opening, 55000, false, 52);
        uint64_t ggs_start = calc_time_limit_ply(opening, 55000, false);
        std::cout << "52-empty first move with 55 s: " << leg_start << " ms (leg start 52), " << ggs_start << " ms (GGS start 50)\n";
        if (!(leg_start > ggs_start && leg_start > 3000)) throw std::runtime_error("first-move share must follow the leg start");
    }
#endif
    // A 60-second game clock with a 200 ms stop (the server's first-move limit): the time allocation may plan
    // seconds, but the search must end at the stop.
    transposition_table.init();
    searching[0] = true;
    auto stop_started = flipsight::now_ms();
    auto stopped = flipsight::engine_search(leg, false, 0, &searching[0], 60000, 200, options);
    if (!(leg.legal & (1ULL << stopped.policy)) || flipsight::now_ms() - stop_started > 2000)
        throw std::runtime_error("game-clock search did not honor the stop");
    options.flipsight_fixed_level = true; options.level = 0;
    searching[0] = true;
    auto random = flipsight::engine_search(leg, false, 0, &searching[0], 100, 100, options);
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
        auto ponder = std::async(std::launch::async, [&] { return flipsight::engine_search(leg, true, 0, &searching[0], 1000, 1000, options); });
        ager.enqueue();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        searching[0] = false;
        if (ponder.wait_for(std::chrono::seconds(3)) != std::future_status::ready) throw std::runtime_error("ponder did not stop");
        ponder.get();
    }
    if (transposition_table_auto_reset_importance != previous_reset) throw std::runtime_error("Aging policy not restored after client shutdown");
    std::cout << "PASS: native fixed-level, simultaneous roots, time cap, game-clock search, level zero, ponder cancellation\n";
}
