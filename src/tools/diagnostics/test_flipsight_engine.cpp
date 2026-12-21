// Issue #667: verify the actual console engine adapter without connecting to FlipSight.
#define main egaroucid_console_main
#include "../../Egaroucid_for_Console.cpp"
#undef main
#include <cassert>

#ifndef NO_BOOK
int exact_test_score(Board board) {
    auto legal = board.get_legal();
    if (!legal) {
        if (board.is_end()) return board.count_player() - board.count_opponent();
        return -exact_test_score(flipsight::book_after(board, HW2));
    }
    int value = -SCORE_MAX;
    while (legal) {
        int move = std::countr_zero(legal);
        legal &= legal - 1;
        value = std::max(value, -exact_test_score(flipsight::book_after(board, move)));
    }
    return value;
}

std::optional<Search_result> exact_test_search(const Board& board, uint64_t legal, int depth, flipsight::Millis) {
    Search_result result;
    while (legal) {
        int move = std::countr_zero(legal);
        legal &= legal - 1;
        int value = -exact_test_score(flipsight::book_after(board, move));
        if (!is_valid_policy(result.policy) || value > result.value) {
            result.policy = move;
            result.value = value;
        }
    }
    result.depth = std::min(depth, HW2 - board.n_discs());
    return result;
}

void check_loss_learning() {
    using namespace flipsight;
    // Five empties, White to move. a2 loses by 10, while b5 holds the loss to 2.
    const std::string start = "-XXXXXXX-XXOXXXXOOXOXXXX-OOXOOXXO-XOXXOXOXOOOOOOO-OOOOOOOOOOOOOO O";
    FinishedMatch match{{{"id", -123}, {"state", Json::object()}},
        {{"result", "loss"}, {"legs", {{{"my_color", "W"}, {"squares", {8, 0, 33, 49, -1, 24}},
            {"colors", "WBWBWB"}, {"result_discs", {37, 27}}}}}}, 1, start, {}, true};
    const auto lesson = book_lesson(match);
    if (lesson.lines.size() != 1 || lesson.lines[0].black_score != 10 || lesson.lines[0].moves.size() != 6)
        throw std::runtime_error("FlipSight did not replay the full loss, including the pass");
    const auto dir = std::filesystem::current_path() / ("flipsight_learning_" + std::to_string(now_ms()));
    FlipSightBook book(dir.string(), false);
    BookArchive archive(book, lesson.start);
    archive.add(lesson);
    const auto data = archive.add(lesson);
    if (data.at("records").size() != 1) throw std::runtime_error("Repeated final event duplicated a training record");
    const BookSearch search = exact_test_search;
    const std::function<bool()> stopping = [] { return false; };
    BookLearner learner(lesson, search, stopping);
    learner.load(data);
    auto deadline = now_ms() + 3000;
    learner.seed(deadline);
    learner.deepen(deadline);
    const auto replacements = learner.compare(deadline);
    Contest_book incumbent;
    Json totals;
    auto root = opening_position(start).board;
    Search_result played;
    played.policy = 63 - 8; played.value = -10;
    incumbent.set_search_result(root, played);
    Board unrelated; unrelated.reset();
    Search_result other_move;
    other_move.policy = std::countr_zero(unrelated.get_legal()); other_move.value = 0;
    incumbent.set_search_result(unrelated, other_move);
    if (learner.verify(incumbent, replacements, deadline, totals) != BookVerification::loss ||
            totals.at("record") != Json::array({-10, -2}))
        throw std::runtime_error("An improved score that still loses must stay out of the playing book");
    archive.add_analysis(learner.observations());
    if (archive.add(lesson).at("analysis").empty())
        throw std::runtime_error("FlipSight did not retain explored deviations");
    auto question = book.save_question(lesson, replacements, incumbent);
    if (question.parent_path() != dir / "question" || !question.filename().string().ends_with("_question.egcb") ||
            book.load(lesson.start).is_loaded() || FlipSightBook(question.parent_path().string(), false).load(lesson.start).is_loaded())
        throw std::runtime_error("FlipSight must keep question books out of automatic lookup");
    book.publish(lesson, {{root, played}, {unrelated, other_move}});
    auto another = book.save_question(lesson, replacements, incumbent);
    Contest_book review;
    Search_result revised;
    if (another == question || !review.init(question.string(), false) ||
            !review.get_search_result(root, &revised) || revised.policy != 63 - 33 || revised.value != -2 ||
            !review.get_search_result(unrelated, &revised) || revised.policy != other_move.policy ||
            !book.load(lesson.start).get_search_result(root, &revised) || revised.policy != played.policy)
        throw std::runtime_error("Question storage must retain the whole candidate and preserve the playing book");
    std::filesystem::remove(question);
    std::filesystem::remove(another);
    std::filesystem::remove(question.parent_path());
    for (const auto& file : std::filesystem::directory_iterator(dir)) std::filesystem::remove(file.path());
    std::filesystem::remove(dir);
}

void check_nonlosing_replays() {
    using namespace flipsight;
    struct Example {
        const char* start;
        History recorded;
        int black_score, new_square, new_score;
    };
    const Example examples[] = {
        {"O-OOOOOOOOOOOOO-OOXOXOXXOOOXXOXXOOXXXXXOOOXXXXO-OXOOXOX-XXXXXX-X O",
            {{2,55},{1,47},{2,15},{1,62},{2,-1},{1,1}}, 16, 62, 0},
        {"XXXXOOO-XXXOOOXXXXOOXXXXXOOOXXXOXOOOOOOOXXXXXXOO-X-XOOOO--XOOOOO O",
            {{2,57},{1,7},{2,50},{1,48},{2,-1},{1,56}}, 6, 7, 16}
    };
    const BookSearch search = exact_test_search;
    const std::function<bool()> stopping = [] { return false; };
    for (const auto& example : examples) {
        BookLesson lesson{example.start, {}, {{example.recorded, 2, example.black_score}}, 1, 1};
        BookLearner learner(lesson, search, stopping);
        auto root = opening_position(lesson.start).board;
        Search_result result;
        result.policy = 63 - example.recorded.front().second; result.value = -example.black_score;
        Contest_book incumbent;
        incumbent.set_search_result(root, result);
        result.policy = 63 - example.new_square; result.value = example.new_score;
        Json totals;
        if (learner.verify(incumbent, {{root, result}}, now_ms() + 1000, totals) != BookVerification::approved ||
                totals.at("record") != Json::array({-example.black_score, example.new_score}) ||
                totals.at("search")[1] != example.new_score)
            throw std::runtime_error("FlipSight must approve a loss converted to a draw or win");
    }
}

void check_learning_continues_after_incomplete_searches() {
    using namespace flipsight;
    const std::string start = "OOOOOOO-OOOOXXX-OOOXOXOOOOXXXXOOOOOOOXOOXOOX-OOOX-XOOOOO-X-OO--- O";
    const History moves{{2, 49}, {1, 62}, {2, 63}, {1, 58}, {2, 7}, {1, 15}, {2, 44}, {1, 61}, {2, 56}};
    BookLesson lesson{start, {}, {{moves, 2, {}}}, 1, 1};
    std::unordered_map<Board, int, Contest_book_hash> played;
    for (const auto& ply : replay_line(start, moves).moves) played.emplace(ply.board, ply.policy);
    int expansion_searches = 0, comparison_searches = 0;
    const BookSearch search = [&](const Board& board, uint64_t legal, int depth, Millis) -> std::optional<Search_result> {
        if (depth == 19 && ++expansion_searches == 1) return {};
        if (depth == 22 && ++comparison_searches <= 2) return {};
        Search_result result;
        result.policy = std::countr_zero(legal);
        auto previous = played.find(board);
        result.value = previous != played.end() && previous->second == result.policy ? -8 : 2;
        result.depth = std::min(depth, HW2 - board.n_discs());
        return result;
    };
    const std::function<bool()> stopping = [] { return false; };
    BookLearner learner(lesson, search, stopping);
    learner.load({{"records", Json::object()}, {"analysis", Json::object()}});
    auto deadline = now_ms() + 1000;
    learner.deepen(deadline);
    if (expansion_searches < 2) throw std::runtime_error("One unfinished branch stopped all book expansion");
    if (learner.compare(deadline).empty() || learner.comparisons() <= 2 || learner.completed_comparisons() == 0 ||
            learner.incomplete_searches() != 3)
        throw std::runtime_error("Unfinished comparisons exhausted the book's improvement quota");
}

void check_learning_continues_after_a_losing_candidate() {
    using namespace flipsight;
    const std::string start = "O-OOOOOOOOOOOOO-OOXOXOXXOOOXXOXXOOXXXXXOOOXXXXO-OXOOXOX-XXXXXX-X O";
    const History moves{{2, 55}, {1, 47}, {2, 15}, {1, 62}, {2, -1}, {1, 1}};
    BookLesson lesson{start, {}, {{moves, 2, 16}}, 1, 1};
    auto root = opening_position(start).board;
    const int losing_alternative = 63 - 15, drawing_alternative = 63 - 62;
    bool first_alternative = true;
    const BookSearch search = [&](const Board& board, uint64_t legal, int depth, Millis limit) {
        if (first_alternative && depth == 22 && board == root &&
                (legal & (1ULL << losing_alternative)) && (legal & (1ULL << drawing_alternative))) {
            first_alternative = false;
            return exact_test_search(board, 1ULL << losing_alternative, depth, limit);
        }
        return exact_test_search(board, legal, depth, limit);
    };
    const std::function<bool()> stopping = [] { return false; };
    BookLearner learner(lesson, search, stopping);
    learner.load({{"records", Json::object()}, {"analysis", Json::object()}});
    Contest_book incumbent;
    Search_result original;
    original.policy = 63 - 55; original.value = -16;
    incumbent.set_search_result(root, original);
    std::vector<BookVerification> checked;
    auto selection = learner.improve(incumbent, now_ms() + 3000, [&](const BookTrial& trial) {
        checked.push_back(trial.verdict);
    });
    if (first_alternative || checked.size() < 2 || checked.front() != BookVerification::loss ||
            selection.verdict != BookVerification::approved || selection.totals.at("record") != Json::array({-16, 0}))
        throw std::runtime_error("A losing candidate ended learning before the drawing alternative could be tried");
}
#endif

int main(int argc, char** argv) {
    const bool book_only = argc == 3 && std::string(argv[2]) == "--book-only";
    if (argc != 2 && !book_only) {
        std::cerr << "Usage: test_flipsight_engine <directory-containing-resources> [--book-only]\n"; return 1;
    }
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
#ifndef NO_BOOK
    if (options.flipsight_book_dir != binary_path + "resources/cbook" || options.flipsight_no_book || options.flipsight_no_new_book)
        throw std::runtime_error("FlipSight books must be enabled in resources/cbook by default");
    arguments.insert(arguments.end(), {"-fsnobook", "-fsnonewbook", "-fsbookdir", "custom book directory"});
    raw.clear();
    for (auto& text : arguments) raw.push_back(text.data());
    const auto disabled = get_options(get_commandline_options(static_cast<int>(raw.size()), raw.data()), binary_path);
    if (!disabled.flipsight_no_book || !disabled.flipsight_no_new_book || disabled.flipsight_book_dir != "custom book directory")
        throw std::runtime_error("FlipSight book overrides must be parsed independently");
#else
    if (book_only) throw std::runtime_error("Book tests require a build with book support");
    if (!options.nobook || options.contest_book) throw std::runtime_error("NO_BOOK must disable both books");
#endif
    init_console(options, binary_path);
#ifndef NO_BOOK
    if (book_only) {
        check_loss_learning();
        check_nonlosing_replays();
        check_learning_continues_after_incomplete_searches();
        check_learning_continues_after_a_losing_candidate();
        std::cout << "PASS: FlipSight loss learning, replay acceptance, question books and multi-candidate recovery\n";
        return 0;
    }
#endif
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
#ifndef NO_BOOK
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

        flipsight::BookLesson lesson{opening.text(), {}, {}, 2, 2};
        Search_result unrelated;
        unrelated.policy = first.policy;
        unrelated.value = -64;
        if (book.publish(lesson, {{board, unrelated}}) != path)
            throw std::runtime_error("generation did not update the existing book path");
        Contest_book reloaded;
        Search_result stored;
        const bool published = reloaded.init(path.string(), false) && reloaded.size() == 2 &&
            reloaded.get_search_result(board, &stored) && stored.value == -64;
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
    check_loss_learning();
    check_nonlosing_replays();
    check_learning_continues_after_incomplete_searches();
    check_learning_continues_after_a_losing_candidate();
#endif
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
