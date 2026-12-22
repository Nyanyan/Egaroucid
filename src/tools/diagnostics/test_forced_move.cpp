// Offline regression for ordinary play and live matches in the same executable.
// Build like the console, optionally with INCLUDE_GGS and/or INCLUDE_FLIPSIGHT.
#include <filesystem>
#define main egaroucid_console_main
#include "../../Egaroucid_for_Console.cpp"
#undef main

void check_forced_move_search(Options options) {
    // After 54.a2, Black has only g7. The final score is 31-33.
    Board board("XXXXXXXXOOOXOOOXOOXOOXOXOXOOXXOXXXXXXXOXXXXXOOXX--XXOO-X--XXXXX- X");
    const auto normal = ai(board, 21, false, 0, false, false);
    if (idx_to_coord(normal.policy) != "g7" || normal.value != -2 ||
            !ai_search_result_has_exact_value(board.n_discs(), normal))
        throw std::runtime_error("Ordinary self-play must search the forced g7 even in a bot build");

    Board_info position{board, BLACK, {board}, {BLACK}, 0};
    State state;
    const auto console = go_noprint(&position, &options, &state);
    if (console.policy != normal.policy || console.value != normal.value ||
            !ai_search_result_has_exact_value(board.n_discs(), console))
        throw std::runtime_error("The console go command must also search the forced move");

    // After g7 h8, Black must pass. Search White's replies and report Black's score.
    Board pass("XXXXXXXXOOOXOOOXOOXOOXOXOXOOXXOXXXXXOXOXXXXXOOXX--XXXXOX--XXXXXO X");
    const auto passed = ai(pass, 21, false, 0, false, false);
    if (passed.policy != MOVE_PASS || passed.value != -2 ||
            !ai_search_result_has_exact_value(pass.n_discs(), passed))
        throw std::runtime_error("A pass must retain the searched score in ordinary play");

#if defined(INCLUDE_FLIPSIGHT) && EGAROUCID_SKIP_SINGLE_AND_PASS
    flipsight::Leg leg;
    leg.turn = leg.color = 1;
    leg.black = board.player;
    leg.white = board.opponent;
    leg.legal = board.get_legal();
    for (bool fixed : {true, false}) {
        options.flipsight_fixed_level = fixed;
        bool searching = true;
        const auto move = flipsight::engine_search(leg, false, 0, &searching, 3000, 3000, options);
        if (move.policy != normal.policy || move.depth != 0 || move.nodes != 0)
            throw std::runtime_error("FlipSight should play the forced g7 immediately");
    }
#endif
#if defined(INCLUDE_GGS) && EGAROUCID_SKIP_SINGLE_AND_PASS
    for (const auto& root : {board, pass}) {
        GGS_Board game;
        game.board = root;
        game.player_to_move = BLACK;
        bool searching = true;
        const auto move = ggs_search(game, &options, THREAD_ID_NONE, &searching, {}, {}, nullptr, nullptr);
        if (move.policy != (root == board ? normal.policy : MOVE_PASS) || move.depth != 0 || move.nodes != 0)
            throw std::runtime_error("GGS should play forced moves and passes immediately");
    }
#endif
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: test_forced_move <directory-containing-resources>\n";
        return 1;
    }
    const std::string path = std::filesystem::absolute(argv[1]).string() + "/";
    char name[] = "test", no_book[] = "-nobook", level[] = "-level", strength[] = "21";
    char threads[] = "-thread", count[] = "1";
    char* args[] = {name, no_book, level, strength, threads, count};
    auto options = get_options(get_commandline_options(std::size(args), args), path);
    init_console(options, path);
    check_forced_move_search(options);
    std::cout << "PASS: forced moves in ordinary play and enabled match clients\n";
}
