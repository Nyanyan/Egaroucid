/*
    Egaroucid Project

    @file command.hpp
        Commands for Egaroucid
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <iostream>
#include <filesystem>
#include <string>
#include <sstream>
#include <cctype>
#include <algorithm>
#include <limits>
#include "./../engine/engine_all.hpp"
#include "board_info.hpp"
#include "option.hpp"
#include "state.hpp"
#include "close.hpp"
#include "print.hpp"
#include "command_definition.hpp"
#include "advice.hpp"
#include "search_progress.hpp"

#define ANALYZE_MISTAKE_THRESHOLD 4

std::string get_command_line() {
    std::cerr << "> ";
    std::string cmd_line;
    if (!std::getline(std::cin, cmd_line)) { // end of input (pipe closed etc.): exit instead of looping forever
        return "exit";
    }
    return cmd_line;
}

void split_cmd_arg(std::string cmd_line, std::string *cmd, std::string *arg) {
    std::istringstream iss(cmd_line);
    iss >> *cmd;
    iss.get();
    std::getline(iss, *arg);
}

int get_command_id(std::string cmd) {
    for (int i = 0; i < N_COMMANDS; ++i) {
        if (std::find(command_data[i].names.begin(), command_data[i].names.end(), cmd) != command_data[i].names.end())
            return command_data[i].id;
    }
    return COMMAND_NOT_FOUND;
}

void allocate_time(Options *options, State *state) {
    if (options->time_allocated_seconds != TIME_NOT_ALLOCATED) {
        state->remaining_time_msec_black = 1000ULL * options->time_allocated_seconds;
        state->remaining_time_msec_white = 1000ULL * options->time_allocated_seconds;
    }
}

void clear_contest_book(State *state) {
    state->contest_book.clear();
    state->contest_book_start = "";
}

void load_contest_root_table(Options *options, State *state) {
    if (!options->contest_book || state->contest_root_table_attempted) {
        return;
    }
    state->contest_root_table_attempted = true;
    state->contest_root_table.init(options->contest_book_dir, options->show_log);
}

void load_contest_book_for_board(Board_info *board, Options *options, State *state) {
    clear_contest_book(state);
    if (!options->contest_book) {
        return;
    }
    load_contest_root_table(options, state);
    std::string initial_board = board->board.to_str(board->player);
    std::filesystem::path contest_book_path = contest_book_path_for_start(options->contest_book_dir, initial_board);
    if (state->contest_book.init(contest_book_path.string(), options->show_log)) {
        state->contest_book_start = initial_board;
    }
}

void update_time(int player, State *state, Options *options, uint64_t elapsed) {
    if (options->time_allocated_seconds != TIME_NOT_ALLOCATED) {
        uint64_t *remaining_time_msec;
        if (player == BLACK) {
            remaining_time_msec = &state->remaining_time_msec_black;
        } else {
            remaining_time_msec = &state->remaining_time_msec_white;
        }
        if (elapsed <= *remaining_time_msec) {
            *remaining_time_msec -= elapsed;
        } else {
            *remaining_time_msec = 0;
        }
    }
}

void init_board(Board_info *board, Options *options, State *state) {
    board->reset();
    clear_contest_book(state);
    allocate_time(options, state);
}

void new_board(Board_info *board, Options *options, State *state) {
    board->board = board->boards[0].copy();
    board->player = board->players[0];
    board->boards.clear();
    board->players.clear();
    board->boards.emplace_back(board->board);
    board->players.emplace_back(board->player);
    board->ply_vec = 0;
    allocate_time(options, state);
}

bool outside(int y, int x) {
    return y < 0 || HW <= y || x < 0 || HW <= x;
}

void play(Board_info *board, Options *options, std::string transcript) {
    if (transcript.length() % 2) {
        std::cerr << "[ERROR] invalid transcript length" << std::endl;
        return;
    }
    Board_info board_bak = board->copy();
    while (board->ply_vec < (int)board->boards.size() - 1) {
        board->boards.pop_back();
        board->players.pop_back();
    }
    Flip flip;
    for (int i = 0; i < (int)transcript.length(); i += 2) {
        if (options->noautopass) {
            if (std::tolower(transcript[i]) == 'p' && std::tolower(transcript[i + 1]) == 's') {
                if (board->board.get_legal() == 0) {
                    board->board.pass();
                    board->player ^= 1;
                    board->boards.emplace_back(board->board);
                    board->players.emplace_back(board->player);
                    ++board->ply_vec;
                    continue;
                } else {
                    std::cerr << "[ERROR] can't pass here" << std::endl;
                    *board = board_bak;
                    return;
                }
            }
        }
        int x = HW_M1 - (int)(transcript[i] - 'a');
        if (x >= HW)
            x = HW_M1 - (int)(transcript[i] - 'A');
        int y = HW_M1 - (int)(transcript[i + 1] - '1');
        if (outside(y, x)) {
            std::cerr << "[ERROR] invalid coordinate " << transcript[i] << transcript[i + 1] << std::endl;
            *board = board_bak;
            return;
        }
        if ((board->board.get_legal() & (1ULL << (y * HW + x))) == 0ULL) { // occupied cells are also rejected
            std::cerr << "[ERROR] invalid move " << transcript[i] << transcript[i + 1] << std::endl;
            *board = board_bak;
            return;
        }
        calc_flip(&flip, &board->board, y * HW + x);
        board->board.move_board(&flip);
        board->player ^= 1;
        if (board->board.is_end() && i < (int)transcript.length() - 2) {
            std::cerr << "[ERROR] game over found before checking all transcript. remaining codes ignored." << std::endl;
            board->boards.emplace_back(board->board);
            board->players.emplace_back(board->player);
            ++board->ply_vec;
            return;
        }
        if (!options->noautopass) {
            if (board->board.get_legal() == 0ULL) {
                board->board.pass();
                board->player ^= 1;
            }
        }
        board->boards.emplace_back(board->board);
        board->players.emplace_back(board->player);
        ++board->ply_vec;
    }
}

int calc_remain(std::string arg) {
    int remain = 1;
    try{
        remain = std::stoi(arg);
    } catch (const std::invalid_argument& ex) {
        remain = 1;
    } catch (const std::out_of_range& ex) {
        remain = 1;
    }
    if (remain <= 0)
        remain = 1;
    return remain;
}

void undo(Board_info *board, int remain) {
    if (remain == 0)
        return;
    if (board->ply_vec <= 0) {
        std::cerr << "[ERROR] can't undo" << std::endl;
        return;
    }
    --board->ply_vec;
    board->board = board->boards[board->ply_vec].copy();
    board->player = board->players[board->ply_vec];
    undo(board, remain - 1);
}

void redo(Board_info *board, int remain) {
    if (remain == 0)
        return;
    if (board->ply_vec >= (int)board->boards.size() - 1) {
        std::cerr << "[ERROR] can't redo" << std::endl;
        return;
    }
    ++board->ply_vec;
    board->board = board->boards[board->ply_vec].copy();
    board->player = board->players[board->ply_vec];
    redo(board, remain - 1);
}

Search_result go_noprint(Board_info *board, Options *options, State *state) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result result;
    const bool forced = ai_forced_move(board->board, &result);
    if (forced && result.policy == MOVE_PASS) {
        if (!result.is_end_search) {
            board->board.pass();
            board->player ^= 1;
            board->boards.resize(board->ply_vec + 1);
            board->players.resize(board->ply_vec + 1);
            board->boards.emplace_back(board->board);
            board->players.emplace_back(board->player);
            ++board->ply_vec;
        }
        return result;
    }
    if (forced) {
        result.level = options->level;
    } else
#else
    if (board->board.get_legal() == 0) {
        if (board->board.is_end()) { // game over
            std::cerr << "[ERROR] game over" << std::endl;
            Search_result res;
            return res;
        } else { // pass
            Search_result res;
            res.policy = MOVE_PASS;
            res.time = 0;
            res.nodes = 0;
            res.nps = 0;
            board->board.pass();
            board->player ^= 1;
            board->boards.emplace_back(board->board);
            board->players.emplace_back(board->player);
            ++board->ply_vec;
            return res;
        }
    }
    Search_result result;
#endif
    if (options->contest_book && state->contest_book.get_search_result(board->board, &result)) {
        if (options->show_log) {
            std::cerr << "contest book selected " << idx_to_coord(result.policy)
                      << " value " << result.value
                      << " boards " << state->contest_book.size()
                      << " " << board->board.to_str()
                      << std::endl;
        }
    } else if (options->contest_book && state->contest_root_table.get_search_result(board->board, &result)) {
        if (options->show_log) {
            std::cerr << "contest root table selected " << idx_to_coord(result.policy)
                      << " value " << result.value
                      << " roots " << state->contest_root_table.size()
                      << " " << board->board.to_str()
                      << std::endl;
        }
    } else if (options->fixed_move_time_msec > 0) {
        bool searching = true;
        std::vector<Clog_result> clogs;
        iterative_deepening_search_time_limit(
            board->board, -SCORE_MAX, SCORE_MAX, options->show_log, clogs,
            board->board.get_legal(), true, THREAD_ID_NONE, &result,
            options->fixed_move_time_msec, &searching, nullptr, true
        );
        result.level = MAX_LEVEL;
    } else if (options->time_allocated_seconds == TIME_NOT_ALLOCATED) {
        Depth_prob_range_setting setting;
        bool has_custom_setting = get_depth_prob_range_setting(options, board->board, &setting);
        if (!has_custom_setting && options->play_loss && myrandom() < options->play_loss_ratio) { // play with loss
            result = ai_loss(board->board, options->level, true, 0, true, options->show_log, options->play_loss_max);
        } else { // normal search
            result = ai_with_settings(board->board, options, true, options->show_log);
        }
    } else {
        uint64_t remaining_time_msec = 10;
        if (board->player == BLACK) {
            remaining_time_msec = state->remaining_time_msec_black;
        } else {
            remaining_time_msec = state->remaining_time_msec_white;
        }
        bool searching = true;
        result = ai_time_limit(board->board, true, 0, true, options->show_log, remaining_time_msec, THREAD_ID_NONE, &searching);
    }
    /*
    double local_strategy[HW2];
    calc_local_strategy(board->board, 10, local_strategy, true);
    */
    if (!is_valid_policy(result.policy) || (board->board.get_legal() & (1ULL << result.policy)) == 0ULL) { // search stopped etc.
        std::cerr << "[ERROR] no move found" << std::endl;
        return result;
    }
    Flip flip;
    calc_flip(&flip, &board->board, result.policy);
    board->board.move_board(&flip);
    board->player ^= 1;
    bool pass_found = board->board.get_legal() == 0ULL;
    if (pass_found && !options->noautopass) {
        board->board.pass();
        board->player ^= 1;
    }
    while (board->ply_vec < (int)board->boards.size() - 1) {
        board->boards.pop_back();
        board->players.pop_back();
    }
    board->boards.emplace_back(board->board);
    board->players.emplace_back(board->player);
    ++board->ply_vec;
    return result;
}

Search_result contest_book_move_to_search_result(int policy, int value) {
    Search_result result;
    result.policy = policy;
    result.value = value;
    result.depth = SEARCH_BOOK;
    result.time = 0;
    result.nodes = 0;
    result.clog_time = 0;
    result.clog_nodes = 0;
    result.nps = 0;
    result.is_end_search = false;
    result.probability = -1;
    return result;
}

std::vector<Search_result> contest_book_hint_results(const Board &board, const Contest_book &contest_book, int max_results, uint64_t *legal) {
    std::vector<Search_result> result;
    Contest_book_entry entry;
    if (!contest_book.get(board, &entry)) {
        return result;
    }
    std::vector<Contest_book_move> moves = entry.moves;
    std::sort(moves.begin(), moves.end(), [](const Contest_book_move &a, const Contest_book_move &b) {
        if (a.value != b.value) {
            return a.value > b.value;
        }
        return a.policy < b.policy;
    });
    for (const Contest_book_move &move: moves) {
        if ((int)result.size() >= max_results) {
            break;
        }
        if (is_valid_policy(move.policy) && (*legal & (1ULL << move.policy))) {
            result.emplace_back(contest_book_move_to_search_result(move.policy, move.value));
            *legal &= ~(1ULL << move.policy);
        }
    }
    return result;
}

void contest_book_set_analyze_played(Analyze_result *result, const Search_result &search_result) {
    result->played_score = search_result.value;
    result->played_depth = search_result.depth;
    result->played_probability = search_result.probability;
}

void contest_book_set_analyze_alt(Analyze_result *result, const Search_result &search_result) {
    result->alt_move = search_result.policy;
    result->alt_score = search_result.value;
    result->alt_depth = search_result.depth;
    result->alt_probability = search_result.probability;
}

bool contest_book_analyze_result(const Board &board, const Contest_book &contest_book, const Options *options, int played_move, Analyze_result *result) {
    Contest_book_entry entry;
    if (!contest_book.get(board, &entry)) {
        return false;
    }
    uint64_t legal = board.get_legal();
    if (!is_valid_policy(played_move) || !(legal & (1ULL << played_move))) {
        return false;
    }
    result->played_move = played_move;
    result->played_score = SCORE_UNDEFINED;
    result->played_depth = -1;
    result->played_probability = 0;
    result->alt_move = -1;
    result->alt_score = -SCORE_INF;
    result->alt_depth = -1;
    result->alt_probability = 0;
    uint64_t book_legal = 0ULL;
    bool used_contest_book = false;
    for (const Contest_book_move &move: entry.moves) {
        if (!is_valid_policy(move.policy) || !(legal & (1ULL << move.policy))) {
            continue;
        }
        book_legal |= 1ULL << move.policy;
        Search_result book_result = contest_book_move_to_search_result(move.policy, move.value);
        if (move.policy == played_move) {
            contest_book_set_analyze_played(result, book_result);
            used_contest_book = true;
        } else if (move.value > result->alt_score) {
            contest_book_set_analyze_alt(result, book_result);
            used_contest_book = true;
        }
    }
    if (result->played_score == SCORE_UNDEFINED) {
        Search_result played_search = ai_legal_with_settings(board, options, true, false, 1ULL << played_move);
        if (!is_valid_policy(played_search.policy)) {
            return false;
        }
        contest_book_set_analyze_played(result, played_search);
    }
    uint64_t non_book_alt_legal = (legal & ~(1ULL << played_move)) & ~book_legal;
    if (non_book_alt_legal) {
        Search_result alt_search = ai_legal_with_settings(board, options, true, false, non_book_alt_legal);
        if (is_valid_policy(alt_search.policy) && alt_search.value > result->alt_score) {
            contest_book_set_analyze_alt(result, alt_search);
        }
    }
    if (result->alt_move == -1) {
        result->alt_score = -SCORE_INF;
    }
    return used_contest_book;
}

void go(Board_info *board, Options *options, State *state, uint64_t start_time) {
    int before_player = board->player;
    Search_result result;
    {
        // only interactive searches; -solve prints its own result table on stdout
        Search_progress_scope progress_scope(console_search_progress_callback(!options->quiet && !options->gtp));
        result = go_noprint(board, options, state);
    }
    update_time(before_player, state, options, tim() - start_time);
    if (options->show_log) {
        print_search_result_debug(result, options, state);
    }
    if (options->quiet) {
        print_search_result_quiet(result, options);
    } else {
        print_search_result(result, options, state);
    }
}

bool setboard(Board_info *board, Options *options, State *state, std::string board_str) {
    std::pair<Board, int> board_player = convert_board_from_str(board_str);
    Board new_board = board_player.first;
    int player = board_player.second;
    if (player != BLACK && player != WHITE) {
        return false;
    }
    board->board = new_board.copy();
    board->player = player;
    board->boards.clear();
    board->players.clear();
    board->boards.emplace_back(board->board);
    board->players.emplace_back(board->player);
    board->ply_vec = 0;
    allocate_time(options, state);
    load_contest_book_for_board(board, options, state);
    return true;
}

void randboard(Board_info *board, Options *options, State *state, std::string arg) {
    std::vector<std::string> args = split_by_space(arg);
    if (args.size() < 3) {
        std::cerr << "[ERROR] please input <black_score_min> <black_score_max> <n_moves>" << std::endl;
        return;
    }
    int score_min, score_max, n_moves;
    try {
        score_min = std::stoi(args[0]);
        score_max = std::stoi(args[1]);
        n_moves = std::stoi(args[2]);
    } catch (const std::invalid_argument& e) {
        std::cerr << "[ERROR] invalid argument" << std::endl;
        return;
    } catch (const std::out_of_range& e) {
        std::cerr << "[ERROR] out of range" << std::endl;
        return;
    }
    if (score_min < -HW2 || score_max > HW2 || score_min > score_max) {
        std::cerr << "[ERROR] invalid score range" << std::endl;
        return;
    }
    if (n_moves < 0 || n_moves > HW2 - 4) {
        std::cerr << "[ERROR] n_moves out of range" << std::endl;
        return;
    }
    constexpr int LIGHT_LEVEL = 1;
    constexpr int MID_LEVEL = 15;
    const int adjustment_level = options->level;
    bool searching = true;
    std::vector<int> random_moves = random_board_generator(score_min, score_max, n_moves, LIGHT_LEVEL, MID_LEVEL, adjustment_level, &searching);
    if ((int)random_moves.size() != n_moves) {
        std::cerr << "[ERROR] random board generation failed" << std::endl;
        return;
    }
    board->reset();
    Flip flip;
    for (int policy : random_moves) {
        calc_flip(&flip, &board->board, policy);
        if (flip.flip == 0ULL) {
            if (board->board.get_legal() == 0ULL && !board->board.is_end()) {
                board->board.pass();
                board->player ^= 1;
                calc_flip(&flip, &board->board, policy);
            }
        }
        if (flip.flip == 0ULL) {
            std::cerr << "[ERROR] random board application failed" << std::endl;
            board->reset();
            allocate_time(options, state);
            return;
        }
        board->board.move_board(&flip);
        board->player ^= 1;
        if (board->board.get_legal() == 0ULL && !board->board.is_end()) {
            board->board.pass();
            board->player ^= 1;
        }
        board->boards.emplace_back(board->board);
        board->players.emplace_back(board->player);
        ++board->ply_vec;
    }
    allocate_time(options, state);
}

void set_level(Options *options, std::string level_str) {
    try {
        int level = std::stoi(level_str);
        if (1 <= level && level < N_LEVEL) {
            options->level = level;
            if (options->show_log)
                std::cerr << "level set to " << options->level << std::endl;
        } else
            std::cerr << "[ERROR] level out of range" << std::endl;
    } catch (const std::invalid_argument& e) {
        std::cerr << "[ERROR] invalid level" << std::endl;
    } catch (const std::out_of_range& e) {
        std::cerr << "[ERROR] level invalid argument" << std::endl;
    }
}

void advise(Board_info *board, const Options *options, const std::string &arg) {
    int level = options->level;
    std::istringstream input(arg);
    input >> std::ws;
    if (!input.eof()) {
        std::string extra;
        if (!(input >> level) || level < 0 || level > MAX_LEVEL || (input >> extra)) {
            std::cerr << "[ERROR] advice level must be an integer from 0 to " << MAX_LEVEL << std::endl;
            return;
        }
    }
    print_advice(board, level);
}

void set_mode(Options *options, std::string mode_str) {
    try {
        int mode = std::stoi(mode_str);
        if (0 <= mode && mode < 4) {
            options->mode = mode;
            if (options->show_log)
                std::cerr << "mode set to " << options->mode << std::endl;
        } else
            std::cerr << "[ERROR] mode out of range" << std::endl;
    } catch (const std::invalid_argument& e) {
        std::cerr << "[ERROR] invalid mode" << std::endl;
    } catch (const std::out_of_range& e) {
        std::cerr << "[ERROR] mode invalid argument" << std::endl;
    }
}

void set_threads(Options *options, const std::string& thread_str) {
    std::istringstream input(thread_str);
    int n_threads;
    std::string extra;
    if (!(input >> n_threads) || n_threads < 1 || (input >> extra)) {
        std::cerr << "[ERROR] thread count must be a positive integer" << std::endl;
        return;
    }
    // check_command() has already stopped and joined any ponder search.
    if (thread_pool.size() != n_threads - 1) {
        thread_pool.resize(n_threads - 1);
    }
    options->n_threads = n_threads;
    if (options->show_log) {
        std::cerr << "thread size = " << options->n_threads << std::endl;
    }
}

void hint(Board_info *board, Options *options, State *state, std::string arg) {
    int n_show = 1;
    try {
        n_show = std::stoi(arg);
        if (n_show < 1)
            n_show = 1;
    } catch (const std::invalid_argument& e) {
        n_show = 1;
    } catch (const std::out_of_range& e) {
        n_show = 1;
    }
    uint64_t legal = board->board.get_legal();
    if (n_show > pop_count_ull(legal))
        n_show = pop_count_ull(legal);
    std::vector<Search_result> result;
    if (options->contest_book) {
        result = contest_book_hint_results(board->board, state->contest_book, n_show, &legal);
        if (options->show_log && !result.empty()) {
            std::cerr << "contest book hinted " << result.size()
                      << " moves boards " << state->contest_book.size()
                      << " " << board->board.to_str()
                      << std::endl;
        }
    }
#ifndef NO_BOOK
    if ((int)result.size() < n_show) {
        std::vector<Book_value> result_book_value = book.get_all_moves_with_value(&board->board);
        for (Book_value elem: result_book_value) {
            if ((int)result.size() >= n_show) {
                break;
            }
            if (is_valid_policy(elem.policy) && (legal & (1ULL << elem.policy))) {
                result.emplace_back(elem.to_search_result());
                legal &= ~(1ULL << elem.policy);
            }
        }
    }
#endif
    if ((int)result.size() < n_show) {
        int n_show_ai = n_show - (int)result.size();
        for (int i = 0; i < n_show_ai; ++i) {
            Search_result elem = ai_legal_with_settings(board->board, options, true, false, legal);
            result.emplace_back(elem);
            legal &= ~(1ULL << elem.policy);
        }
    }
    std::sort(result.rbegin(), result.rend());
    print_search_result_head();
    for (int i = 0; i < n_show; ++i) {
        print_search_result_body(result[i], options, state);
    }
}

inline Analyze_result analyze_best_first(const Board &board, Options *options, uint_fast8_t played_move) {
    Analyze_result result{};
    result.played_move = played_move;
    result.alt_move = -1;
    result.alt_score = -SCORE_INF;
    Search_result best = ai_with_settings(board, options, true, false);
    Search_result played = best;
    if (best.policy != played_move) {
        played = ai_legal_with_settings(board, options, true, false, 1ULL << played_move);
        result.alt_move = best.policy;
        result.alt_score = best.value;
        result.alt_depth = best.depth;
        result.alt_probability = best.probability;
    }
    result.played_score = played.value;
    result.played_depth = played.depth;
    result.played_probability = played.probability;
    return result;
}

inline void analyze(Board_info *board, Options *options, State *state, bool best_first = false) {
    print_analyze_head();
    Analyze_summary summary[2];
    for (int i = (int)board->boards.size() - 2; i >= 0; --i) {
        Board n_board = board->boards[i].copy();
        uint64_t played_board = (n_board.player | n_board.opponent) ^ (board->boards[i + 1].player | board->boards[i + 1].opponent);
        if (pop_count_ull(played_board) == 1) {
            uint_fast8_t played_move = ctz(played_board);
            Analyze_result result;
            bool contest_book_used = options->contest_book && contest_book_analyze_result(n_board, state->contest_book, options, played_move, &result);
            if (contest_book_used) {
                if (options->show_log) {
                    std::cerr << "contest book analyzed played " << idx_to_coord(played_move)
                              << " boards " << state->contest_book.size()
                              << " " << n_board.to_str()
                              << std::endl;
                }
            } else if (best_first) {
                result = analyze_best_first(n_board, options, played_move);
            } else {
                Depth_prob_range_setting setting;
                if (get_depth_prob_range_setting(options, n_board, &setting)) {
                    result = ai_analyze_depth(n_board, setting.depth, setting.mpc_level, true, played_move);
                } else {
                    result = ai_analyze(n_board, options->level, true, played_move);
                }
            }
            std::string judge = "";
            ++summary[board->players[i]].n_ply;
            if (result.alt_score > result.played_score) {
                if (result.alt_score - result.played_score >= ANALYZE_MISTAKE_THRESHOLD) {
                    ++summary[board->players[i]].n_mistake;
                    summary[board->players[i]].sum_mistake += result.alt_score - result.played_score;
                    judge = "Mistake";
                } else{
                    ++summary[board->players[i]].n_disagree;
                    summary[board->players[i]].sum_disagree += result.alt_score - result.played_score;
                    judge = "Disagree";
                }
            }
            int ply = n_board.n_discs() - 3;
            print_analyze_body(result, ply, board->players[i], judge);
        }
    }
    print_analyze_foot(summary);
}

void generate_problems(Options *options, std::string arg) {
    int pos = arg.find(' ');
    if (pos == std::string::npos) {
        std::cerr << "[ERROR] please input <n_empties> <n_problems>" << std::endl;
    }else{
        std::string n_empties_str = arg.substr(0, pos);
        std::string n_problems_str = arg.substr(pos + 1);
        try{
            int n_empties = std::stoi(n_empties_str);
            int n_problems = std::stoi(n_problems_str);
            problem_generator(n_empties, n_problems, options->level);
        } catch (const std::invalid_argument& e) {
            std::cerr << "[ERROR] invalid argument" << std::endl;
        } catch (const std::out_of_range& e) {
            std::cerr << "[ERROR] out of range" << std::endl;
        }
    }
}

bool set_remaining_time_msec(State *state, Options *options, const std::string &color, uint64_t time_msec) {
    if (color.empty()) {
        std::cerr << "[ERROR] can't recognize color: " << color << std::endl;
        return false;
    }
    if (is_black_like_char(color[0])) {
        // ``go`` uses time control whenever this value is allocated.  Keep
        // the existing settime behavior when a caller sets a clock without
        // having supplied -time on the command line.
        if (options->time_allocated_seconds == TIME_NOT_ALLOCATED) {
            options->time_allocated_seconds = 0;
        }
        state->remaining_time_msec_black = time_msec;
        return true;
    }
    if (is_white_like_char(color[0])) {
        if (options->time_allocated_seconds == TIME_NOT_ALLOCATED) {
            options->time_allocated_seconds = 0;
        }
        state->remaining_time_msec_white = time_msec;
        return true;
    }
    std::cerr << "[ERROR] can't recognize color: " << color << std::endl;
    return false;
}

void settime(State *state, Options *options, std::string arg) {
    int pos = arg.find(' ');
    if (pos == std::string::npos) {
        std::cerr << "[ERROR] please input <color> <time>" << std::endl;
    } else {
        std::string color = arg.substr(0, pos);
        std::string time_sec_str = arg.substr(pos + 1);
        try{
            uint64_t time_msec = 1000ULL * (uint64_t)std::stoi(time_sec_str);
            set_remaining_time_msec(state, options, color, time_msec);
        } catch (const std::invalid_argument& e) {
            std::cerr << "[ERROR] invalid argument" << std::endl;
        } catch (const std::out_of_range& e) {
            std::cerr << "[ERROR] out of range" << std::endl;
        }
    }
}

void settimems(State *state, Options *options, std::string arg) {
    std::istringstream input(arg);
    std::string color;
    std::string time_msec_str;
    std::string trailing;
    if (!(input >> color >> time_msec_str) || (input >> trailing)) {
        std::cerr << "[ERROR] please input <color> <milliseconds>" << std::endl;
        return;
    }
    if (
        time_msec_str.empty() ||
        !std::all_of(time_msec_str.begin(), time_msec_str.end(), [](unsigned char c) {
            return c >= '0' && c <= '9';
        })
    ) {
        std::cerr << "[ERROR] invalid milliseconds" << std::endl;
        return;
    }
    try {
        unsigned long long parsed = std::stoull(time_msec_str);
        if (parsed > std::numeric_limits<uint64_t>::max()) {
            throw std::out_of_range("milliseconds exceed uint64_t");
        }
        set_remaining_time_msec(state, options, color, static_cast<uint64_t>(parsed));
    } catch (const std::invalid_argument& e) {
        std::cerr << "[ERROR] invalid milliseconds" << std::endl;
    } catch (const std::out_of_range& e) {
        std::cerr << "[ERROR] milliseconds out of range" << std::endl;
    }
}

void check_command(Board_info *board, State *state, Options *options) {
    uint64_t start_time = tim();
    std::string cmd_line = get_command_line();
    if (options->show_log) {
        std::cerr << "received cmd: " << cmd_line << std::endl;
    }
    if (options->ponder && state->ponder_searching && state->ponder_future.valid()) {
        state->ponder_searching = false;
        (void)state->ponder_future.get();
    }
    std::string cmd, arg;
    split_cmd_arg(cmd_line, &cmd, &arg);
    int cmd_id = get_command_id(cmd);
    int player_before = board->player;
    switch (cmd_id) {
        case COMMAND_NOT_FOUND:
            std::cout << "[ERROR] command `" << cmd << "` not found" << std::endl;
            break;
        case CMD_ID_HELP:
            print_commands_list();
            break;
        case CMD_ID_EXIT:
            close(state, options);
            break;
        case CMD_ID_VERSION:
            print_version();
            break;
        case CMD_ID_INIT:
            init_board(board, options, state);
            break;
        case CMD_ID_NEW:
            new_board(board, options, state);
            break;
        case CMD_ID_PLAY:
            play(board, options, arg);
            update_time(player_before, state, options, tim() - start_time);
            break;
        case CMD_ID_UNDO:
            undo(board, calc_remain(arg));
            break;
        case CMD_ID_REDO:
            redo(board, calc_remain(arg));
            break;
        case CMD_ID_GO:
            // The side that searches owns only the calculation after its
            // command arrives.  In particular, do not charge it for time
            // spent waiting for an interactive user or an external match
            // manager to send `go`.
            go(board, options, state, tim());
            break;
        case CMD_ID_SETBOARD:
            setboard(board, options, state, arg);
            break;
        case CMD_ID_LEVEL:
            set_level(options, arg);
            break;
        case CMD_ID_LEVELINFO:
            print_level_info();
            break;
        case CMD_ID_MODE:
            set_mode(options, arg);
            break;
        case CMD_ID_THREAD:
            set_threads(options, arg);
            break;
        case CMD_ID_HINT:
            hint(board, options, state, arg);
            break;
        case CMD_ID_ANALYZE:
            analyze(board, options, state);
            break;
        case CMD_ID_ANALYZE_FAST:
            analyze(board, options, state, true);
            break;
        case CMD_ID_CLEARCACHE:
            transposition_table.init();
            break;
        case CMD_ID_GENPROBLEM:
            generate_problems(options, arg);
            break;
        case CMD_ID_TRANSCRIPT:
            print_transcript(board->boards);
            break;
        case CMD_ID_SETTIME:
            settime(state, options, arg);
            break;
        case CMD_ID_ADVISE:
            advise(board, options, arg);
            break;
        case CMD_ID_SETTIMEMS:
            settimems(state, options, arg);
            break;
        case CMD_ID_RANDBOARD:
            randboard(board, options, state, arg);
            break;
        default:
            break;
    }
}
