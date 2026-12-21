/*
    Egaroucid Project

    @file commandline_option_definition.hpp
        Definition of commandline options
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <string>
#include <vector>

#define N_COMMANDLINE_OPTIONS_BASE 48

#ifdef INCLUDE_GGS
    #define N_COMMANDLINE_OPTIONS_GGS 6
#else
    #define N_COMMANDLINE_OPTIONS_GGS 0
#endif
#ifdef INCLUDE_FLIPSIGHT
    #define N_COMMANDLINE_OPTIONS_FLIPSIGHT 10
#else
    #define N_COMMANDLINE_OPTIONS_FLIPSIGHT 0
#endif
#define N_COMMANDLINE_OPTIONS (N_COMMANDLINE_OPTIONS_BASE + N_COMMANDLINE_OPTIONS_GGS + N_COMMANDLINE_OPTIONS_FLIPSIGHT)

#define ID_NONE -1
#define ID_VERSION 0
#define ID_HELP 1
#define ID_LEVEL 2
#define ID_THREAD 3
#define ID_LOG 4
#if USE_CHANGEABLE_HASH_LEVEL
    #define ID_HASH 5
#endif
#define ID_LEVEL_INFO 6
#define ID_BOOK_FILE 7
#define ID_EVAL_FILE 8
#define ID_NOBOOK 9
#define ID_SOLVE 10
#define ID_MODE 11
#define ID_GTP 12
#define ID_QUIET 13
#define ID_SELF_PLAY 14
#define ID_SELF_PLAY_LINE 15
#define ID_SELF_PLAY_BOARD 16
#define ID_PERFT 17
#define ID_TIME_ALLOCATE 18
#define ID_PONDER 19
#define ID_DISABLE_AUTO_CACHE_CLEAR 20
#define ID_NOBOARD 21
#define ID_LOG_TO_FILE 22
#define ID_NOAUTOPASS 23
#define ID_SHOWVALUE 24
#define ID_LOSSLESS_LINES 25
#define ID_MINIMAX 26
#define ID_SOLVE_PARALLEL_TRANSCRIPT 27
#define ID_PLAY_LOSS 28
#define ID_SOLVE_RANDOM 29
#define ID_LOGDIR 30
#define ID_CONTEST_BOOK_DIR 31
#define ID_NO_CONTEST_BOOK 32
#define ID_CONTEST_RECORD 33
#define ID_RANDOM_SEED 34
#define ID_MOVE_TIME 35
#define ID_FM_MPC_DIM0 36
#define ID_CONTEST_RECORD_ADVERSARIAL 37
#define ID_DEPTH_PROB_RANGE 38
#define ID_EVAL_MOVE_ORDERING_MID_FILE 39
#define ID_EVAL_MOVE_ORDERING_SHALLOW_DEPTH 40
#define ID_EVAL_MOVE_ORDERING_SHALLOW_TT 41
#define ID_EVAL_MOVE_ORDERING_AUX_FILE 42
#define ID_EVAL_MOVE_ORDERING_SHALLOW_END_ONLY 43
#define ID_EVAL_MOVE_ORDERING_AUTO_OFF 44
#define ID_SELF_PLAY_GGF 45
#define ID_SELF_PLAY_RANDOM_BOARD 46
#define ID_GENERATE_RANDOM_BOARD 47

#ifdef INCLUDE_GGS
    #define ID_GGS N_COMMANDLINE_OPTIONS_BASE
    #define ID_GGS_LOGFILE (N_COMMANDLINE_OPTIONS_BASE + 1)
    #define ID_GGS_LOGDIR (N_COMMANDLINE_OPTIONS_BASE + 2)
    #define ID_GGS_GAMELOGDIR (N_COMMANDLINE_OPTIONS_BASE + 3)
    #define ID_GGS_ACCEPT_REQUEST (N_COMMANDLINE_OPTIONS_BASE + 4)
    #define ID_GGS_ROUTE_JOIN_TOURNAMENT (N_COMMANDLINE_OPTIONS_BASE + 5)
#endif

#ifdef INCLUDE_FLIPSIGHT
    #define ID_FLIPSIGHT (N_COMMANDLINE_OPTIONS_BASE + N_COMMANDLINE_OPTIONS_GGS)
    #define ID_FLIPSIGHT_API (ID_FLIPSIGHT + 1)
    #define ID_FLIPSIGHT_NO_STREAM (ID_FLIPSIGHT + 2)
    #define ID_FLIPSIGHT_NO_PONDER (ID_FLIPSIGHT + 3)
    #define ID_FLIPSIGHT_THREAD (ID_FLIPSIGHT + 4)
    #define ID_FLIPSIGHT_LOGFILE (ID_FLIPSIGHT + 5)
    #define ID_FLIPSIGHT_LOGDIR (ID_FLIPSIGHT + 6)
    #define ID_FLIPSIGHT_NO_BOOK (ID_FLIPSIGHT + 7)
    #define ID_FLIPSIGHT_BOOKDIR (ID_FLIPSIGHT + 8)
    #define ID_FLIPSIGHT_NO_NEW_BOOK (ID_FLIPSIGHT + 9)
#endif

struct Commandline_option_info{
    int id;
    std::vector<std::string> names;
    int n_args;
    std::string arg;
    std::string description;
};

const Commandline_option_info commandline_option_data[N_COMMANDLINE_OPTIONS] = {
    {ID_VERSION,            {"-v", "-version"},                                 0, "",                 "Check Egaroucid for Console version"}, 
    {ID_HELP,               {"-h", "-help", "-?"},                              0, "",                 "See help"}, 
    {ID_LEVEL,              {"-l", "-level"},                                   1, "<level>",          "Set level to <level> (0 to 60)"}, 
    {ID_THREAD,             {"-t", "-thread", "-threads"},                      1, "<n_threads>",      "Set number of threads (more than 0)"},
    {ID_LOG,                {"-noise"},                                         0, "",                 "Show all logs"},
#if USE_CHANGEABLE_HASH_LEVEL
    {ID_HASH,               {"-hash", "-hashlevel"},                            1, "<hash_level>",     "Set hash level to <hash_level> (0 to 29)"},
#else
    {ID_NONE},
#endif
    {ID_LEVEL_INFO,         {"-linfo", "-levelinfo"},                           0, "",                 "See level information"},
#ifndef NO_BOOK
    {ID_BOOK_FILE,          {"-b", "-book"},                                    1, "<book_file>",      "Import <book_file> as Egaroucid's book"},
#else
    // Consume the path in existing command lines without advertising book support.
    {ID_NONE, {"-b", "-book"}, 1},
#endif
    {ID_EVAL_FILE,          {"-eval", "-evaluation"},                           1, "<eval_file>",      "Import <eval_file> as Egaroucid's evaluation function"},
    {ID_EVAL_MOVE_ORDERING_MID_FILE, {"-evalmo"},                               1, "<eval_file>",      "Use a separate .egev2 evaluation for static midgame move ordering"},
    {ID_EVAL_MOVE_ORDERING_AUTO_OFF, {"-evalmo-auto-off"},                    0, "", "Disable automatic Offset/Decay model selection (ordinary evaluation unless -evalmo is given)"},
    {ID_EVAL_MOVE_ORDERING_SHALLOW_DEPTH, {"-evalmo-shallow-depth"},           1, "<1..5>", "Use -evalmo leaves in auxiliary ordering/MPC searches up to this depth"},
    {ID_EVAL_MOVE_ORDERING_SHALLOW_TT, {"-evalmo-shallow-tt"},                 0, "", "Allow those separate shallow searches to read/write shared TT bounds"},
    {ID_EVAL_MOVE_ORDERING_AUX_FILE, {"-evalmo-aux"},                          1, "<eval_file>", "Use this .egev2 model for auxiliary leaves instead of the static ordering model"},
    {ID_EVAL_MOVE_ORDERING_SHALLOW_END_ONLY, {"-evalmo-shallow-end-only"},     0, "", "Enable separate auxiliary leaves only from endgame ordering/MPC searches"},
#ifndef NO_BOOK
    {ID_NOBOOK,             {"-nobook"},                                        0, "",                 "Run Egaroucid without book"},
#else
    {ID_NONE, {"-nobook"}, 0},
#endif
    {ID_SOLVE,              {"-s", "-solve", "-sol"},                           1, "<problem file>",   "Solve problems written in <problem file>"},
    {ID_MODE,               {"-m", "-mode"},                                    1, "<mode>",           "Set mode to <mode> (0: You vs Egaroucid, 1: Egaroucid vs You, 2: Egaroucid vs Egaroucid, 3: You vs You)"},
    {ID_GTP,                {"-gtp"},                                           0, "",                 "Use GTP (Go Text Protocol) mode"},
    {ID_QUIET,              {"-q", "-quiet", "-silent"},                        0, "",                 "Quiet mode"},
    {ID_SELF_PLAY,          {"-sf", "-selfplay"},                               2, "<n> <m>",          "Self play <n> games (play randomly first <m> moves)"},
    {ID_SELF_PLAY_LINE,     {"-sfl", "-selfplayline"},                          1, "<file>",           "Self play with given openings"},
    {ID_SELF_PLAY_BOARD,    {"-sfb", "-selfplayboard"},                         1, "<file>",           "Self play with given opening boards"},
    {ID_SELF_PLAY_GGF,      {"-sfggf", "-selfplayggf"},                         0, "",                 "With -selfplay, -selfplayline or -selfplayboard, print each game in GGF with the search value and time of each searched move instead of the transcript"},
    {ID_PERFT,              {"-perft"},                                         2, "<depth> <mode>",   "Perft for Othello with <depth> in <mode>, 1: pass is counted as 1 move (normal perft), 2: pass is not counted as a move"},
    {ID_TIME_ALLOCATE,      {"-time"},                                          1, "<seconds>",        "Time allocate <seconds> seconds. -level will be ignored"},
    {ID_PONDER,             {"-ponder"},                                        0, "",                  "Enable ponder"},
    {ID_DISABLE_AUTO_CACHE_CLEAR, {"-noautocacheclear"},                        0, "",                  "Disable auto cache clearing"},
    {ID_NOBOARD,            {"-noboard"},                                       0, "",                  "Hide Board"},
    {ID_LOG_TO_FILE,        {"-logfile"},                                       1, "<file>",            "Save search log to <file>"},
    {ID_NOAUTOPASS,         {"-noautopass"},                                    0, "",                  "No auto-pass"},
    {ID_SHOWVALUE,          {"-showvalue", "-showval"},                         0, "",                  "Show Value with -quiet mode"},
    {ID_LOSSLESS_LINES,     {"-lllb", "-losslesslinesboard"},                   2, "<file> <n_discs>",  "enumerate loss-less lines to <n_discs> discs"},
    {ID_MINIMAX,            {"-minimax"},                                       1, "<depth>",           "Minimax search from root node for <depth>"},
    {ID_SOLVE_PARALLEL_TRANSCRIPT, {"-spt", "-solveparalleltranscript"},        1, "<file>",            "Solve problems in transcript file in parallel"},
    {ID_PLAY_LOSS,          {"-playloss"},                                      2, "<ratio> <max_loss>","Play with loss till <max_loss> with occurance ratio <ratio> (0.0 to 1.0) can't use with time allocated"},
    {ID_SOLVE_RANDOM,       {"-sr", "-solverandom"},                            2, "<n> <m>",           "Solve <n> boards after <m> random moves (n > 0, 0 <= m <= 59)"},
    {ID_LOGDIR,             {"-logdir"},                                        1, "<dir>",             "Save search log to file in <dir> (-logfile is prioritized)"},
#ifndef NO_BOOK
    {ID_CONTEST_BOOK_DIR,   {"-contestbook"},                                   1, "<dir>",             "Enable contest book from <dir>, including recorded GGS moves"},
    {ID_NO_CONTEST_BOOK,    {"-nocontestbook"},                                 0, "",                  "Disable contest book, including recorded GGS moves"},
    {ID_CONTEST_RECORD,     {"-contestrecord"},                                 6, "<board> <n> <dir> <per_move_loss> <total_loss> <cut_empty>", "Generate contest book records"},
#else
    {ID_NONE, {"-contestbook"}, 1},
    {ID_NONE, {"-nocontestbook"}, 0},
    {ID_NONE, {"-contestrecord"}, 6},
#endif
    {ID_RANDOM_SEED,        {"-seed", "-randomseed"},                          1, "<0..4294967295>",   "Set the deterministic seed for internal randomized choices"},
    {ID_MOVE_TIME,          {"-movetime", "-mt"},                               1, "<milliseconds>",    "Use fixed milliseconds for each move. -level and -time will be ignored"},
    {ID_FM_MPC_DIM0,        {"-fm-mpc-dim0"},                                   0, "",                  "Use Dim0 evaluation in non-end MPC searches for FM evaluation (default)"},
#ifndef NO_BOOK
    {ID_CONTEST_RECORD_ADVERSARIAL, {"-contestrecordadv"},                     8, "<board> <n> <dir> <reply_margin> <reply_width> <engine_width> <cut_empty> <engine_parity>", "Generate adversarial contest book records"},
#else
    {ID_NONE, {"-contestrecordadv"}, 8},
#endif
    {ID_SELF_PLAY_RANDOM_BOARD, {"-sfr", "-selfplayrandomboard"},               4, "<n> <black_score_min> <black_score_max> <n_moves>", "Self play <n> games from random boards generated in score range [<black_score_min>, <black_score_max>] at <n_moves> moves"},
    {ID_GENERATE_RANDOM_BOARD, {"-grb", "-genrandboard"},                       4, "<n> <black_score_min> <black_score_max> <n_moves>", "Generate <n> random boards in score range [<black_score_min>, <black_score_max>] at <n_moves> moves and output transcripts"},
    {ID_DEPTH_PROB_RANGE,   {"-dpr", "-depthprobrange"},                        4, "<m> <M> <depth> <prob>", "Set search depth/probability for move range [m, M] (prob: 74, 88, 93, 98, 99, 99.9, 99.99, 100). Can be used multiple times without overlap. Outside specified ranges, -level is used"},
#ifdef INCLUDE_GGS
    {ID_GGS,                {"-ggs"},                                           2, "<username> <password>", "Use GGS (Generic Game Server) mode"},
    {ID_GGS_LOGFILE,        {"-ggslogfile"},                                    1, "<file>",            "file for GGS client log"},
    {ID_GGS_LOGDIR,         {"-ggslogdir"},                                     1, "<dir>",             "directory for GGS client log (-ggslogfile is prioritized)"},
    {ID_GGS_GAMELOGDIR,     {"-ggsgamelogdir"},                                 1, "<dir>",             "directory for GGS game log"},
    {ID_GGS_ACCEPT_REQUEST, {"-ggsacceptrequest"},                              0, "",                  "Accept GGS request"},
    {ID_GGS_ROUTE_JOIN_TOURNAMENT, {"-ggsroutetournament"},                     0, "",                  "Send `tell /td join .N` if received it from someone"},
#endif
#ifdef INCLUDE_FLIPSIGHT
    {ID_FLIPSIGHT,          {"-flipsight"},                                    1, "<token>",           "Connect to FlipSight with a bot token; -level fixes strength"},
    {ID_FLIPSIGHT_API,      {"-flipsightapi"},                                 1, "<https_url>",       "Set FlipSight API endpoint"},
    {ID_FLIPSIGHT_NO_STREAM,{"-flipsightnostream"},                            0, "",                  "Removed: FlipSight API v2 requires the event stream"},
    {ID_FLIPSIGHT_NO_PONDER,{"-flipsightnoponder"},                            0, "",                  "Disable FlipSight pondering"},
    {ID_FLIPSIGHT_THREAD,   {"-fsthread"},                                     1, "<M>",               "Report M threads (1 to 4); start with 2M and grow per board (default: 4)"},
    {ID_FLIPSIGHT_LOGFILE,  {"-fslogfile", "-flipsightlogfile"},                1, "<file>",            "Save FlipSight session events to this file and the console"},
    {ID_FLIPSIGHT_LOGDIR,   {"-fslogdir", "-flipsightlogdir"},                  1, "<directory>",       "Set FlipSight log directory (default: flipsight/log beside executable)"},
#ifndef NO_BOOK
    {ID_FLIPSIGHT_NO_BOOK,  {"-fsnobook"},                                     0, "",                  "Do not use the FlipSight contest book for moves"},
    {ID_FLIPSIGHT_BOOKDIR,  {"-fsbookdir"},                                    1, "<directory>",       "Set FlipSight contest book directory (default: resources/cbook beside executable)"},
    {ID_FLIPSIGHT_NO_NEW_BOOK, {"-fsnonewbook"},                                0, "",                  "Disable FlipSight contest book generation after losses"},
#else
    {ID_NONE, {"-fsnobook"}, 0},
    {ID_NONE, {"-fsbookdir"}, 1},
    {ID_NONE, {"-fsnonewbook"}, 0},
#endif
#endif
};
