// Standalone protocol; the production engine and global opening book are unchanged.
#include "engine/engine_all.hpp"
#include <iostream>
#include <sstream>
#include <string>

// Same diagnostic extraction as the 2026-10-27 root helper. Follow only
// exact TT entries at least as deep and selective as the completed search.
std::string diagnostic_pv(Board board, int first, int depth, int level) {
    std::ostringstream out;
    out << "[";
    bool comma = false;
    int placements = 0;
    while (placements < 64 && !board.is_end()) {
        uint64_t legal = board.get_legal();
        if (!legal) {
            if (comma) out << ",";
            out << "{\"move\":\"pa\",\"pass\":true}";
            comma = true; board.pass(); continue;
        }
        int move = first, tt_depth = depth - placements;
        int lower = -SCORE_MAX, upper = SCORE_MAX;
        uint_fast8_t tt_level = level, moves[2] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
        if (placements) {
            tt_depth = -1; tt_level = 0;
            transposition_table.get_info(board, &lower, &upper, moves, &tt_depth, &tt_level);
            if (tt_depth < depth - placements || tt_level < level || lower != upper) break;
            move = moves[0];
        }
        if (move < 0 || move >= 64 || !(legal & (1ULL << move))) break;
        if (comma) out << ",";
        out << "{\"move\":\"" << idx_to_coord(move) << "\",\"tt_depth\":" << tt_depth
            << ",\"probability\":" << SELECTIVITY_PERCENTAGE[tt_level]
            << ",\"exact_tt\":" << (placements ? "true" : "false") << "}";
        comma = true;
        Flip flip; calc_flip(&flip, &board, move); board.move_board(&flip);
        ++placements;
    }
    out << "]";
    return out.str();
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const int threads = std::stoi(argv[1]), hash = std::stoi(argv[3]);
    const std::string resource = argv[2];
    if (threads < 1 || threads > 28 || hash < 16 || hash > 28) return 2;
    thread_pool.resize(threads - 1);
    bit_init(); mobility_init(); flip_init(); last_flip_init(); endsearch_init();
#if USE_MPC_PRE_CALCULATION
    mpc_init();
#endif
    move_ordering_init(); stability_init();
    if (!hash_init(hash, resource + "/../")) return 3;
    global_hash_level = hash;
#if USE_CRC32C_HASH
    global_hash_bit_mask = (1U << hash) - 1;
#endif
    if (!transposition_table.resize(hash)) return 3;
    if (!evaluate_init(resource + "/eval.egev2", resource + "/eval_move_ordering_end.egev", true)) return 3;
    std::cout << "READY\n" << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        int tag; std::string op;
        if (!(in >> tag >> op)) return 4;
        if (op == "clear") {
            transposition_table.init();
            std::cout << "{\"tag\":" << tag << ",\"kind\":\"clear\"}\n" << std::flush;
            continue;
        }
        std::string position, turn, allowed;
        int requested = 0; double prob = 100;
        if (op == "eval" || op == "exact") {
            if (!(in >> position >> turn)) return 4;
        } else if (op == "level") {
            if (!(in >> requested >> position >> turn >> allowed)) return 4;
            if (requested < 1 || requested > 60) return 4;
        } else if (op == "depth" || op == "root") {
            if (!(in >> requested >> prob >> position >> turn >> allowed)) return 4;
        } else return 4;
        Board board;
        if (position.size() != 64 || (turn != "X" && turn != "O") ||
            position.find_first_not_of("XO-") != std::string::npos || !board.from_str(position + " " + turn)) return 4;
        if (op == "eval") {
            Search search(&board, MPC_100_LEVEL, false, false);
            std::cout << "{\"tag\":" << tag << ",\"kind\":\"eval\",\"pattern\":" << mid_evaluate_diff(&search);
#ifdef EGAROUCID_NNUE
            std::cout << ",\"nnue\":" << mid_evaluate_nnue(&search);
#endif
            std::cout << ",\"nodes\":0,\"time_ms\":0}\n" << std::flush;
            continue;
        }
        int empties = 64 - board.n_discs(), depth = empties;
        uint_fast8_t mpc = MPC_100_LEVEL;
        if (op == "level") {
            bool mid;
            get_level(requested, board.n_discs() - 4, &mid, &depth, &mpc);
        } else if (op == "depth" || op == "root") {
            depth = requested; int matched = -1;
            for (int i = 0; i < N_SELECTIVITY_LEVEL; ++i)
                if (std::abs(SELECTIVITY_PERCENTAGE[i] - prob) < 1e-4) matched = i;
            if (matched < 0 || depth < 1 || depth > empties) return 4;
            mpc = matched;
        }
        uint64_t legal = board.get_legal(), mask = legal;
        if (op != "exact" && allowed != "all") {
            try { mask &= std::stoull(allowed, nullptr, 16); } catch (...) { return 4; }
        }
        int sign = 1; bool passed = false;
        if (!legal) {
            board.pass(); sign = -1; passed = true;
            if (!board.get_legal()) {
                std::cout << "{\"tag\":" << tag << ",\"kind\":\"" << op << "\",\"value\":"
                    << -board.score_player() << ",\"move\":\"end\",\"depth\":0,\"probability\":100,\"end\":true,\"nodes\":0,\"time_ms\":0}\n" << std::flush;
                continue;
            }
            mask = board.get_legal();
        }
        if (!mask) return 4;
        if (op == "root" && (passed || (mask & (mask - 1)))) return 4;
        global_searching = true; bool searching = true;
        const uint64_t start = tim();
        Search_result result = tree_search_legal(board, -SCORE_MAX, SCORE_MAX, depth, mpc,
            op == "root", mask, threads > 1, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
        if (result.depth != depth || result.probability != SELECTIVITY_PERCENTAGE[mpc] ||
            result.value < -64 || result.value > 64 || result.is_exact_lower_bound ||
            result.policy < 0 || result.policy >= 64 || !(mask & (1ULL << result.policy)) ||
            (op == "exact" && (!result.is_end_search || result.probability != 100))) return 5;
        const uint64_t elapsed = tim() - start;
        std::cout << "{\"tag\":" << tag << ",\"kind\":\"" << op << "\",\"value\":" << sign * result.value
            << ",\"move\":\"" << (passed ? "pa" : idx_to_coord(result.policy)) << "\",\"depth\":" << result.depth
            << ",\"probability\":" << result.probability << ",\"end\":" << (result.is_end_search ? "true" : "false")
            << ",\"nodes\":" << result.nodes << ",\"time_ms\":" << elapsed;
        if (op == "root") std::cout << ",\"pv\":" << diagnostic_pv(board, result.policy, depth, mpc);
        std::cout << "}\n" << std::flush;
    }
}
