#pragma once
#include <fstream>
#include <pgobootrun.h>

// Only the /GENPROFILE link selects mainCRTStartup. The final GUI starts in
// Siv3D's WinMain, with no training mode in its command-line interface.
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    std::ifstream positions(argv[1]);
    if (!positions) return 1;
    const std::string resources = argv[2];
    Directories directories{};
    directories.eval_file = resources + "/eval.egev2";
    directories.eval_mo_end_file = resources + "/eval_move_ordering_end.egev";
    Settings settings{};
    settings.n_threads = 1;
    settings.hash_level = 18;
    raw_myrandom.seed(1);
    if (init_search_engine(&settings, &directories) != ERR_OK) return 1;
    PgoAutoSweep(L"startup");

    uint64_t nodes = 0;
    std::string line;
    while (std::getline(positions, line)) {
        Board board;
        if (!board.from_str(line)) return 1;
        transposition_table.init();
        const Search_result result = ai(board, 15, false, 0, false, false);
        if (result.policy < 0 || result.policy >= HW2 || !(board.get_legal() & (1ULL << result.policy))) {
            return 1;
        }
        nodes += result.nodes;
        std::cout << idx_to_coord(result.policy) << " " << result.value << " " << result.nodes << std::endl;
    }
    if (!positions.eof() || !nodes) return 1;
    std::cout << "total " << nodes << " nodes" << std::endl;
    return 0;
}
