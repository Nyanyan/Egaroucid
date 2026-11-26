/*
    Egaroucid Project

    @file evaluate_generic.hpp
        Evaluation function with AVX2
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <iostream>
#include <fstream>
#ifdef _MSC_VER
    #include <intrin.h>
#else
    #include <x86intrin.h>
#endif
#include <cstring>
#include <climits>
#include "setting.hpp"
#include "nnue_lazy_stats.hpp"
#include "common.hpp"
#include "board.hpp"
#include "search.hpp"
#include "util.hpp"
#include "large_pages.hpp"
#include "evaluate_common.hpp"
#ifdef EGAROUCID_NNUE
#include "nnue/nnue_eval.hpp"
#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
#include "nnue/nnue_uncertainty_table.hpp"
#endif
#ifdef EGAROUCID_NNUE_MPC_DUAL
#ifdef EGAROUCID_NNUE_MPC_DUAL_HEADER  // the coefficients of another head (e.g. "nnue/nnue_mpc_dual_head_p12.hpp")
#include EGAROUCID_NNUE_MPC_DUAL_HEADER
#else
#include "nnue/nnue_mpc_dual_head.hpp"
#endif
#ifndef EGAROUCID_NNUE_UHEAD_FILENAME
#define EGAROUCID_NNUE_UHEAD_FILENAME "nnue_mpc.egnh"  // the head nnue_mpc_dual_head.hpp was fitted for
#endif
#endif
#endif

#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
#include "nnue/nnue_patterns.hpp"
/*
    Pattern evaluation over the 12 NNUE shapes (EGAROUCID_EVAL_NNUE_PATTERNS). The 64 feature lanes are the
    NNUE instances, so an NNUE build reads its first-layer rows straight from the search's features.

    Lane value: the instance's row within its pattern in the NNUE convention (digit 0 = empty, 1 = side to
    move, 2 = opponent; digit k weighs 3^k, src/tools/nnue/nnue_patterns.py). Lane 16 v + e is element e of
    f256[v], so f128[k] holds lanes 8 k .. 8 k + 7. Lanes 32-47 (f256[2], the part the endgame search keeps)
    hold the 16 instances of the 4 endgame move-ordering patterns; the other 48 instances fill lanes 0-31 and
    48-63 in NNUE order.

    A move changes the lanes by the same sums as the production layout: the placed square adds 2 W (stored
    as -2 W in coord_to_feature_simd, which eval_move subtracts), the mover's other discs add W and the
    opponent's unflipped discs subtract W (W: the per-lane 3^k of a square). A pass adds W(player) - W(opponent).
    The tables (eval.egev2 layout: per phase the 157464 rows in NNUE row order, then 65 disc-count values)
    are made by src/tools/nnue/train_pattern_eval.py.
*/
#if !USE_SIMD_EVALUATION
#error "EGAROUCID_EVAL_NNUE_PATTERNS needs the SIMD evaluation"
#endif
constexpr int CEIL_N_PATTERN_FEATURES = 64;
constexpr int N_PATTERN_PARAMS_RAW = NNUE_N_ROWS;           // rows of 1 phase
// +1 for byte bound, +1 so that the 4-byte gather of the last row stays inside the table
constexpr int N_PATTERN_PARAMS = N_PATTERN_PARAMS_RAW + 2;
constexpr int SIMD_EVAL_MAX_VALUE = 4092;                   // evaluate range [-4092, 4092]
constexpr int N_SIMD_EVAL_FEATURE_CELLS = 16;
constexpr int N_SIMD_EVAL_FEATURE_GROUP = 4;
// the 4 patterns (NNUE pattern ids, 4 instances each) of the endgame move ordering evaluation
#ifndef EGAROUCID_EVAL_MO_END_PATTERNS
#define EGAROUCID_EVAL_MO_END_PATTERNS 0, 6, 7, 8  // row1, diag7_2corner, diag8_g2, corner3x3 (best of the 70 sets of 4-instance patterns, reports 20261021_3)
#endif
constexpr int EVAL_MO_END_PATTERNS[4] = {EGAROUCID_EVAL_MO_END_PATTERNS};
constexpr int eval_mo_end_rows() {
    int rows = 0;
    for (const int p : EVAL_MO_END_PATTERNS) {
        int r = 1;
        for (int k = 0; k < nnue_patterns[p].size; ++k) r *= 3;
        rows += r;
    }
    return rows;
}
constexpr int N_PATTERN_PARAMS_MO_END = eval_mo_end_rows() + 1; // +1 for byte bound (rows read from the file: N - 1)
constexpr int N_PATTERN_PARAMS_MO_END_ALLOC = N_PATTERN_PARAMS_MO_END + 1;  // + the last gather's upper half
constexpr int SIMD_EVAL_MAX_VALUE_MO_END = 16380;

int eval_lane_instance[CEIL_N_PATTERN_FEATURES];                 // NNUE instance of each lane
uint16_t eval_lane_square_weight[HW2][CEIL_N_PATTERN_FEATURES];  // W: 3^k of square (bit) b in each lane
__m256i eval_lane_offset_simd[N_EVAL_VECTORS * 2];               // 1 + row offset of the lane's pattern (8 lanes)
__m256i eval_lane_offset_mo_end_simd[2];                         // the same within the move ordering end table
__m256i eval_lane_offset_nnue_simd[N_EVAL_VECTORS * 2];          // NNUE row offset of the lane's pattern
#else
/*
    @brief evaluation pattern definition for SIMD
*/
constexpr int CEIL_N_PATTERN_FEATURES = 64;     // ceil2^n(N_PATTERN_FEATURES)
constexpr int N_PATTERN_PARAMS_RAW = 612360;    // sum of pattern parameters for 1 phase
constexpr int N_PATTERN_PARAMS = N_PATTERN_PARAMS_RAW + 1; // +1 for byte bound
constexpr int PATTERN4_START_IDX = 52488;       // special case
constexpr int PATTERN6_START_IDX = 78732;       // special case
constexpr int SIMD_EVAL_MAX_VALUE = 4092;       // evaluate range [-4092, 4092]
constexpr int N_EVAL_VECTORS_SIMPLE = 2;
constexpr int N_EVAL_VECTORS_COMP = 2;
constexpr int N_SIMD_EVAL_FEATURE_CELLS = 16;
constexpr int N_SIMD_EVAL_FEATURE_GROUP = 4;
constexpr int MAX_N_CELLS_GROUP[4] = {9, 10, 10, 10}; // number of cells included in the group


/*
    @brief evaluation pattern definition for SIMD move ordering end
*/
constexpr int N_PATTERN_PARAMS_MO_END = 236196 + 1; // +1 for byte bound
constexpr int SIMD_EVAL_MAX_VALUE_MO_END = 16380;
constexpr int SHIFT_EVAL_MO_END = 139968; // pattern_starts[8] - 1

constexpr Feature_to_coord feature_to_coord[CEIL_N_PATTERN_FEATURES] = {
    // 0 hv2
    {8, {COORD_A2, COORD_B2, COORD_C2, COORD_D2, COORD_E2, COORD_F2, COORD_G2, COORD_H2, COORD_NO, COORD_NO}},
    {8, {COORD_B1, COORD_B2, COORD_B3, COORD_B4, COORD_B5, COORD_B6, COORD_B7, COORD_B8, COORD_NO, COORD_NO}},
    {8, {COORD_A7, COORD_B7, COORD_C7, COORD_D7, COORD_E7, COORD_F7, COORD_G7, COORD_H7, COORD_NO, COORD_NO}},
    {8, {COORD_G1, COORD_G2, COORD_G3, COORD_G4, COORD_G5, COORD_G6, COORD_G7, COORD_G8, COORD_NO, COORD_NO}},
    
    // 1 d6 + 2C + X
    {9, {COORD_B1, COORD_C1, COORD_D2, COORD_E3, COORD_G2, COORD_F4, COORD_G5, COORD_H6, COORD_H7, COORD_NO}},
    {9, {COORD_H2, COORD_H3, COORD_G4, COORD_F5, COORD_G7, COORD_E6, COORD_D7, COORD_C8, COORD_B8, COORD_NO}},
    {9, {COORD_G8, COORD_F8, COORD_E7, COORD_D6, COORD_B7, COORD_C5, COORD_B4, COORD_A3, COORD_A2, COORD_NO}},
    {9, {COORD_A7, COORD_A6, COORD_B5, COORD_C4, COORD_B2, COORD_D3, COORD_E2, COORD_F1, COORD_G1, COORD_NO}},

    // 2 hv3
    {8, {COORD_A3, COORD_B3, COORD_C3, COORD_D3, COORD_E3, COORD_F3, COORD_G3, COORD_H3, COORD_NO, COORD_NO}},
    {8, {COORD_C1, COORD_C2, COORD_C3, COORD_C4, COORD_C5, COORD_C6, COORD_C7, COORD_C8, COORD_NO, COORD_NO}},
    {8, {COORD_A6, COORD_B6, COORD_C6, COORD_D6, COORD_E6, COORD_F6, COORD_G6, COORD_H6, COORD_NO, COORD_NO}},
    {8, {COORD_F1, COORD_F2, COORD_F3, COORD_F4, COORD_F5, COORD_F6, COORD_F7, COORD_F8, COORD_NO, COORD_NO}},

    // 3 d7 + 2 corner
    {9, {COORD_A1, COORD_B1, COORD_C2, COORD_D3, COORD_E4, COORD_F5, COORD_G6, COORD_H7, COORD_H8, COORD_NO}},
    {9, {COORD_H1, COORD_H2, COORD_G3, COORD_F4, COORD_E5, COORD_D6, COORD_C7, COORD_B8, COORD_A8, COORD_NO}},
    {9, {COORD_H8, COORD_G8, COORD_F7, COORD_E6, COORD_D5, COORD_C4, COORD_B3, COORD_A2, COORD_A1, COORD_NO}},
    {9, {COORD_A8, COORD_A7, COORD_B6, COORD_C5, COORD_D4, COORD_E3, COORD_F2, COORD_G1, COORD_H1, COORD_NO}},

    // 4 hv4
    {8, {COORD_A4, COORD_B4, COORD_C4, COORD_D4, COORD_E4, COORD_F4, COORD_G4, COORD_H4, COORD_NO, COORD_NO}},
    {8, {COORD_D1, COORD_D2, COORD_D3, COORD_D4, COORD_D5, COORD_D6, COORD_D7, COORD_D8, COORD_NO, COORD_NO}},
    {8, {COORD_A5, COORD_B5, COORD_C5, COORD_D5, COORD_E5, COORD_F5, COORD_G5, COORD_H5, COORD_NO, COORD_NO}},
    {8, {COORD_E1, COORD_E2, COORD_E3, COORD_E4, COORD_E5, COORD_E6, COORD_E7, COORD_E8, COORD_NO, COORD_NO}},

    // 5 corner9
    {9, {COORD_A1, COORD_B1, COORD_C1, COORD_A2, COORD_B2, COORD_C2, COORD_A3, COORD_B3, COORD_C3, COORD_NO}},
    {9, {COORD_H1, COORD_G1, COORD_F1, COORD_H2, COORD_G2, COORD_F2, COORD_H3, COORD_G3, COORD_F3, COORD_NO}},
    {9, {COORD_A8, COORD_B8, COORD_C8, COORD_A7, COORD_B7, COORD_C7, COORD_A6, COORD_B6, COORD_C6, COORD_NO}},
    {9, {COORD_H8, COORD_G8, COORD_F8, COORD_H7, COORD_G7, COORD_F7, COORD_H6, COORD_G6, COORD_F6, COORD_NO}},

    // 6 d5 + 2X
    {7, {COORD_B2, COORD_D1, COORD_E2, COORD_F3, COORD_G4, COORD_H5, COORD_G7, COORD_NO, COORD_NO, COORD_NO}},
    {7, {COORD_G2, COORD_H4, COORD_G5, COORD_F6, COORD_E7, COORD_D8, COORD_B7, COORD_NO, COORD_NO, COORD_NO}},
    {7, {COORD_G7, COORD_E8, COORD_D7, COORD_C6, COORD_B5, COORD_A4, COORD_B2, COORD_NO, COORD_NO, COORD_NO}},
    {7, {COORD_B7, COORD_A5, COORD_B4, COORD_C3, COORD_D2, COORD_E1, COORD_G2, COORD_NO, COORD_NO, COORD_NO}},

    // 7 d8 + 2C
    {10, {COORD_A1, COORD_B2, COORD_C3, COORD_D4, COORD_E5, COORD_F6, COORD_G7, COORD_H8, COORD_A2, COORD_B1}},
    {10, {COORD_H8, COORD_G7, COORD_F6, COORD_E5, COORD_D4, COORD_C3, COORD_B2, COORD_A1, COORD_H7, COORD_G8}},
    {10, {COORD_H1, COORD_G2, COORD_F3, COORD_E4, COORD_D5, COORD_C6, COORD_B7, COORD_A8, COORD_H2, COORD_G1}},
    {10, {COORD_A8, COORD_B7, COORD_C6, COORD_D5, COORD_E4, COORD_F3, COORD_G2, COORD_H1, COORD_A7, COORD_B8}},
 
    // 8 edge + 2x
    {10, {COORD_B2, COORD_A1, COORD_B1, COORD_C1, COORD_D1, COORD_E1, COORD_F1, COORD_G1, COORD_H1, COORD_G2}},
    {10, {COORD_B2, COORD_A1, COORD_A2, COORD_A3, COORD_A4, COORD_A5, COORD_A6, COORD_A7, COORD_A8, COORD_B7}},
    {10, {COORD_B7, COORD_A8, COORD_B8, COORD_C8, COORD_D8, COORD_E8, COORD_F8, COORD_G8, COORD_H8, COORD_G7}},
    {10, {COORD_G2, COORD_H1, COORD_H2, COORD_H3, COORD_H4, COORD_H5, COORD_H6, COORD_H7, COORD_H8, COORD_G7}},

    // 9 triangle
    {10, {COORD_A1, COORD_B1, COORD_C1, COORD_D1, COORD_A2, COORD_B2, COORD_C2, COORD_A3, COORD_B3, COORD_A4}},
    {10, {COORD_H1, COORD_G1, COORD_F1, COORD_E1, COORD_H2, COORD_G2, COORD_F2, COORD_H3, COORD_G3, COORD_H4}},
    {10, {COORD_A8, COORD_B8, COORD_C8, COORD_D8, COORD_A7, COORD_B7, COORD_C7, COORD_A6, COORD_B6, COORD_A5}},
    {10, {COORD_H8, COORD_G8, COORD_F8, COORD_E8, COORD_H7, COORD_G7, COORD_F7, COORD_H6, COORD_G6, COORD_H5}},

    // 10 corner + block
    {10, {COORD_A1, COORD_C1, COORD_D1, COORD_E1, COORD_F1, COORD_H1, COORD_C2, COORD_D2, COORD_E2, COORD_F2}},
    {10, {COORD_A1, COORD_A3, COORD_A4, COORD_A5, COORD_A6, COORD_A8, COORD_B3, COORD_B4, COORD_B5, COORD_B6}},
    {10, {COORD_A8, COORD_C8, COORD_D8, COORD_E8, COORD_F8, COORD_H8, COORD_C7, COORD_D7, COORD_E7, COORD_F7}},
    {10, {COORD_H1, COORD_H3, COORD_H4, COORD_H5, COORD_H6, COORD_H8, COORD_G3, COORD_G4, COORD_G5, COORD_G6}},

    // 11 cross
    {10, {COORD_A1, COORD_B2, COORD_C3, COORD_D4, COORD_B1, COORD_C2, COORD_D3, COORD_A2, COORD_B3, COORD_C4}},
    {10, {COORD_H1, COORD_G2, COORD_F3, COORD_E4, COORD_G1, COORD_F2, COORD_E3, COORD_H2, COORD_G3, COORD_F4}},
    {10, {COORD_A8, COORD_B7, COORD_C6, COORD_D5, COORD_B8, COORD_C7, COORD_D6, COORD_A7, COORD_B6, COORD_C5}},
    {10, {COORD_H8, COORD_G7, COORD_F6, COORD_E5, COORD_G8, COORD_F7, COORD_E6, COORD_H7, COORD_G6, COORD_F5}},

    // 12 edge + y
    {10, {COORD_C2, COORD_A1, COORD_B1, COORD_C1, COORD_D1, COORD_E1, COORD_F1, COORD_G1, COORD_H1, COORD_F2}},
    {10, {COORD_B3, COORD_A1, COORD_A2, COORD_A3, COORD_A4, COORD_A5, COORD_A6, COORD_A7, COORD_A8, COORD_B6}},
    {10, {COORD_C7, COORD_A8, COORD_B8, COORD_C8, COORD_D8, COORD_E8, COORD_F8, COORD_G8, COORD_H8, COORD_F7}},
    {10, {COORD_G3, COORD_H1, COORD_H2, COORD_H3, COORD_H4, COORD_H5, COORD_H6, COORD_H7, COORD_H8, COORD_G6}},

    // 13 narrow triangle
    {10, {COORD_A1, COORD_B1, COORD_C1, COORD_D1, COORD_E1, COORD_A2, COORD_B2, COORD_A3, COORD_A4, COORD_A5}},
    {10, {COORD_H1, COORD_G1, COORD_F1, COORD_E1, COORD_D1, COORD_H2, COORD_G2, COORD_H3, COORD_H4, COORD_H5}},
    {10, {COORD_A8, COORD_B8, COORD_C8, COORD_D8, COORD_E8, COORD_A7, COORD_B7, COORD_A6, COORD_A5, COORD_A4}},
    {10, {COORD_H8, COORD_G8, COORD_F8, COORD_E8, COORD_D8, COORD_H7, COORD_G7, COORD_H6, COORD_H5, COORD_H4}},

    // 14 fish
    {10, {COORD_A1, COORD_B1, COORD_A2, COORD_B2, COORD_C2, COORD_D2, COORD_B3, COORD_C3, COORD_B4, COORD_D4}},
    {10, {COORD_H1, COORD_G1, COORD_H2, COORD_G2, COORD_F2, COORD_E2, COORD_G3, COORD_F3, COORD_G4, COORD_E4}},
    {10, {COORD_A8, COORD_B8, COORD_A7, COORD_B7, COORD_C7, COORD_D7, COORD_B6, COORD_C6, COORD_B5, COORD_D5}},
    {10, {COORD_H8, COORD_G8, COORD_H7, COORD_G7, COORD_F7, COORD_E7, COORD_G6, COORD_F6, COORD_G5, COORD_E5}},

    // 15 anvil
    {10, {COORD_C6, COORD_D6, COORD_D7, COORD_D8, COORD_C8, COORD_F8, COORD_E8, COORD_E7, COORD_E6, COORD_F6}},
    {10, {COORD_C3, COORD_C4, COORD_B4, COORD_A4, COORD_A3, COORD_A6, COORD_A5, COORD_B5, COORD_C5, COORD_C6}},
    {10, {COORD_F3, COORD_E3, COORD_E2, COORD_E1, COORD_F1, COORD_C1, COORD_D1, COORD_D2, COORD_D3, COORD_C3}},
    {10, {COORD_F6, COORD_F5, COORD_G5, COORD_H5, COORD_H6, COORD_H3, COORD_H4, COORD_G4, COORD_F4, COORD_F3}}
};

constexpr Coord_to_feature coord_to_feature[HW2] = {
    {15, {{12, P30}, {14, P38}, {23, P38}, {28, P32}, {29, P39}, {34, P31}, {35, P31}, {39, P39}, {42, P34}, {43, P34}, {47, P39}, {50, P31}, {51, P31}, {55, P39}, {59, P39}}}, // COORD_H8
    {11, {{ 3, P30}, { 6, P38}, {14, P37}, {23, P37}, {29, P30}, {34, P32}, {39, P38}, {47, P35}, {50, P32}, {55, P38}, {59, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_G8
    { 9, {{ 6, P37}, {11, P30}, {23, P36}, {34, P33}, {39, P37}, {42, P35}, {50, P33}, {55, P37}, {60, P34}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F8
    { 9, {{19, P30}, {26, P35}, {34, P34}, {39, P36}, {42, P36}, {50, P34}, {54, P35}, {55, P36}, {60, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E8
    { 9, {{17, P30}, {25, P31}, {34, P35}, {38, P36}, {42, P37}, {50, P35}, {54, P36}, {55, P35}, {60, P36}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D8
    { 9, {{ 5, P31}, { 9, P30}, {22, P36}, {34, P36}, {38, P37}, {42, P38}, {50, P36}, {54, P37}, {60, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C8
    {11, {{ 1, P30}, { 5, P30}, {13, P31}, {22, P37}, {31, P30}, {34, P37}, {38, P38}, {46, P35}, {50, P37}, {54, P38}, {58, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_B8
    {15, {{13, P30}, {15, P38}, {22, P38}, {30, P32}, {31, P39}, {33, P31}, {34, P38}, {38, P39}, {41, P34}, {42, P39}, {46, P39}, {49, P31}, {50, P38}, {54, P39}, {58, P39}}}, // COORD_A8
    {11, {{ 2, P30}, { 4, P30}, {12, P31}, {23, P35}, {29, P31}, {35, P32}, {39, P35}, {47, P32}, {51, P32}, {55, P34}, {59, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_H7
    {14, {{ 2, P31}, { 3, P31}, { 5, P34}, {23, P34}, {24, P30}, {26, P36}, {28, P33}, {29, P38}, {34, P30}, {35, P30}, {39, P34}, {47, P38}, {55, P33}, {59, P36}, { 0, PNO}}}, // COORD_G7
    { 9, {{ 2, P32}, {11, P31}, {14, P36}, {23, P33}, {39, P33}, {42, P30}, {47, P34}, {50, P30}, {59, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F7
    { 7, {{ 2, P33}, { 6, P36}, {19, P31}, {25, P32}, {42, P31}, {59, P34}, {60, P32}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E7
    { 7, {{ 2, P34}, { 5, P32}, {17, P31}, {26, P34}, {42, P32}, {58, P34}, {60, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D7
    { 9, {{ 2, P35}, { 9, P31}, {13, P32}, {22, P33}, {38, P33}, {42, P33}, {46, P34}, {50, P39}, {58, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C7
    {14, {{ 1, P31}, { 2, P36}, { 6, P34}, {22, P34}, {25, P30}, {27, P36}, {30, P33}, {31, P38}, {33, P30}, {34, P39}, {38, P34}, {46, P38}, {54, P33}, {58, P36}, { 0, PNO}}}, // COORD_B7
    {11, {{ 2, P37}, { 7, P38}, {15, P37}, {22, P35}, {31, P31}, {33, P32}, {38, P35}, {46, P32}, {49, P32}, {54, P34}, {58, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_A7
    { 9, {{ 4, P31}, {10, P30}, {23, P32}, {35, P33}, {39, P32}, {43, P35}, {51, P33}, {55, P32}, {63, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_H6
    { 9, {{ 3, P32}, {10, P31}, {12, P32}, {23, P31}, {39, P31}, {43, P30}, {47, P31}, {51, P30}, {59, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_G6
    {10, {{10, P32}, {11, P32}, {23, P30}, {25, P33}, {28, P34}, {29, P37}, {47, P37}, {59, P32}, {60, P30}, {63, P39}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F6
    { 6, {{ 5, P33}, {10, P33}, {14, P35}, {19, P32}, {47, P33}, {60, P31}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E6
    { 6, {{ 6, P35}, {10, P34}, {13, P33}, {17, P32}, {46, P33}, {60, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D6
    {10, {{ 9, P32}, {10, P35}, {22, P30}, {26, P33}, {30, P34}, {31, P37}, {46, P37}, {58, P32}, {60, P39}, {61, P30}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C6
    { 9, {{ 1, P32}, {10, P36}, {15, P36}, {22, P31}, {38, P31}, {41, P30}, {46, P31}, {49, P30}, {58, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_B6
    { 9, {{ 7, P37}, {10, P37}, {22, P32}, {33, P33}, {38, P32}, {41, P35}, {49, P33}, {54, P32}, {61, P34}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_A6
    { 9, {{18, P30}, {24, P31}, {35, P34}, {39, P30}, {43, P36}, {51, P34}, {53, P30}, {55, P31}, {63, P36}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_H5
    { 7, {{ 3, P33}, { 4, P32}, {18, P31}, {25, P34}, {43, P31}, {59, P31}, {63, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_G5
    { 6, {{ 5, P35}, {11, P33}, {12, P33}, {18, P32}, {47, P30}, {63, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F5
    { 7, {{13, P34}, {18, P33}, {19, P33}, {28, P35}, {29, P36}, {47, P36}, {59, P30}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E5
    { 7, {{14, P34}, {17, P33}, {18, P34}, {30, P35}, {31, P36}, {46, P36}, {58, P30}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D5
    { 6, {{ 6, P33}, { 9, P33}, {15, P35}, {18, P35}, {46, P30}, {61, P31}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C5
    { 7, {{ 1, P33}, { 7, P36}, {18, P36}, {26, P32}, {41, P31}, {58, P31}, {61, P32}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_B5
    { 9, {{18, P37}, {27, P35}, {33, P34}, {38, P30}, {41, P36}, {49, P34}, {52, P30}, {54, P31}, {61, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_A5
    { 9, {{16, P30}, {25, P35}, {35, P35}, {37, P30}, {43, P37}, {51, P35}, {53, P31}, {55, P30}, {63, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_H4
    { 7, {{ 3, P34}, { 5, P36}, {16, P31}, {24, P32}, {43, P32}, {57, P31}, {63, P32}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_G4
    { 6, {{ 4, P33}, {11, P34}, {13, P35}, {16, P32}, {45, P30}, {63, P31}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F4
    { 7, {{12, P34}, {16, P33}, {19, P34}, {30, P36}, {31, P35}, {45, P36}, {57, P30}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E4
    { 7, {{15, P34}, {16, P34}, {17, P34}, {28, P36}, {29, P35}, {44, P36}, {56, P30}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D4
    { 6, {{ 7, P35}, { 9, P34}, {14, P33}, {16, P35}, {44, P30}, {61, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C4
    { 7, {{ 1, P34}, { 6, P32}, {16, P36}, {27, P34}, {41, P32}, {56, P31}, {61, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_B4
    { 9, {{16, P37}, {26, P31}, {33, P35}, {36, P30}, {41, P37}, {49, P35}, {52, P31}, {54, P30}, {61, P36}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_A4
    { 9, {{ 5, P37}, { 8, P30}, {21, P32}, {35, P36}, {37, P32}, {43, P38}, {51, P36}, {53, P32}, {63, P34}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_H3
    { 9, {{ 3, P35}, { 8, P31}, {13, P36}, {21, P31}, {37, P31}, {43, P33}, {45, P31}, {51, P39}, {57, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_G3
    {10, {{ 8, P32}, {11, P35}, {21, P30}, {24, P33}, {30, P37}, {31, P34}, {45, P37}, {57, P32}, {62, P39}, {63, P30}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F3
    { 6, {{ 4, P35}, { 8, P33}, {15, P33}, {19, P35}, {45, P33}, {62, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E3
    { 6, {{ 7, P33}, { 8, P34}, {12, P35}, {17, P35}, {44, P33}, {62, P31}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D3
    {10, {{ 8, P35}, { 9, P35}, {20, P30}, {27, P33}, {28, P37}, {29, P34}, {44, P37}, {56, P32}, {61, P39}, {62, P30}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C3
    { 9, {{ 1, P35}, { 8, P36}, {14, P32}, {20, P31}, {36, P31}, {41, P33}, {44, P31}, {49, P39}, {56, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_B3
    { 9, {{ 6, P31}, { 8, P37}, {20, P32}, {33, P36}, {36, P32}, {41, P38}, {49, P36}, {52, P32}, {61, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_A3
    {11, {{ 0, P30}, { 5, P38}, {13, P37}, {21, P35}, {30, P31}, {35, P37}, {37, P35}, {45, P32}, {51, P37}, {53, P34}, {57, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_H2
    {14, {{ 0, P31}, { 3, P36}, { 4, P34}, {21, P34}, {25, P36}, {27, P30}, {30, P38}, {31, P33}, {32, P30}, {35, P39}, {37, P34}, {45, P38}, {53, P33}, {57, P36}, { 0, PNO}}}, // COORD_G2
    { 9, {{ 0, P32}, {11, P36}, {15, P32}, {21, P33}, {37, P33}, {40, P30}, {45, P34}, {48, P30}, {57, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F2
    { 7, {{ 0, P33}, { 7, P32}, {19, P36}, {24, P34}, {40, P31}, {57, P34}, {62, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E2
    { 7, {{ 0, P34}, { 4, P36}, {17, P36}, {27, P32}, {40, P32}, {56, P34}, {62, P32}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D2
    { 9, {{ 0, P35}, { 9, P36}, {12, P36}, {20, P33}, {36, P33}, {40, P33}, {44, P34}, {48, P39}, {56, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C2
    {14, {{ 0, P36}, { 1, P36}, { 7, P34}, {20, P34}, {24, P36}, {26, P30}, {28, P38}, {29, P33}, {32, P39}, {33, P39}, {36, P34}, {44, P38}, {52, P33}, {56, P36}, { 0, PNO}}}, // COORD_B2
    {11, {{ 0, P37}, { 6, P30}, {14, P31}, {20, P35}, {28, P31}, {33, P37}, {36, P35}, {44, P32}, {49, P37}, {52, P34}, {56, P37}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_A2
    {15, {{13, P38}, {15, P30}, {21, P38}, {30, P39}, {31, P32}, {32, P31}, {35, P38}, {37, P39}, {40, P34}, {43, P39}, {45, P39}, {48, P31}, {51, P38}, {53, P39}, {57, P39}}}, // COORD_H1
    {11, {{ 3, P37}, { 7, P30}, {15, P31}, {21, P37}, {30, P30}, {32, P32}, {37, P38}, {45, P35}, {48, P32}, {53, P38}, {57, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_G1
    { 9, {{ 7, P31}, {11, P37}, {21, P36}, {32, P33}, {37, P37}, {40, P35}, {48, P33}, {53, P37}, {62, P35}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_F1
    { 9, {{19, P37}, {27, P31}, {32, P34}, {37, P36}, {40, P36}, {48, P34}, {52, P35}, {53, P36}, {62, P36}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_E1
    { 9, {{17, P37}, {24, P35}, {32, P35}, {36, P36}, {40, P37}, {48, P35}, {52, P36}, {53, P35}, {62, P33}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_D1
    { 9, {{ 4, P37}, { 9, P37}, {20, P36}, {32, P36}, {36, P37}, {40, P38}, {48, P36}, {52, P37}, {62, P34}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_C1
    {11, {{ 1, P37}, { 4, P38}, {12, P37}, {20, P37}, {28, P30}, {32, P37}, {36, P38}, {44, P35}, {48, P37}, {52, P38}, {56, P38}, { 0, PNO}, { 0, PNO}, { 0, PNO}, { 0, PNO}}}, // COORD_B1
    {15, {{12, P38}, {14, P30}, {20, P38}, {28, P39}, {29, P32}, {32, P38}, {33, P38}, {36, P39}, {40, P39}, {41, P39}, {44, P39}, {48, P38}, {49, P38}, {52, P39}, {56, P39}}}  // COORD_A1
};

constexpr int pattern_starts[N_PATTERNS] = {
    1, 6562, 26245, 32806,              // features[0] h2, d6+2C+X, h3, d7+2corner (from 0)
    1, 6562,                            // features[1] h4, corner9 (from PATTERN4_START_IDX)
    1, 2188,                            // features[1] d5+2X, d8+2C (from PATTERN6_START_IDX)
    139969, 199018, 258067, 317116,     // features[2] (from 0)
    376165, 435214, 494263, 553312      // features[3] (from 0)
};

constexpr int pattern_sizes[N_PATTERNS] = {
    8, 9, 8, 9,
    8, 9, 7, 10,
    10, 10, 10, 10,
    10, 10, 10, 10
};
#endif

/*
    @brief constants used for evaluation function with SIMD
*/
__m256i eval_lower_mask;
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
__m256i feature_to_coord_simd_mul[N_EVAL_VECTORS][MAX_PATTERN_CELLS - 1];
__m256i feature_to_coord_simd_cell[N_EVAL_VECTORS][MAX_PATTERN_CELLS][2];
#endif
__m256i coord_to_feature_simd[HW2][N_EVAL_VECTORS];
#ifdef EGAROUCID_LARGE_PAGES_EVAL
__m256i (*eval_move_unflipped_16bit)[N_SIMD_EVAL_FEATURE_GROUP][N_EVAL_VECTORS] = nullptr; // N_16BIT rows in large pages, allocated by evaluate_init
#else
__m256i eval_move_unflipped_16bit[N_16BIT][N_SIMD_EVAL_FEATURE_GROUP][N_EVAL_VECTORS];
#endif
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
Eval_features eval_empty_features;
__m256i eval_simd_offsets_simple[N_EVAL_VECTORS_SIMPLE]; // 16bit * 16 * N
__m256i eval_simd_offsets_comp[N_EVAL_VECTORS_COMP * 2]; // 32bit * 8 * N
#endif


/*
    @brief evaluation parameters
*/
// normal
#ifdef EGAROUCID_LARGE_PAGES_EVAL
int16_t (*pattern_arr)[N_PATTERN_PARAMS] = nullptr; // N_PHASES rows in large pages, allocated by load_eval_file
#else
int16_t pattern_arr[N_PHASES][N_PATTERN_PARAMS];
#endif
int16_t eval_num_arr[N_PHASES][MAX_STONE_NUM];
#if !USE_DIM0_ONLY_EVALUATION
// Dim0 static evaluation used only for move ordering.
int16_t pattern_move_ordering_mid_dim0_arr[N_PHASES][N_PATTERN_PARAMS];
int16_t eval_move_ordering_mid_dim0_num_arr[N_PHASES][MAX_STONE_NUM];
#endif
// move ordering evaluation
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
int16_t pattern_move_ordering_end_arr[N_PATTERN_PARAMS_MO_END_ALLOC];
#else
int16_t pattern_move_ordering_end_arr[N_PATTERN_PARAMS_MO_END];
#endif

#if !USE_DIM0_ONLY_EVALUATION
#include "evaluate_fm.hpp"
#endif


#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
__m256i eval_index_complement[N_EVAL_VECTORS];
__m256i eval_index_complement_with_move[HW2][N_EVAL_VECTORS];
__m256i eval_move_flipped_16bit[N_16BIT][N_SIMD_EVAL_FEATURE_GROUP][N_EVAL_VECTORS];
#endif

inline bool eval_use_ternary_complement() {
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    return false;
#elif USE_DIM0_ONLY_EVALUATION
    return true;
#else
    return !eval_fm_enabled;
#endif
}

#ifdef EGAROUCID_NNUE_REUSE16
// A feature lane already contains the native row. Its constant also cancels
// the offset embedded in the first two vectors by pre_calculate_eval_constant.
inline __m256i eval_lane_offset_nnue_simd[N_EVAL_VECTORS * 2];

inline bool reorder_nnue_feature_rows() {
    struct RowTable { int8_t *data; int width; };
    std::vector<RowTable> tables;
    auto add_network = [&](nnue::Weights &w) {
        if (!w.ft8) {
            std::cerr << "[ERROR] [FATAL] shared NNUE rows require an int8 residual network" << std::endl;
            return false;
        }
        tables.push_back({w.ft8, w.W});
        return true;
    };
    if (!add_network(nnue::weights)) return false;
#ifdef EGAROUCID_NNUE_HAS_LARGE
    if (!add_network(nnue::weights_large)) return false;
#endif
#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
    if (!add_network(nnue::uncertainty_weights)) return false;
#endif
#ifdef EGAROUCID_NNUE_MPC_DUAL
    if (nnue::uhead.n_private)
        tables.push_back({nnue::uhead.private_rows, nnue::uhead.n_private});
#endif
    const int digits[3] = {1, eval_use_ternary_complement() ? 0 : 2, eval_use_ternary_complement() ? 2 : 0};
    alignas(32) int offsets[NNUE_N_INSTANCES];
    for (int p = 0; p < N_PATTERNS; ++p) {
        const int size = pow3[nnue_patterns[p].size];
        const int start = nnue_patterns[p].offset;
        std::vector<uint16_t> source(size);
        for (int j = 0; j < 4; ++j) {
            const int i = 4 * p + j;
            const auto &layout = feature_to_coord[i];
            int places[10];
            for (int k = 0; k < layout.n_cells; ++k) {
                places[k] = nnue::square_table[layout.cells[layout.n_cells - 1 - k]].u[i];
                if (!places[k]) {
                    std::cerr << "[ERROR] [FATAL] NNUE pattern square mismatch at placement " << i << std::endl;
                    return false;
                }
            }
            // set_epi16 stores the 16 production placements in reverse order.
            offsets[i ^ 15] = start - (i < 16 * N_EVAL_VECTORS_SIMPLE ? pattern_starts[p] : 0);
            for (int row = 0; row < size; ++row) {
                int old = 0, x = row;
                for (int k = 0; k < layout.n_cells; ++k, x /= 3) old += digits[x % 3] * places[k];
                if (j == 0) source[row] = static_cast<uint16_t>(old);
                // Some placements reflect the base shape. Only shared (folded)
                // rows with identical trained bytes can occupy the same slot.
                if (old != source[row]) {
                    for (const auto &t : tables) {
                        const auto *base = t.data + size_t(start) * t.width;
                        if (std::memcmp(base + size_t(old) * t.width, base + size_t(source[row]) * t.width, t.width)) {
                            std::cerr << "[ERROR] [FATAL] asymmetric NNUE weights at pattern " << p << " row " << row << std::endl;
                            return false;
                        }
                    }
                }
            }
        }
        for (const auto &t : tables) {
            auto *base = t.data + size_t(start) * t.width;
            std::vector<int8_t> old(base, base + size_t(size) * t.width);
            for (int row = 0; row < size; ++row)
                std::memcpy(base + size_t(row) * t.width, old.data() + size_t(source[row]) * t.width, t.width);
        }
    }
    for (int k = 0; k < N_EVAL_VECTORS * 2; ++k)
        eval_lane_offset_nnue_simd[k] = _mm256_load_si256((const __m256i *)&offsets[8*k]);
    return true;
}

inline void nnue_rows_from_board(uint64_t player, uint64_t opponent, int *rows);
#endif

// Serialized ordinary patterns use player=0, opponent=1, empty=2. SIMD
// complements use player=0, opponent=2, empty=1. Permute on every load so
// reinitialization and separately loaded move-ordering tables remain valid.
inline void permute_eval_table(int16_t *table, bool mo_end = false) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (!eval_use_ternary_complement()) return;
    uint16_t swapped[P310];
    swapped[0] = 0;
    constexpr int digit[3] = {0, 2, 1};
    for (int i = 1; i < P310; ++i) swapped[i] = 3 * swapped[i / 3] + digit[i % 3];
    int offset = 1;
    for (int pattern = 0; pattern < N_PATTERNS; ++pattern) {
        const int size = pow3[feature_to_coord[4 * pattern].n_cells];
        if (!mo_end || (offset > SHIFT_EVAL_MO_END && offset + size <= SHIFT_EVAL_MO_END + N_PATTERN_PARAMS_MO_END)) {
            int16_t *rows = table + offset - (mo_end ? SHIFT_EVAL_MO_END : 0);
            for (int i = 0; i < size; ++i) if (i < swapped[i]) std::swap(rows[i], rows[swapped[i]]);
        }
        offset += size;
    }
#endif
}

inline bool load_eval_file(const char* file, bool show_log) {
    if (show_log) {
        std::cerr << "evaluation file " << file << std::endl;
    }
    bool failed = false;
#if USE_DIM0_ONLY_EVALUATION
    std::vector<int16_t> unzipped_params = load_unzip_egev2(file, show_log, &failed);
    if (failed) {
        return false;
    }
#else
    bool fm_file = false;
    std::vector<int16_t> unzipped_params;
    load_eval_fm_file(file, show_log, &unzipped_params, &failed, &fm_file);
    if (failed) {
        return false;
    }
    if (!fm_file) {
        unzipped_params = load_unzip_egev2(file, show_log, &failed);
        eval_fm_disable();
        if (failed) {
            return false;
        }
    }
#endif
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    if (unzipped_params.size() != (size_t)N_PHASES * (N_PATTERN_PARAMS_RAW + MAX_STONE_NUM)) {
        std::cerr << "[ERROR] [FATAL] evaluation file " << file << " has " << unzipped_params.size() << " parameters, the NNUE pattern layout needs "
                  << (size_t)N_PHASES * (N_PATTERN_PARAMS_RAW + MAX_STONE_NUM) << std::endl;
        return false;
    }
#endif
#ifdef EGAROUCID_LARGE_PAGES_EVAL
    // zero-filled like the static array of the normal build
    if (pattern_arr == nullptr) {
        pattern_arr = static_cast<int16_t (*)[N_PATTERN_PARAMS]>(
            large_page_alloc(sizeof(int16_t) * N_PHASES * N_PATTERN_PARAMS, "evaluation table"));
    }
#endif
    const size_t n_params_expected = (size_t)N_PHASES * (N_PATTERN_PARAMS_RAW + MAX_STONE_NUM);
    if (unzipped_params.size() < n_params_expected) {
        std::cerr << "[ERROR] [FATAL] evaluation file broken. " << unzipped_params.size() << " elems found, " << n_params_expected << " elems expected" << std::endl;
        return false;
    }
    size_t param_idx = 0;
    for (int phase_idx = 0; phase_idx < N_PHASES; ++phase_idx) {
        pattern_arr[phase_idx][0] = 0; // memory bound
        std::memcpy(pattern_arr[phase_idx] + 1, &unzipped_params[param_idx], sizeof(short) * N_PATTERN_PARAMS_RAW);
        param_idx += N_PATTERN_PARAMS_RAW;
        std::memcpy(eval_num_arr[phase_idx], &unzipped_params[param_idx], sizeof(short) * MAX_STONE_NUM);
        param_idx += MAX_STONE_NUM;
    }
    // check max value
    for (int phase_idx = 0; phase_idx < N_PHASES; ++phase_idx) {
        for (int i = 1; i < N_PATTERN_PARAMS; ++i) {
            if (pattern_arr[phase_idx][i] < -SIMD_EVAL_MAX_VALUE) {
                std::cerr << "[ERROR] evaluation value too low. you can ignore this error. phase " << phase_idx << " index " << i << " found " << pattern_arr[phase_idx][i] << std::endl;
                pattern_arr[phase_idx][i] = -SIMD_EVAL_MAX_VALUE;
            }
            if (pattern_arr[phase_idx][i] > SIMD_EVAL_MAX_VALUE) {
                std::cerr << "[ERROR] evaluation value too high. you can ignore this error. phase " << phase_idx << " index " << i << " found " << pattern_arr[phase_idx][i] << std::endl;
                pattern_arr[phase_idx][i] = SIMD_EVAL_MAX_VALUE;
            }
            pattern_arr[phase_idx][i] += SIMD_EVAL_MAX_VALUE;
        }
    }
    for (int phase = 0; phase < N_PHASES; ++phase) permute_eval_table(pattern_arr[phase]);
    return true;
}

inline bool load_eval_move_ordering_end_file(const char* file, bool show_log) {
    if (show_log) {
        std::cerr << "evaluation for move ordering end file " << file << std::endl;
    }
    FILE* fp;
    if (!file_open(&fp, file, "rb")) {
        std::cerr << "[ERROR] [FATAL] can't open eval " << file << std::endl;
        return false;
    }
    pattern_move_ordering_end_arr[0] = 0; // memory bound
    if (fread(pattern_move_ordering_end_arr + 1, 2, N_PATTERN_PARAMS_MO_END - 1, fp) < N_PATTERN_PARAMS_MO_END - 1) {
        std::cerr << "[ERROR] [FATAL] evaluation file for move ordering end broken" << std::endl;
        fclose(fp);
        return false;
    }
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    char extra;
    if (fread(&extra, 1, 1, fp) == 1) {
        std::cerr << "[ERROR] [FATAL] evaluation file for move ordering end " << file << " is larger than the table of its 4 NNUE patterns" << std::endl;
        fclose(fp);
        return false;
    }
#endif
    // check max value
    for (int i = 1; i < N_PATTERN_PARAMS_MO_END; ++i) {
        if (pattern_move_ordering_end_arr[i] < -SIMD_EVAL_MAX_VALUE_MO_END) {
            std::cerr << "[ERROR] evaluation value too low. you can ignore this error. index " << i << " found " << pattern_move_ordering_end_arr[i] << std::endl;
            pattern_move_ordering_end_arr[i] = -SIMD_EVAL_MAX_VALUE_MO_END;
        }
        if (pattern_move_ordering_end_arr[i] > SIMD_EVAL_MAX_VALUE_MO_END) {
            std::cerr << "[ERROR] evaluation value too high. you can ignore this error. index " << i << " found " << pattern_move_ordering_end_arr[i] << std::endl;
            pattern_move_ordering_end_arr[i] = SIMD_EVAL_MAX_VALUE_MO_END;
        }
        pattern_move_ordering_end_arr[i] += SIMD_EVAL_MAX_VALUE_MO_END;
    }
    permute_eval_table(pattern_move_ordering_end_arr, true);
    return true;
}

#if !USE_DIM0_ONLY_EVALUATION
inline bool load_eval_move_ordering_mid_dim0_file(const char* file, bool show_log) {
    if (show_log) {
        std::cerr << "Dim0 evaluation for move ordering file " << file << std::endl;
    }
    bool failed = false;
    std::vector<int16_t> unzipped_params = load_unzip_egev2(file, show_log, &failed);
    if (failed) {
        return false;
    }
    const size_t n_params_expected = (size_t)N_PHASES * (N_PATTERN_PARAMS_RAW + MAX_STONE_NUM);
    if (unzipped_params.size() < n_params_expected) {
        std::cerr << "[ERROR] [FATAL] evaluation file broken. " << unzipped_params.size() << " elems found, " << n_params_expected << " elems expected" << std::endl;
        return false;
    }
    size_t param_idx = 0;
    for (int phase_idx = 0; phase_idx < N_PHASES; ++phase_idx) {
        pattern_move_ordering_mid_dim0_arr[phase_idx][0] = 0;
        std::memcpy(pattern_move_ordering_mid_dim0_arr[phase_idx] + 1, &unzipped_params[param_idx], sizeof(short) * N_PATTERN_PARAMS_RAW);
        param_idx += N_PATTERN_PARAMS_RAW;
        std::memcpy(eval_move_ordering_mid_dim0_num_arr[phase_idx], &unzipped_params[param_idx], sizeof(short) * MAX_STONE_NUM);
        param_idx += MAX_STONE_NUM;
    }
    for (int phase_idx = 0; phase_idx < N_PHASES; ++phase_idx) {
        for (int i = 1; i < N_PATTERN_PARAMS; ++i) {
            if (pattern_move_ordering_mid_dim0_arr[phase_idx][i] < -SIMD_EVAL_MAX_VALUE) {
                pattern_move_ordering_mid_dim0_arr[phase_idx][i] = -SIMD_EVAL_MAX_VALUE;
            }
            if (pattern_move_ordering_mid_dim0_arr[phase_idx][i] > SIMD_EVAL_MAX_VALUE) {
                pattern_move_ordering_mid_dim0_arr[phase_idx][i] = SIMD_EVAL_MAX_VALUE;
            }
            pattern_move_ordering_mid_dim0_arr[phase_idx][i] += SIMD_EVAL_MAX_VALUE;
        }
    }
    for (int phase = 0; phase < N_PHASES; ++phase) permute_eval_table(pattern_move_ordering_mid_dim0_arr[phase]);
    return true;
}
#endif

#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
// cell (x, y) mapped by symmetry s of src/tools/nnue/nnue_patterns.py
inline void eval_nnue_symmetry(int s, int x, int y, int *nx, int *ny) {
    switch (s) {
        case 0: *nx = x; *ny = y; break;
        case 1: *nx = 7 - x; *ny = y; break;
        case 2: *nx = x; *ny = 7 - y; break;
        case 3: *nx = 7 - x; *ny = 7 - y; break;
        case 4: *nx = y; *ny = x; break;
        case 5: *nx = 7 - y; *ny = 7 - x; break;
        case 6: *nx = 7 - y; *ny = x; break;
        default: *nx = y; *ny = 7 - x; break;
    }
}

inline __m256i eval_lanes_set(const int32_t *v8) {
    return _mm256_loadu_si256((const __m256i*)v8);
}

inline void pre_calculate_eval_constant() {
    // lane order: the move ordering end patterns' instances in lanes 32-47, the others in NNUE order
    {
        bool mo_end[NNUE_N_PATTERNS] = {};
        for (const int p : EVAL_MO_END_PATTERNS) {
            if (p < 0 || p >= NNUE_N_PATTERNS || mo_end[p]) {
                std::cerr << "[ERROR] [FATAL] EGAROUCID_EVAL_MO_END_PATTERNS must be 4 distinct NNUE pattern ids" << std::endl;
                std::exit(1);
            }
            mo_end[p] = true;
        }
        int n_mo_instances = 0;
        for (int i = 0; i < NNUE_N_INSTANCES; ++i) n_mo_instances += mo_end[nnue_instances[i].pattern];
        if (n_mo_instances != 16) {
            std::cerr << "[ERROR] [FATAL] the move ordering end patterns must have 16 instances, found " << n_mo_instances << std::endl;
            std::exit(1);
        }
        int n_mo = 0, n_other = 0;
        for (int i = 0; i < NNUE_N_INSTANCES; ++i) {
            if (mo_end[nnue_instances[i].pattern]) {
                eval_lane_instance[32 + n_mo++] = i;
            } else {
                eval_lane_instance[n_other < 32 ? n_other : n_other + 16] = i;
                ++n_other;
            }
        }
    }
    // W(square) per lane: the instance reads the board mapped by inv_sym through the pattern mask, and the
    // k-th mask bit (ascending) weighs 3^k
    std::memset(eval_lane_square_weight, 0, sizeof(eval_lane_square_weight));
    for (int lane = 0; lane < CEIL_N_PATTERN_FEATURES; ++lane) {
        const Nnue_instance &in = nnue_instances[eval_lane_instance[lane]];
        const uint64_t mask = nnue_patterns[in.pattern].mask;
        for (int b = 0; b < HW2; ++b) {
            const int x = (63 - b) % 8, y = (63 - b) / 8;
            int nx, ny;
            eval_nnue_symmetry(in.inv_sym, x, y, &nx, &ny);
            const int bb = 63 - (8 * ny + nx);
            if ((mask >> bb) & 1) {
                const int k = pop_count_ull(mask & ((1ULL << bb) - 1));
                int p3 = 1;
                for (int j = 0; j < k; ++j) p3 *= 3;
                eval_lane_square_weight[b][lane] = (uint16_t)p3;
            }
        }
    }
    {
        alignas(32) int32_t off[CEIL_N_PATTERN_FEATURES], off_nnue[CEIL_N_PATTERN_FEATURES], off_mo[16];
        int mo_start[NNUE_N_PATTERNS] = {};
        int mo_rows = 0;
        for (const int p : EVAL_MO_END_PATTERNS) {
            mo_start[p] = mo_rows;
            int r = 1;
            for (int k = 0; k < nnue_patterns[p].size; ++k) r *= 3;
            mo_rows += r;
        }
        for (int lane = 0; lane < CEIL_N_PATTERN_FEATURES; ++lane) {
            const int p = nnue_instances[eval_lane_instance[lane]].pattern;
            off_nnue[lane] = nnue_patterns[p].offset;
            off[lane] = 1 + nnue_patterns[p].offset;
            if (32 <= lane && lane < 48) off_mo[lane - 32] = 1 + mo_start[p];
        }
        for (int k = 0; k < N_EVAL_VECTORS * 2; ++k) {
            eval_lane_offset_simd[k] = eval_lanes_set(off + 8 * k);
            eval_lane_offset_nnue_simd[k] = eval_lanes_set(off_nnue + 8 * k);
        }
        eval_lane_offset_mo_end_simd[0] = eval_lanes_set(off_mo);
        eval_lane_offset_mo_end_simd[1] = eval_lanes_set(off_mo + 8);
    }
    // coord_to_feature_simd: -2 W, so that eval_move's subtraction adds the placed disc (0 -> 2)
    for (int cell = 0; cell < HW2; ++cell) {
        alignas(32) int16_t c2f[CEIL_N_PATTERN_FEATURES];
        for (int lane = 0; lane < CEIL_N_PATTERN_FEATURES; ++lane) c2f[lane] = (int16_t)(-2 * eval_lane_square_weight[cell][lane]);
        for (int v = 0; v < N_EVAL_VECTORS; ++v) coord_to_feature_simd[cell][v] = _mm256_load_si256((const __m256i*)(c2f + 16 * v));
    }
    for (int bits = 0; bits < N_16BIT; ++bits) {
        for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group) {
            alignas(32) uint16_t sum[CEIL_N_PATTERN_FEATURES] = {};
            for (int cell = 0; cell < N_SIMD_EVAL_FEATURE_CELLS; ++cell) {
                if (1 & (bits >> cell)) {
                    const int global_cell = group * N_SIMD_EVAL_FEATURE_CELLS + cell;
                    for (int lane = 0; lane < CEIL_N_PATTERN_FEATURES; ++lane) sum[lane] += eval_lane_square_weight[global_cell][lane];
                }
            }
            for (int v = 0; v < N_EVAL_VECTORS; ++v) eval_move_unflipped_16bit[bits][group][v] = _mm256_load_si256((const __m256i*)(sum + 16 * v));
        }
    }
    eval_lower_mask = _mm256_set1_epi32(0x0000FFFF);
}

// lane values of a board from scratch (reference for the incremental updates)
inline void eval_lanes_from_board(uint64_t player, uint64_t opponent, uint16_t lanes[CEIL_N_PATTERN_FEATURES]) {
    for (int lane = 0; lane < CEIL_N_PATTERN_FEATURES; ++lane) {
        int v = 0;
        for (int b = 0; b < HW2; ++b) {
            v += eval_lane_square_weight[b][lane] * ((int)((player >> b) & 1) + 2 * (int)((opponent >> b) & 1));
        }
        lanes[lane] = (uint16_t)v;
    }
}
#else
inline void pre_calculate_eval_constant() {
    { // calc_eval_features initialization
        int16_t f2c[16];
        for (int i = 0; i < N_EVAL_VECTORS; ++i) {
            for (int j = 0; j < MAX_PATTERN_CELLS - 1; ++j) {
                for (int k = 0; k < 16; ++k) {
                    f2c[k] = (j < feature_to_coord[i * 16 + k].n_cells - 1) ? 3 : 1;
                }
                feature_to_coord_simd_mul[i][j] = _mm256_set_epi16(
                    f2c[0], f2c[1], f2c[2], f2c[3], 
                    f2c[4], f2c[5], f2c[6], f2c[7], 
                    f2c[8], f2c[9], f2c[10], f2c[11], 
                    f2c[12], f2c[13], f2c[14], f2c[15]
                );
            }
        }
        int32_t f2c32[8];
        for (int i = 0; i < N_EVAL_VECTORS; ++i) {
            for (int j = 0; j < MAX_PATTERN_CELLS; ++j) {
                for (int k = 0; k < 8; ++k) {
                    f2c32[k] = feature_to_coord[i * 16 + k * 2 + 1].cells[j];
                }
                feature_to_coord_simd_cell[i][j][0] = _mm256_set_epi32(
                    f2c32[0], f2c32[1], f2c32[2], f2c32[3], 
                    f2c32[4], f2c32[5], f2c32[6], f2c32[7]
                );
                for (int k = 0; k < 8; ++k) {
                    f2c32[k] = feature_to_coord[i * 16 + k * 2].cells[j];
                }
                feature_to_coord_simd_cell[i][j][1] = _mm256_set_epi32(
                    f2c32[0], f2c32[1], f2c32[2], f2c32[3], 
                    f2c32[4], f2c32[5], f2c32[6], f2c32[7]
                );
            }
        }
        eval_simd_offsets_simple[0] = _mm256_set_epi16(
            (int16_t)pattern_starts[0], (int16_t)pattern_starts[0], (int16_t)pattern_starts[0], (int16_t)pattern_starts[0], 
            (int16_t)pattern_starts[1], (int16_t)pattern_starts[1], (int16_t)pattern_starts[1], (int16_t)pattern_starts[1], 
            (int16_t)pattern_starts[2], (int16_t)pattern_starts[2], (int16_t)pattern_starts[2], (int16_t)pattern_starts[2], 
            (int16_t)pattern_starts[3], (int16_t)pattern_starts[3], (int16_t)pattern_starts[3], (int16_t)pattern_starts[3]
        );
        eval_simd_offsets_simple[1] = _mm256_set_epi16(
            (int16_t)pattern_starts[4], (int16_t)pattern_starts[4], (int16_t)pattern_starts[4], (int16_t)pattern_starts[4], 
            (int16_t)pattern_starts[5], (int16_t)pattern_starts[5], (int16_t)pattern_starts[5], (int16_t)pattern_starts[5], 
            (int16_t)pattern_starts[6], (int16_t)pattern_starts[6], (int16_t)pattern_starts[6], (int16_t)pattern_starts[6], 
            (int16_t)pattern_starts[7], (int16_t)pattern_starts[7], (int16_t)pattern_starts[7], (int16_t)pattern_starts[7]
        );
    }
    { // eval_move initialization
        uint16_t c2f[CEIL_N_PATTERN_FEATURES];
        for (int cell = 0; cell < HW2; ++cell) { // 0 for h8, 63 for a1
            for (int i = 0; i < CEIL_N_PATTERN_FEATURES; ++i) {
                c2f[i] = 0;
            }
            for (int i = 0; i < coord_to_feature[cell].n_features; ++i) {
                c2f[coord_to_feature[cell].features[i].feature] = coord_to_feature[cell].features[i].x;
            }
            for (int i = 0; i < N_EVAL_VECTORS; ++i) {
                int idx = i * 16;
                coord_to_feature_simd[cell][i] = _mm256_set_epi16(
                    c2f[idx], c2f[idx + 1], c2f[idx + 2], c2f[idx + 3], 
                    c2f[idx + 4], c2f[idx + 5], c2f[idx + 6], c2f[idx + 7], 
                    c2f[idx + 8], c2f[idx + 9], c2f[idx + 10], c2f[idx + 11], 
                    c2f[idx + 12], c2f[idx + 13], c2f[idx + 14], c2f[idx + 15]
                );
            }
        }
        // As in main's ternary update tables: build each mask from its lowest
        // bit and an already completed mask, rather than scanning all 16 bits.
        for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group) {
            for (int v = 0; v < N_EVAL_VECTORS; ++v) {
                eval_move_unflipped_16bit[0][group][v] = _mm256_setzero_si256();
                for (int cell = 0; cell < N_SIMD_EVAL_FEATURE_CELLS; ++cell) {
                    eval_move_unflipped_16bit[1 << cell][group][v] = coord_to_feature_simd[group * N_SIMD_EVAL_FEATURE_CELLS + cell][v];
                }
            }
        }
        for (int bits = 1; bits < N_16BIT; ++bits) {
            const int lowest = bits & -bits;
            if (lowest == bits) continue;
            for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group) {
                for (int v = 0; v < N_EVAL_VECTORS; ++v) {
                    eval_move_unflipped_16bit[bits][group][v] = _mm256_add_epi16(
                        eval_move_unflipped_16bit[bits ^ lowest][group][v],
                        eval_move_unflipped_16bit[lowest][group][v]);
                }
            }
        }
        for (int simd_feature_idx = 0; simd_feature_idx < N_EVAL_VECTORS; ++simd_feature_idx) {
            __m256i half_empty = _mm256_setzero_si256();
            for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group) {
                half_empty = _mm256_add_epi16(
                    half_empty,
                    eval_move_unflipped_16bit[N_16BIT - 1][group][simd_feature_idx]
                );
            }
            eval_empty_features.f256[simd_feature_idx] = _mm256_add_epi16(half_empty, half_empty);
        }
        eval_empty_features.f256[0] = _mm256_add_epi16(eval_empty_features.f256[0], eval_simd_offsets_simple[0]);
        eval_empty_features.f256[1] = _mm256_add_epi16(eval_empty_features.f256[1], eval_simd_offsets_simple[1]);
        for (int i = 0; i < N_EVAL_VECTORS_COMP; ++i) {
            int i4 = i * 4;
            eval_simd_offsets_comp[i * 2] = _mm256_set_epi32(
                pattern_starts[10 + i4], pattern_starts[10 + i4], pattern_starts[10 + i4], pattern_starts[10 + i4], 
                pattern_starts[11 + i4], pattern_starts[11 + i4], pattern_starts[11 + i4], pattern_starts[11 + i4]
            );
            eval_simd_offsets_comp[i * 2 + 1] = _mm256_set_epi32(
                pattern_starts[8 + i4], pattern_starts[8 + i4], pattern_starts[8 + i4], pattern_starts[8 + i4], 
                pattern_starts[9 + i4], pattern_starts[9 + i4], pattern_starts[9 + i4], pattern_starts[9 + i4]
            );
        }
        eval_lower_mask = _mm256_set1_epi32(0x0000FFFF);
    }
}
#endif

/*
    @brief initialize the evaluation function

    @param file                 evaluation file name
    @param show_log             debug information?
    @return evaluation function conpletely initialized?
*/
#if !USE_DIM0_ONLY_EVALUATION
inline std::string get_eval_move_ordering_mid_dim0_file(const char* mo_end_nws_file) {
    const std::string mo_end_file(mo_end_nws_file);
    const size_t separator_pos = mo_end_file.find_last_of("/\\");
    if (separator_pos == std::string::npos) {
        return "eval.egev2";
    }
    return mo_end_file.substr(0, separator_pos + 1) + "eval.egev2";
}
#endif

#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
inline void pre_calculate_ternary_constant() {
    // The empty legacy feature is 3^n-1 plus its table offset. A side
    // complement needs 3^n-1 plus twice that offset.
    for (int v = 0; v < N_EVAL_VECTORS; ++v) {
        eval_index_complement[v] = eval_empty_features.f256[v];
        if (v < N_EVAL_VECTORS_SIMPLE) {
            eval_index_complement[v] = _mm256_add_epi16(eval_index_complement[v], eval_simd_offsets_simple[v]);
        }
        for (int cell = 0; cell < HW2; ++cell) {
            eval_index_complement_with_move[cell][v] = _mm256_add_epi16(eval_index_complement[v], coord_to_feature_simd[cell][v]);
        }
    }
    for (int bits = 0; bits < N_16BIT; ++bits) {
        for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group) {
            for (int v = 0; v < N_EVAL_VECTORS; ++v) {
                const __m256i weight = eval_move_unflipped_16bit[bits][group][v];
                eval_move_flipped_16bit[bits][group][v] = _mm256_add_epi16(weight, weight);
            }
        }
    }
}
#endif

inline bool evaluate_init(const char* file, const char* mo_end_nws_file, bool show_log) {
    bool eval_loaded = load_eval_file(file, show_log);
    if (!eval_loaded) {
        std::cerr << "[ERROR] [FATAL] evaluation file not loaded" << std::endl;
        return false;
    }
#if !USE_DIM0_ONLY_EVALUATION
    const std::string eval_move_ordering_mid_dim0_file = get_eval_move_ordering_mid_dim0_file(mo_end_nws_file);
    bool eval_move_ordering_mid_dim0_loaded = load_eval_move_ordering_mid_dim0_file(eval_move_ordering_mid_dim0_file.c_str(), show_log);
    if (!eval_move_ordering_mid_dim0_loaded) {
        std::cerr << "[ERROR] [FATAL] Dim0 evaluation file for move ordering not loaded" << std::endl;
        return false;
    }
#endif
    bool eval_move_ordering_end_nws_loaded = load_eval_move_ordering_end_file(mo_end_nws_file, show_log);
    if (!eval_move_ordering_end_nws_loaded) {
        std::cerr << "[ERROR] [FATAL] evaluation file for move ordering end not loaded" << std::endl;
        return false;
    }
#ifdef EGAROUCID_LARGE_PAGES_EVAL
    if (eval_move_unflipped_16bit == nullptr) {
        eval_move_unflipped_16bit = static_cast<__m256i (*)[N_SIMD_EVAL_FEATURE_GROUP][N_EVAL_VECTORS]>(
            large_page_alloc(sizeof(__m256i) * N_16BIT * N_SIMD_EVAL_FEATURE_GROUP * N_EVAL_VECTORS, "evaluation table"));
    }
#endif
    pre_calculate_eval_constant();
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    pre_calculate_ternary_constant();
#endif
#ifdef EGAROUCID_NNUE
    if (!nnue::init(nnue::default_path(file), show_log)) return false;
#ifdef EGAROUCID_NNUE_HAS_LARGE
    if (!nnue::init_weights(nnue::weights_large, nnue::default_path(file, EGAROUCID_NNUE_LARGE_FILENAME, "EGAROUCID_NNUE_LARGE_FILE"), show_log) ||
        nnue::weights_large.mode != nnue::MODE_RESIDUAL || !nnue::weights_large.ft8 || nnue::weights_large.input_squares ||
        nnue::weights.mode != nnue::MODE_RESIDUAL) {
        std::cerr << "[ERROR] [FATAL] large NNUE for the leaves not loaded (main and large networks must be int8 residual pattern networks)" << std::endl;
        return false;
    }
#if defined(EGAROUCID_NNUE_LARGE_PV) || defined(EGAROUCID_NNUE_LARGE_PV_NEAR) || defined(EGAROUCID_NNUE_LARGE_NWS)
    if (nnue::weights_large.W != 512 || nnue::weights_large.H != 32) {
        std::cerr << "[ERROR] [FATAL] expected a W512/H32 large NNUE" << std::endl;
        return false;
    }
#endif
#endif
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    // the rows arrive in feature-lane order: only the int8 first layer sums them exactly in any order
    if (nnue::weights.mode != nnue::MODE_LINEAR && !nnue::weights.input_squares && !nnue::weights.ft8) {
        std::cerr << "[ERROR] [FATAL] EGAROUCID_EVAL_NNUE_PATTERNS needs an NNUE with an int8 first layer" << std::endl;
        return false;
    }
#endif
#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
    if (!nnue::init_weights(nnue::uncertainty_weights, nnue::default_path(file, EGAROUCID_NNUE_UNCERTAINTY_FILENAME, "EGAROUCID_NNUE_UNCERTAINTY_FILE"), show_log)) {
        std::cerr << "[ERROR] [FATAL] NNUE uncertainty network not loaded" << std::endl;
        return false;
    }
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    if (!nnue::uncertainty_weights.ft8) {
        std::cerr << "[ERROR] [FATAL] EGAROUCID_EVAL_NNUE_PATTERNS needs an uncertainty network with an int8 first layer" << std::endl;
        return false;
    }
#endif
#endif
#ifdef EGAROUCID_NNUE_MPC_DUAL
    if (!nnue::init_uhead(nnue::default_path(file, EGAROUCID_NNUE_UHEAD_FILENAME, "EGAROUCID_NNUE_UHEAD_FILE"),
                          nnue::default_path(file), nnue_mpc_net::UHEAD_HASH, show_log)) {
        std::cerr << "[ERROR] [FATAL] NNUE uncertainty head not loaded" << std::endl;
        return false;
    }
#endif
#ifdef EGAROUCID_NNUE_REUSE16
    if (!reorder_nnue_feature_rows()) return false;
    nnue::board_indices = nnue_rows_from_board;
#endif
#endif
    if (!initialize_auto_move_ordering_models(file, show_log)) return false;
    if (show_log) {
        std::cerr << "evaluation function initialized" << std::endl;
    }
    return true;
}

/*
    @brief Wrapper of evaluation initializing

    @param file                 evaluation file name
    @return evaluation function conpletely initialized?
*/
bool evaluate_init(const std::string file, std::string mo_end_nws_file, bool show_log) {
    return evaluate_init(file.c_str(), mo_end_nws_file.c_str(), show_log);
}

/*
    @brief Wrapper of evaluation initializing

    @return evaluation function conpletely initialized?
*/
bool evaluate_init(bool show_log) {
#if USE_DIM0_ONLY_EVALUATION
    return evaluate_init(EXE_DIRECTORY_PATH + EGAROUCID_EVAL_DIR "eval.egev2", EXE_DIRECTORY_PATH + EGAROUCID_EVAL_DIR "eval_move_ordering_end.egev", show_log);
#else
    return evaluate_init(EXE_DIRECTORY_PATH + "resources/eval_dim8_fm.egevfm", EXE_DIRECTORY_PATH + "resources/eval_move_ordering_end.egev", show_log);
#endif
}

/*
    @brief pattern evaluation

    @param phase_idx            evaluation phase
    @param search               search information
    @return pattern evaluation value
*/
inline __m256i gather_eval(const int *start_addr, const __m256i idx8) {
    return _mm256_i32gather_epi32(start_addr, idx8, 2); // stride is 2 byte, because 16 bit array used, HACK: if (SIMD_EVAL_MAX_VALUE * 2) * (N_ADD=8) < 2 ^ 16, AND is unnecessary
    // return _mm256_and_si256(_mm256_i32gather_epi32(start_addr, idx8, 2), eval_lower_mask);
}

#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
// pattern value of a table in the pattern_arr layout (row r at index 1 + r, stored + SIMD_EVAL_MAX_VALUE)
inline int calc_pattern_table(const int16_t *table, const Eval_features *features) {
    const int *start_addr = (const int*)table;
    __m256i res256 = gather_eval(start_addr, _mm256_add_epi32(_mm256_cvtepu16_epi32(features->f128[0]), eval_lane_offset_simd[0]));
    for (int k = 1; k < N_EVAL_VECTORS * 2; ++k) {
        res256 = _mm256_add_epi32(res256, gather_eval(start_addr, _mm256_add_epi32(_mm256_cvtepu16_epi32(features->f128[k]), eval_lane_offset_simd[k])));
    }
    res256 = _mm256_and_si256(res256, eval_lower_mask);
    __m128i res128 = _mm_add_epi32(_mm256_castsi256_si128(res256), _mm256_extracti128_si256(res256, 1));
    res128 = _mm_hadd_epi32(res128, res128);
    return _mm_cvtsi128_si32(res128) + _mm_extract_epi32(res128, 1) - SIMD_EVAL_MAX_VALUE * N_PATTERN_FEATURES;
}

inline int calc_pattern(const int phase_idx, Eval_features *features) {
    return calc_pattern_table(pattern_arr[phase_idx], features);
}

inline int calc_pattern_move_ordering_end(Eval_features *features) {
    const int *start_addr = (const int*)pattern_move_ordering_end_arr;
    __m256i res256 =                  gather_eval(start_addr, _mm256_add_epi32(_mm256_cvtepu16_epi32(features->f128[4]), eval_lane_offset_mo_end_simd[0]));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr, _mm256_add_epi32(_mm256_cvtepu16_epi32(features->f128[5]), eval_lane_offset_mo_end_simd[1])));
    res256 = _mm256_and_si256(res256, eval_lower_mask);
    __m128i res128 = _mm_add_epi32(_mm256_castsi256_si128(res256), _mm256_extracti128_si256(res256, 1));
    res128 = _mm_hadd_epi32(res128, res128);
    return _mm_cvtsi128_si32(res128) + _mm_extract_epi32(res128, 1) - SIMD_EVAL_MAX_VALUE_MO_END * N_PATTERN_FEATURES_MO_END;
}
#else
inline __m256i calc_idx8_comp(const __m128i feature, const int i) {
    return _mm256_add_epi32(_mm256_cvtepu16_epi32(feature), eval_simd_offsets_comp[i]);
}

inline int calc_pattern(const int phase_idx, Eval_features *features) {
    const int *start_addr0 = (int*)pattern_arr[phase_idx];
    const int *start_addr4 = (int*)&pattern_arr[phase_idx][PATTERN4_START_IDX];
    const int *start_addr6 = (int*)&pattern_arr[phase_idx][PATTERN6_START_IDX];
    __m256i res256 =                  gather_eval(start_addr0, _mm256_cvtepu16_epi32(features->f128[0]));   // hv3 d7+2Corner
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, _mm256_cvtepu16_epi32(features->f128[1])));  // hv2 d6+2C+X
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr6, _mm256_cvtepu16_epi32(features->f128[2])));  // d5+2X d8+wC
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr4, _mm256_cvtepu16_epi32(features->f128[3])));  // hv4 corner9
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[4], 0)));      // corner+block cross
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[5], 1)));      // edge+2X triangle
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[6], 2)));      // fish kite
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[7], 3)));      // edge+2Y narrow_triangle
    res256 = _mm256_and_si256(res256, eval_lower_mask);
    __m128i res128 = _mm_add_epi32(_mm256_castsi256_si128(res256), _mm256_extracti128_si256(res256, 1));
    res128 = _mm_hadd_epi32(res128, res128);
    return _mm_cvtsi128_si32(res128) + _mm_extract_epi32(res128, 1) - SIMD_EVAL_MAX_VALUE * N_PATTERN_FEATURES;
}

#if !USE_DIM0_ONLY_EVALUATION
inline int calc_pattern_move_ordering_mid_dim0(const int phase_idx, Eval_features *features) {
    const int *start_addr0 = (int*)pattern_move_ordering_mid_dim0_arr[phase_idx];
    const int *start_addr4 = (int*)&pattern_move_ordering_mid_dim0_arr[phase_idx][PATTERN4_START_IDX];
    const int *start_addr6 = (int*)&pattern_move_ordering_mid_dim0_arr[phase_idx][PATTERN6_START_IDX];
    __m256i res256 =                  gather_eval(start_addr0, _mm256_cvtepu16_epi32(features->f128[0]));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, _mm256_cvtepu16_epi32(features->f128[1])));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr6, _mm256_cvtepu16_epi32(features->f128[2])));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr4, _mm256_cvtepu16_epi32(features->f128[3])));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[4], 0)));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[5], 1)));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[6], 2)));
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr0, calc_idx8_comp(features->f128[7], 3)));
    res256 = _mm256_and_si256(res256, eval_lower_mask);
    __m128i res128 = _mm_add_epi32(_mm256_castsi256_si128(res256), _mm256_extracti128_si256(res256, 1));
    res128 = _mm_hadd_epi32(res128, res128);
    return _mm_cvtsi128_si32(res128) + _mm_extract_epi32(res128, 1) - SIMD_EVAL_MAX_VALUE * N_PATTERN_FEATURES;
}
#endif

inline int calc_pattern_move_ordering_end(Eval_features *features) {
    const int *start_addr = (int*)(pattern_move_ordering_end_arr - SHIFT_EVAL_MO_END);
    __m256i res256 =                  gather_eval(start_addr, calc_idx8_comp(features->f128[4], 0));        // corner+block cross
    res256 = _mm256_add_epi32(res256, gather_eval(start_addr, calc_idx8_comp(features->f128[5], 1)));       // edge+2X triangle
    res256 = _mm256_and_si256(res256, eval_lower_mask);
    __m128i res128 = _mm_add_epi32(_mm256_castsi256_si128(res256), _mm256_extracti128_si256(res256, 1));
    res128 = _mm_hadd_epi32(res128, res128);
    return _mm_cvtsi128_si32(res128) + _mm_extract_epi32(res128, 1) - SIMD_EVAL_MAX_VALUE_MO_END * N_PATTERN_FEATURES_MO_END;
}
#endif

inline void calc_eval_features(Board *board, Eval_search *eval);

#if defined(EGAROUCID_NNUE) && (defined(EGAROUCID_EVAL_NNUE_PATTERNS) || defined(EGAROUCID_NNUE_REUSE16))
// NNUE rows of the position: the feature lanes plus their patterns' row offsets
inline void nnue_rows_of_features(const Eval_features *features, int idx[NNUE_N_INSTANCES]) {
    for (int k = 0; k < N_EVAL_VECTORS * 2; ++k) {
        _mm256_storeu_si256((__m256i*)&idx[8 * k], _mm256_add_epi32(_mm256_cvtepu16_epi32(features->f128[k]), eval_lane_offset_nnue_simd[k]));
    }
}
#endif
#ifdef EGAROUCID_NNUE_REUSE16
inline void nnue_rows_from_board(uint64_t player, uint64_t opponent, int *rows) {
    Board b;
    b.player = player;
    b.opponent = opponent;
    Eval_search eval;
    calc_eval_features(&b, &eval);
    nnue_rows_of_features(&eval.features[eval.feature_idx], rows);
}
#endif
#ifdef EGAROUCID_NNUE_OWN_LANES
// the side to move at the current feature_idx is not the side the NNUE lanes were built for
inline bool nnue_other_side(const Eval_search *eval) {
    return ((eval->feature_idx & 1) ^ eval->nnue_pass_parity) != 0;
}

// record the move into feature_idx (call after feature_idx is incremented)
inline void nnue_lanes_move(Eval_search *eval, const Flip *flip) {
    const int i = eval->feature_idx;
    eval->nnue_flip[i] = flip->flip;
    eval->nnue_pos[i] = (uint8_t)flip->pos;
    eval->nnue_mover_other[i] = !nnue_other_side(eval);
    eval->nnue_valid[i] = 0;
}

// compute the lanes of feature_idx from the last computed slot
inline void nnue_ensure_lanes(Eval_search *eval) {
    const int i = eval->feature_idx;
    if (eval->nnue_valid[i]) return;
    int j = i - 1;
    while (!eval->nnue_valid[j]) --j;
    for (int t = j + 1; t <= i; ++t) {
        nnue::lanes_move(&eval->nnue_lanes[t - 1], &eval->nnue_occ[t - 1],
                         &eval->nnue_lanes[t], &eval->nnue_occ[t],
                         eval->nnue_flip[t], eval->nnue_pos[t], eval->nnue_mover_other[t]);
        eval->nnue_valid[t] = 1;
    }
}
#endif

/*
    @brief midgame evaluation function

    @param b                    board
    @return evaluation value
*/
inline int mid_evaluate(Board *board) {
    Eval_search eval;
    calc_eval_features(board, &eval);
    int phase_idx, num0;
    phase_idx = (board->n_discs() - 4) / PHASE_N_DISCS;
    num0 = pop_count_ull(board->player);
    int res = calc_pattern(phase_idx, &eval.features[eval.feature_idx]) + eval_num_arr[phase_idx][num0];
#if !USE_DIM0_ONLY_EVALUATION
    res += eval_fm_calc(phase_idx, &eval.features[eval.feature_idx]);
#endif
#if defined(EGAROUCID_NNUE) && EGAROUCID_NNUE_SCOPE >= 2
#ifdef EGAROUCID_NNUE_REUSE16
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_features(&eval.features[eval.feature_idx], idx);
    return nnue::score_of_total<1>(nnue::evaluate_total_idx(idx, board->player, HW2 - board->n_discs(), res));
#else
    return nnue::evaluate(board->player, board->opponent, HW2 - board->n_discs(), res);
#endif
#endif
    res += res >= 0 ? STEP_2 : -STEP_2;
    res /= STEP;
    res = std::clamp(res, -SCORE_MAX, SCORE_MAX);
    return res;
}

/*
    @brief midgame evaluation function

    @param search               search information
    @return evaluation value
*/
template<int Scale = 1>
inline int mid_evaluate_diff(Search *search) {
    int phase_idx, num0;
    phase_idx = search->phase();
    num0 = pop_count_ull(search->board.player);
    int res = calc_pattern(phase_idx, &search->eval.features[search->eval.feature_idx]) + eval_num_arr[phase_idx][num0];
#if !USE_DIM0_ONLY_EVALUATION
    res += eval_fm_calc(phase_idx, &search->eval.features[search->eval.feature_idx]);
#endif
#if defined(EGAROUCID_NNUE) && EGAROUCID_NNUE_SCOPE >= 2
#ifdef EGAROUCID_NNUE_REUSE16
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_features(&search->eval.features[search->eval.feature_idx], idx);
    return nnue::score_of_total<Scale>(nnue::evaluate_total_idx(idx, search->board.player, HW2 - search->n_discs, res));
#else
    return nnue::evaluate<Scale>(search->board.player, search->board.opponent, HW2 - search->n_discs, res);
#endif
#endif
    res += res >= 0 ? (STEP / Scale / 2) : -(STEP / Scale / 2);
    res /= (STEP / Scale);
    res = std::clamp(res, -SCORE_MAX * Scale, SCORE_MAX * Scale);
    return res;
}

#ifdef EGAROUCID_NNUE
// NNUE value of the current search node; the pattern value is passed for the residual model
// pattern evaluation before rounding (1 disc = STEP)
inline int mid_evaluate_raw(Search *search) {
    const int phase_idx = search->phase();
    return calc_pattern(phase_idx, &search->eval.features[search->eval.feature_idx]) + eval_num_arr[phase_idx][pop_count_ull(search->board.player)];
}

#ifdef EGAROUCID_NNUE_CALL_SAMPLE
// Diagnostic build only: every EGAROUCID_NNUE_CALL_SAMPLE-th network run of each thread appends the board, the
// pattern value and the network value to the file named by the environment variable EGAROUCID_NNUE_CALL_SAMPLE_FILE
// (the positions where the search uses the network, compared with the training positions). A new file is written
// for each run. Only the residual pattern-input network at scope 1 is sampled: other configurations stop the engine.
// The root empties are one global for all searches: a probe that runs before the next root search, or two searches
// at once, can record another search's root.
#if defined(EGAROUCID_NNUE_SCOPE) && EGAROUCID_NNUE_SCOPE >= 2
#error "EGAROUCID_NNUE_CALL_SAMPLE samples only EGAROUCID_NNUE_SCOPE=1 (other scopes run the network in other functions)"
#endif
struct Nnue_call_sample {
    uint64_t player;
    uint64_t opponent;
    int32_t raw_pattern;    // pattern evaluation before rounding (1 disc = STEP)
    int16_t value;          // network value (search score units)
    uint8_t root_empties;   // empties of the root of the search that made the call
    uint8_t kind;           // 0: mid_evaluate_nnue, 1: mid_evaluate_nnue_and_u
};
static_assert(sizeof(Nnue_call_sample) == 24);
inline std::atomic<int> nnue_call_sample_root_empties{0};
#ifdef EGAROUCID_NNUE_CALL_SAMPLE_ROOT_ID
// Upper 32 bits identify the solve input. Low 8 bits hold its root empties.
inline std::atomic<uint64_t> nnue_call_sample_root_tag{0};
#endif
inline void nnue_call_sample(const Search *search, int raw, int value, int kind) {
    PV_DIAGNOSTIC_READ_ONLY();
    thread_local uint64_t count = 0;
    if (++count % EGAROUCID_NNUE_CALL_SAMPLE != 0) return;
    static std::mutex mtx;
    static FILE *file = nullptr;
    #ifdef EGAROUCID_NNUE_CALL_SAMPLE_ROOT_ID
        const uint64_t root_tag = nnue_call_sample_root_tag.load(std::memory_order_relaxed);
        const uint32_t root_id = static_cast<uint32_t>(root_tag >> 32);
        const uint8_t root_empties = static_cast<uint8_t>(root_tag);
    #else
        const uint8_t root_empties = static_cast<uint8_t>(nnue_call_sample_root_empties.load(std::memory_order_relaxed));
    #endif
    const Nnue_call_sample s{search->board.player, search->board.opponent, raw, (int16_t)value,
                             root_empties, (uint8_t)kind};
    std::lock_guard lock(mtx);
    if (!file) {
        if (nnue::weights.mode != nnue::MODE_RESIDUAL || nnue::weights.input_squares) {
            std::cerr << "[FATAL] EGAROUCID_NNUE_CALL_SAMPLE samples only the residual pattern-input network" << std::endl;
            std::exit(1);
        }
        const char *path = std::getenv("EGAROUCID_NNUE_CALL_SAMPLE_FILE");
        if (!path || !(file = std::fopen(path, "wb"))) {
            std::cerr << "[FATAL] EGAROUCID_NNUE_CALL_SAMPLE_FILE is not set or cannot be opened" << std::endl;
            std::exit(1);
        }
    }
    if (std::fwrite(&s, sizeof(s), 1, file) != 1
        #ifdef EGAROUCID_NNUE_CALL_SAMPLE_ROOT_ID
            || std::fwrite(&root_id, sizeof(root_id), 1, file) != 1
        #endif
    ) {
        std::cerr << "[FATAL] EGAROUCID_NNUE_CALL_SAMPLE_FILE write failed" << std::endl;
        std::exit(1);
    }
}
#endif

// the rounding of mid_evaluate_diff
template<int Scale = 1>
inline int mid_evaluate_round(int res) {
    res += res >= 0 ? (STEP / Scale / 2) : -(STEP / Scale / 2);
    res /= (STEP / Scale);
    return std::clamp(res, -SCORE_MAX * Scale, SCORE_MAX * Scale);
}

// raw_pattern: mid_evaluate_raw of this node when the caller has it (residual model), INT_MIN otherwise
template<int Scale = 1>
inline int mid_evaluate_nnue(Search *search, int raw_pattern = INT_MIN, Nnue_lazy_site site = Nnue_lazy_site::other_leaf) {
    nnue_lazy_count(site);
    int raw = 0;
    if (nnue::weights.mode == nnue::MODE_RESIDUAL) {
        raw = raw_pattern != INT_MIN ? raw_pattern : mid_evaluate_raw(search);
    }
    if (nnue::weights.input_squares) {
        // square input: straight from the bitboards (no pattern indices)
        return nnue::score_of_total<Scale>(nnue::evaluate_total_squares(search->board.player, search->board.opponent, HW2 - search->n_discs, raw));
    }
#ifndef EGAROUCID_NNUE_OWN_LANES
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_features(&search->eval.features[search->eval.feature_idx], idx);
    const int64_t total = nnue::evaluate_total_idx(idx, search->board.player, HW2 - search->n_discs, raw);
#ifdef EGAROUCID_NNUE_VERIFY
    if (total != nnue::evaluate_total(search->board.player, search->board.opponent, HW2 - search->n_discs, raw)) {
        std::cerr << "[ERROR] NNUE value from the feature lanes differs from the board" << std::endl;
        std::abort();
    }
#endif
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample(search, raw, nnue::score_of_total<Scale>(total), 0);
#endif
    return nnue::score_of_total<Scale>(total);
#else
    nnue_ensure_lanes(&search->eval);
    nnue::Lanes view;
    nnue::lanes_view(&search->eval.nnue_lanes[search->eval.feature_idx],
                     &search->eval.nnue_occ[search->eval.feature_idx],
                     nnue_other_side(&search->eval), &view);
#ifdef EGAROUCID_NNUE_VERIFY
    {
        nnue::Lanes ref;
        nnue::lanes_from_board(search->board.player, search->board.opponent, &ref);
        if (std::memcmp(&ref, &view, sizeof(ref)) != 0) {
            std::cerr << "[ERROR] NNUE incremental indices differ from the board" << std::endl;
            std::abort();
        }
    }
#endif
    const int64_t total = nnue::evaluate_total_lanes(&view, search->board.player, HW2 - search->n_discs, raw);
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample(search, raw, nnue::score_of_total<Scale>(total), 0);
#endif
    return nnue::score_of_total<Scale>(total);
#endif
}

#ifdef EGAROUCID_NNUE_HAS_LARGE
#ifdef EGAROUCID_NNUE_OWN_LANES
#error "Large NNUE leaves need the shared pattern rows (EGAROUCID_NNUE_REUSE16)"
#endif
// the large network's value (pattern value + its correction); raw_pattern: mid_evaluate_raw of this node
template<int Scale = 1>
inline int mid_evaluate_nnue_large(Search *search, int raw_pattern) {
    nnue_lazy_count(Nnue_lazy_site::other_leaf);
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_features(&search->eval.features[search->eval.feature_idx], idx);
    const int64_t total = nnue::evaluate_total_idx(idx, search->board.player, HW2 - search->n_discs, raw_pattern, nnue::weights_large);
    return nnue::score_of_total<Scale>(total);
}
#endif

#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
// learned uncertainty of the position (log sigma^2 of the outcome residual) minus its mean for the disc count
inline double nnue_uncertainty_dev(Search *search) {
    nnue_lazy_count(Nnue_lazy_site::u);
#ifndef EGAROUCID_NNUE_OWN_LANES
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_features(&search->eval.features[search->eval.feature_idx], idx);
    const int64_t total = nnue::evaluate_total_idx(idx, search->board.player, HW2 - search->n_discs, 0, nnue::uncertainty_weights);
#else
    nnue_ensure_lanes(&search->eval);
    nnue::Lanes view;
    nnue::lanes_view(&search->eval.nnue_lanes[search->eval.feature_idx],
                     &search->eval.nnue_occ[search->eval.feature_idx],
                     nnue_other_side(&search->eval), &view);
    const int64_t total = nnue::evaluate_total_lanes(&view, search->board.player, HW2 - search->n_discs, 0, nnue::uncertainty_weights);
#endif
    return total / 8192.0 - nnue_uncertainty::MEAN_U[search->n_discs];
}

// the same network output without the disc-count mean (the MPC error network's input u)
inline double nnue_uncertainty_raw(Search *search) {
    return nnue_uncertainty_dev(search) + nnue_uncertainty::MEAN_U[search->n_discs];
}
#endif

#ifdef EGAROUCID_NNUE_MPC_DUAL
// NNUE value of the node and the uncertainty head's u (dual network) from one first-layer pass;
// raw_pattern as in mid_evaluate_nnue; u is the disc-count mean if the head cannot run
template<int Scale = 1>
inline int mid_evaluate_nnue_and_u(Search *search, int raw_pattern, double *u) {
    nnue_lazy_count(Nnue_lazy_site::u);
    const int raw = raw_pattern != INT_MIN ? raw_pattern : mid_evaluate_raw(search);
    int64_t total;
#ifndef EGAROUCID_NNUE_OWN_LANES
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_features(&search->eval.features[search->eval.feature_idx], idx);
    if (!nnue::evaluate_total_and_u_idx(idx, search->board.player, HW2 - search->n_discs, raw, &total, u)) {
        *u = nnue_mpc_net::MEAN_U[search->n_discs];
    }
#else
    nnue_ensure_lanes(&search->eval);
    nnue::Lanes view;
    nnue::lanes_view(&search->eval.nnue_lanes[search->eval.feature_idx],
                     &search->eval.nnue_occ[search->eval.feature_idx],
                     nnue_other_side(&search->eval), &view);
    if (!nnue::evaluate_total_and_u_lanes(&view, search->board.player, HW2 - search->n_discs, raw, &total, u)) {
        *u = nnue_mpc_net::MEAN_U[search->n_discs];
    }
#endif
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample(search, raw, nnue::score_of_total<Scale>(total), 1);
#endif
    return nnue::score_of_total<Scale>(total);
}
#endif
#endif

#if !USE_DIM0_ONLY_EVALUATION
template<int Scale = 1>
inline int mid_evaluate_move_ordering_dim0(Search *search) {
    const int phase_idx = search->phase();
    const int num0 = pop_count_ull(search->board.player);
    int res = calc_pattern_move_ordering_mid_dim0(phase_idx, &search->eval.features[search->eval.feature_idx]) + eval_move_ordering_mid_dim0_num_arr[phase_idx][num0];
    res += res >= 0 ? (STEP / Scale / 2) : -(STEP / Scale / 2);
    res /= (STEP / Scale);
    res = std::clamp(res, -SCORE_MAX * Scale, SCORE_MAX * Scale);
    return res;
}
#endif

template<int Scale = 1>
inline int mid_evaluate_dim0(Search *search) {
#if USE_DIM0_ONLY_EVALUATION
    return mid_evaluate_diff<Scale>(search);
#else
    return mid_evaluate_move_ordering_dim0<Scale>(search);
#endif
}

/*
    @brief midgame evaluation function

    @param search               search information
    @return evaluation value
*/
inline int mid_evaluate_move_ordering_end(Search *search) {
    int res = calc_pattern_move_ordering_end(&search->eval.features[search->eval.feature_idx]);
    res += res >= 0 ? STEP_2 : -STEP_2;
    res /= STEP;
    return res;
}

#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
inline void calc_feature_vector(__m256i &f, const int *b_arr_int, const int i, const int n) {
    f = _mm256_set1_epi16(0);
    for (int j = 0; j < n; ++j) { // n: max n_cells in pattern - 1
        f = _mm256_add_epi16(f, _mm256_i32gather_epi32(b_arr_int, feature_to_coord_simd_cell[i][j][0], 4));
        f = _mm256_add_epi16(f, _mm256_slli_epi32(_mm256_i32gather_epi32(b_arr_int, feature_to_coord_simd_cell[i][j][1], 4), 16));
        f = _mm256_mullo_epi16(f, feature_to_coord_simd_mul[i][j]);
    }
    f = _mm256_add_epi16(f, _mm256_i32gather_epi32(b_arr_int, feature_to_coord_simd_cell[i][n][0], 4));
    f = _mm256_add_epi16(f, _mm256_slli_epi32(_mm256_i32gather_epi32(b_arr_int, feature_to_coord_simd_cell[i][n][1], 4), 16));
}
#endif

/*
    @brief calculate features for pattern evaluation

    @param search               search information
*/
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
inline void calc_eval_features(Board *board, Eval_search *eval) {
    // digit 1 = player, 2 = opponent, 0 = empty: every lane is W(occupied) + W(opponent)
    const uint64_t opponent = board->opponent;
    const uint64_t occupied = board->player | opponent;
    __m256i f0 = _mm256_setzero_si256();
    __m256i f1 = _mm256_setzero_si256();
    __m256i f2 = _mm256_setzero_si256();
    __m256i f3 = _mm256_setzero_si256();
    for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group) {
        const uint16_t opponent_group = static_cast<uint16_t>(opponent >> (group * N_SIMD_EVAL_FEATURE_CELLS));
        const uint16_t occupied_group = static_cast<uint16_t>(occupied >> (group * N_SIMD_EVAL_FEATURE_CELLS));
        f0 = _mm256_add_epi16(f0, eval_move_unflipped_16bit[opponent_group][group][0]);
        f0 = _mm256_add_epi16(f0, eval_move_unflipped_16bit[occupied_group][group][0]);
        f1 = _mm256_add_epi16(f1, eval_move_unflipped_16bit[opponent_group][group][1]);
        f1 = _mm256_add_epi16(f1, eval_move_unflipped_16bit[occupied_group][group][1]);
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[opponent_group][group][2]);
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[occupied_group][group][2]);
        f3 = _mm256_add_epi16(f3, eval_move_unflipped_16bit[opponent_group][group][3]);
        f3 = _mm256_add_epi16(f3, eval_move_unflipped_16bit[occupied_group][group][3]);
    }
    eval->features[0].f256[0] = f0;
    eval->features[0].f256[1] = f1;
    eval->features[0].f256[2] = f2;
    eval->features[0].f256[3] = f3;
    eval->feature_idx = 0;
#ifdef EGAROUCID_NNUE_OWN_LANES
    nnue::lanes_init(board->player, board->opponent, &eval->nnue_lanes[0], &eval->nnue_occ[0]);
    eval->nnue_pass_parity = 0;
    eval->nnue_valid[0] = 1;
#endif
}
#else
inline void calc_eval_features(Board *board, Eval_search *eval) {
    // With legacy ternary digits player=0, opponent=1, empty=2, every feature is
    // empty_feature - T[player] - T[player | opponent].
    const uint64_t player = board->player;
    const uint64_t occupied = player | board->opponent;
    const bool complement = eval_use_ternary_complement();
    __m256i f0 = eval_empty_features.f256[0];
    __m256i f1 = eval_empty_features.f256[1];
    __m256i f2 = eval_empty_features.f256[2];
    __m256i f3 = eval_empty_features.f256[3];
    if (complement) {
        // Half the legacy empty index, while preserving the simple table offsets.
        f0 = _mm256_add_epi16(_mm256_srli_epi16(_mm256_sub_epi16(f0, eval_simd_offsets_simple[0]), 1), eval_simd_offsets_simple[0]);
        f1 = _mm256_add_epi16(_mm256_srli_epi16(_mm256_sub_epi16(f1, eval_simd_offsets_simple[1]), 1), eval_simd_offsets_simple[1]);
        f2 = _mm256_srli_epi16(f2, 1);
        f3 = _mm256_srli_epi16(f3, 1);
    }
    for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group) {
        const uint16_t player_group = static_cast<uint16_t>(player >> (group * N_SIMD_EVAL_FEATURE_CELLS));
        const uint16_t occupied_group = static_cast<uint16_t>((complement ? board->opponent : occupied) >> (group * N_SIMD_EVAL_FEATURE_CELLS));
        f0 = _mm256_sub_epi16(f0, eval_move_unflipped_16bit[player_group][group][0]);
        f0 = complement ? _mm256_add_epi16(f0, eval_move_unflipped_16bit[occupied_group][group][0]) : _mm256_sub_epi16(f0, eval_move_unflipped_16bit[occupied_group][group][0]);
        f1 = _mm256_sub_epi16(f1, eval_move_unflipped_16bit[player_group][group][1]);
        f1 = complement ? _mm256_add_epi16(f1, eval_move_unflipped_16bit[occupied_group][group][1]) : _mm256_sub_epi16(f1, eval_move_unflipped_16bit[occupied_group][group][1]);
        f2 = _mm256_sub_epi16(f2, eval_move_unflipped_16bit[player_group][group][2]);
        f2 = complement ? _mm256_add_epi16(f2, eval_move_unflipped_16bit[occupied_group][group][2]) : _mm256_sub_epi16(f2, eval_move_unflipped_16bit[occupied_group][group][2]);
        f3 = _mm256_sub_epi16(f3, eval_move_unflipped_16bit[player_group][group][3]);
        f3 = complement ? _mm256_add_epi16(f3, eval_move_unflipped_16bit[occupied_group][group][3]) : _mm256_sub_epi16(f3, eval_move_unflipped_16bit[occupied_group][group][3]);
    }
    eval->features[0].f256[0] = f0;
    eval->features[0].f256[1] = f1;
    eval->features[0].f256[2] = f2;
    eval->features[0].f256[3] = f3;
    eval->feature_idx = 0;
#ifdef EGAROUCID_NNUE_OWN_LANES
    nnue::lanes_init(board->player, board->opponent, &eval->nnue_lanes[0], &eval->nnue_occ[0]);
    eval->nnue_pass_parity = 0;
    eval->nnue_valid[0] = 1;
#endif
}
#endif

/*
    Build the portion of a child feature update shared by every legal move.

    The ordinary SIMD update is

        parent - put + player + -(opponent & ~flipped)

    because flipped discs are a subset of the parent opponent bitboard.  In
    16-bit lanes this is exactly equivalent to

        (parent + player - opponent) - put + flipped.

    Addition and subtraction wrap in the same 16-bit ring, so changing the
    grouping does not change a feature byte.
*/
inline void eval_prepare_move_sibling_base(
    const Eval_search *eval,
    const Board *board,
    Eval_features *sibling_base
) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
        for (int i = 0; i < N_EVAL_VECTORS; ++i) sibling_base->f256[i] = _mm256_sub_epi16(eval_index_complement[i], eval->features[eval->feature_idx].f256[i]);
        return;
    }
#endif

    const Bit_groups16 player_group(board->player);
    const Bit_groups16 opponent_group(board->opponent);
    __m256i f0 = eval->features[eval->feature_idx].f256[0];
    __m256i f1 = eval->features[eval->feature_idx].f256[1];
    __m256i f2 = eval->features[eval->feature_idx].f256[2];
    __m256i f3 = eval->features[eval->feature_idx].f256[3];
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) {
        const uint16_t player = player_group[i];
        const uint16_t opponent = opponent_group[i];
        f0 = _mm256_add_epi16(f0, eval_move_unflipped_16bit[player][i][0]);
        f1 = _mm256_add_epi16(f1, eval_move_unflipped_16bit[player][i][1]);
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[player][i][2]);
        f3 = _mm256_add_epi16(f3, eval_move_unflipped_16bit[player][i][3]);
        f0 = _mm256_sub_epi16(f0, eval_move_unflipped_16bit[opponent][i][0]);
        f1 = _mm256_sub_epi16(f1, eval_move_unflipped_16bit[opponent][i][1]);
        f2 = _mm256_sub_epi16(f2, eval_move_unflipped_16bit[opponent][i][2]);
        f3 = _mm256_sub_epi16(f3, eval_move_unflipped_16bit[opponent][i][3]);
    }
    sibling_base->f256[0] = f0;
    sibling_base->f256[1] = f1;
    sibling_base->f256[2] = f2;
    sibling_base->f256[3] = f3;
}

/*
    Materialize one child from a sibling base.  This has exactly the same
    feature_idx and destination-slot effects as eval_move().
*/
inline void eval_move_from_sibling_base(
    Eval_search *eval,
    const Flip *flip,
    const Eval_features *sibling_base
) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
        ++eval->feature_idx;
        for (int v = 0; v < N_EVAL_VECTORS; ++v) {
            __m256i f = _mm256_add_epi16(sibling_base->f256[v], coord_to_feature_simd[flip->pos][v]);
            uint64_t flipped = flip->flip;
            for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group, flipped >>= 16) f = _mm256_add_epi16(f, eval_move_flipped_16bit[static_cast<uint16_t>(flipped)][group][v]);
            eval->features[eval->feature_idx].f256[v] = f;
        }
        return;
    }
#endif

    const Bit_groups16 flipped_group(flip->flip);
    __m256i f0 = _mm256_sub_epi16(sibling_base->f256[0], coord_to_feature_simd[flip->pos][0]);
    __m256i f1 = _mm256_sub_epi16(sibling_base->f256[1], coord_to_feature_simd[flip->pos][1]);
    __m256i f2 = _mm256_sub_epi16(sibling_base->f256[2], coord_to_feature_simd[flip->pos][2]);
    __m256i f3 = _mm256_sub_epi16(sibling_base->f256[3], coord_to_feature_simd[flip->pos][3]);
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) {
        const uint16_t flipped = flipped_group[i];
        f0 = _mm256_add_epi16(f0, eval_move_unflipped_16bit[flipped][i][0]);
        f1 = _mm256_add_epi16(f1, eval_move_unflipped_16bit[flipped][i][1]);
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[flipped][i][2]);
        f3 = _mm256_add_epi16(f3, eval_move_unflipped_16bit[flipped][i][3]);
    }
    ++eval->feature_idx;
    eval->features[eval->feature_idx].f256[0] = f0;
    eval->features[eval->feature_idx].f256[1] = f1;
    eval->features[eval->feature_idx].f256[2] = f2;
    eval->features[eval->feature_idx].f256[3] = f3;
}

/*
    @brief move evaluation features

        put cell        2 -> 1 (empty -> opponent)  sub
        player discs    0 -> 1 (player -> opponent) add
        opponent discs  1 -> 0 (player -> opponent) sub
        flipped discs   1 -> 1 (opponent -> opponent)
        empty cells     2 -> 2 (empty -> empty)
    
    @param eval                 evaluation features
    @param flip                 flip information
*/
inline void eval_move(Eval_search *eval, const Flip *flip, const Board *board) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
    // side switch and put cell 1 -> 2
    __m256i f0 = _mm256_sub_epi16(eval_index_complement_with_move[flip->pos][0], eval->features[eval->feature_idx].f256[0]);
    __m256i f1 = _mm256_sub_epi16(eval_index_complement_with_move[flip->pos][1], eval->features[eval->feature_idx].f256[1]);
    __m256i f2 = _mm256_sub_epi16(eval_index_complement_with_move[flip->pos][2], eval->features[eval->feature_idx].f256[2]);
    __m256i f3 = _mm256_sub_epi16(eval_index_complement_with_move[flip->pos][3], eval->features[eval->feature_idx].f256[3]);
    uint64_t flipped = flip->flip;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 4
#endif
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) { // 64 bit / 16 bit = 4
        // flipped discs 0 -> 2 after the side switch
        const uint16_t mask = static_cast<uint16_t>(flipped);
        flipped >>= 16;
        f0 = _mm256_add_epi16(f0, eval_move_flipped_16bit[mask][i][0]);
        f1 = _mm256_add_epi16(f1, eval_move_flipped_16bit[mask][i][1]);
        f2 = _mm256_add_epi16(f2, eval_move_flipped_16bit[mask][i][2]);
        f3 = _mm256_add_epi16(f3, eval_move_flipped_16bit[mask][i][3]);
    }
    ++eval->feature_idx;
    eval->features[eval->feature_idx].f256[0] = f0;
    eval->features[eval->feature_idx].f256[1] = f1;
    eval->features[eval->feature_idx].f256[2] = f2;
    eval->features[eval->feature_idx].f256[3] = f3;

#ifdef EGAROUCID_NNUE_OWN_LANES
        nnue_lanes_move(eval, flip);
#endif
        return;
    }
#endif

    const Bit_groups16 flipped_group(flip->flip);
    const Bit_groups16 player_group(board->player);
    const Bit_groups16 opponent_group(board->opponent);
    __m256i f0, f1, f2, f3;
    uint16_t unflipped_p;
    uint16_t unflipped_o;
    // put cell 2 -> 1
    f0 = _mm256_sub_epi16(eval->features[eval->feature_idx].f256[0], coord_to_feature_simd[flip->pos][0]);
    f1 = _mm256_sub_epi16(eval->features[eval->feature_idx].f256[1], coord_to_feature_simd[flip->pos][1]);
    f2 = _mm256_sub_epi16(eval->features[eval->feature_idx].f256[2], coord_to_feature_simd[flip->pos][2]);
    f3 = _mm256_sub_epi16(eval->features[eval->feature_idx].f256[3], coord_to_feature_simd[flip->pos][3]);
    for (int i = 0; i < HW2 / 16; ++i) { // 64 bit / 16 bit = 4
        // player discs 0 -> 1
        unflipped_p = ~flipped_group[i] & player_group[i];
        f0 = _mm256_add_epi16(f0, eval_move_unflipped_16bit[unflipped_p][i][0]);
        f1 = _mm256_add_epi16(f1, eval_move_unflipped_16bit[unflipped_p][i][1]);
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[unflipped_p][i][2]);
        f3 = _mm256_add_epi16(f3, eval_move_unflipped_16bit[unflipped_p][i][3]);
        // opponent discs 1 -> 0
        unflipped_o = ~flipped_group[i] & opponent_group[i];
        f0 = _mm256_sub_epi16(f0, eval_move_unflipped_16bit[unflipped_o][i][0]);
        f1 = _mm256_sub_epi16(f1, eval_move_unflipped_16bit[unflipped_o][i][1]);
        f2 = _mm256_sub_epi16(f2, eval_move_unflipped_16bit[unflipped_o][i][2]);
        f3 = _mm256_sub_epi16(f3, eval_move_unflipped_16bit[unflipped_o][i][3]);
    }
    ++eval->feature_idx;
    eval->features[eval->feature_idx].f256[0] = f0;
    eval->features[eval->feature_idx].f256[1] = f1;
    eval->features[eval->feature_idx].f256[2] = f2;
    eval->features[eval->feature_idx].f256[3] = f3;
#ifdef EGAROUCID_NNUE_OWN_LANES
    nnue_lanes_move(eval, flip);
#endif
}

/*
    @brief undo evaluation features

    @param eval                 evaluation features
*/
inline void eval_undo(Eval_search *eval) {
    --eval->feature_idx;
}

/*
    @brief pass evaluation features

        player discs    0 -> 1 (player -> opponent) add
        opponent discs  1 -> 0 (player -> opponent) sub

    @param eval                 evaluation features
*/
inline void eval_pass(Eval_search *eval, const Board *board) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
    for (int i = 0; i < N_EVAL_VECTORS; ++i) {
        eval->features[eval->feature_idx].f256[i] =
            _mm256_sub_epi16(eval_index_complement[i], eval->features[eval->feature_idx].f256[i]);
    }

#ifdef EGAROUCID_NNUE_OWN_LANES
        eval->nnue_pass_parity ^= 1;
#endif
        return;
    }
#endif

    const Bit_groups16 player_group(board->player);
    const Bit_groups16 opponent_group(board->opponent);
    __m256i f0, f1, f2, f3;
    f0 = eval->features[eval->feature_idx].f256[0];
    f1 = eval->features[eval->feature_idx].f256[1];
    f2 = eval->features[eval->feature_idx].f256[2];
    f3 = eval->features[eval->feature_idx].f256[3];
    for (int i = 0; i < HW2 / 16; ++i) { // 64 bit / 16 bit = 4
        f0 = _mm256_add_epi16(f0, eval_move_unflipped_16bit[player_group[i]][i][0]);
        f1 = _mm256_add_epi16(f1, eval_move_unflipped_16bit[player_group[i]][i][1]);
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[player_group[i]][i][2]);
        f3 = _mm256_add_epi16(f3, eval_move_unflipped_16bit[player_group[i]][i][3]);
        f0 = _mm256_sub_epi16(f0, eval_move_unflipped_16bit[opponent_group[i]][i][0]);
        f1 = _mm256_sub_epi16(f1, eval_move_unflipped_16bit[opponent_group[i]][i][1]);
        f2 = _mm256_sub_epi16(f2, eval_move_unflipped_16bit[opponent_group[i]][i][2]);
        f3 = _mm256_sub_epi16(f3, eval_move_unflipped_16bit[opponent_group[i]][i][3]);
    }
    eval->features[eval->feature_idx].f256[0] = f0;
    eval->features[eval->feature_idx].f256[1] = f1;
    eval->features[eval->feature_idx].f256[2] = f2;
    eval->features[eval->feature_idx].f256[3] = f3;
#ifdef EGAROUCID_NNUE_OWN_LANES
    eval->nnue_pass_parity ^= 1;
#endif
}




// only corner+block cross edge+2X triangle
// Share parent + player - opponent across all evaluated sibling moves.
inline void eval_prepare_move_endsearch_sibling_base(
    const Eval_search *eval,
    const Board *board,
    __m256i *sibling_base
) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
        *sibling_base = _mm256_sub_epi16(eval_index_complement[2], eval->features[eval->feature_idx].f256[2]);
        return;
    }
#endif

    const Bit_groups16 player_group(board->player);
    const Bit_groups16 opponent_group(board->opponent);
    __m256i f2 = eval->features[eval->feature_idx].f256[2];
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) {
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[player_group[i]][i][2]);
        f2 = _mm256_sub_epi16(f2, eval_move_unflipped_16bit[opponent_group[i]][i][2]);
    }
    *sibling_base = f2;
}

inline void eval_move_endsearch_from_sibling_base(
    Eval_search *eval,
    const Flip *flip,
    const __m256i *sibling_base
) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
        __m256i f = _mm256_add_epi16(*sibling_base, coord_to_feature_simd[flip->pos][2]);
        uint64_t flipped = flip->flip;
        for (int group = 0; group < N_SIMD_EVAL_FEATURE_GROUP; ++group, flipped >>= 16) f = _mm256_add_epi16(f, eval_move_flipped_16bit[static_cast<uint16_t>(flipped)][group][2]);
        eval->features[++eval->feature_idx].f256[2] = f;
        return;
    }
#endif

    const Bit_groups16 flipped_group(flip->flip);
    __m256i f2 = _mm256_sub_epi16(*sibling_base, coord_to_feature_simd[flip->pos][2]);
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) {
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[flipped_group[i]][i][2]);
    }
    ++eval->feature_idx;
    eval->features[eval->feature_idx].f256[2] = f2;
}

inline void eval_move_endsearch(Eval_search *eval, const Flip *flip, const Board *board) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
    // side switch and put cell 1 -> 2
    __m256i f2 = _mm256_sub_epi16(eval_index_complement_with_move[flip->pos][2], eval->features[eval->feature_idx].f256[2]);
    uint64_t flipped = flip->flip;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 4
#endif
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) {
        // flipped discs 0 -> 2 after the side switch
        f2 = _mm256_add_epi16(f2, eval_move_flipped_16bit[static_cast<uint16_t>(flipped)][i][2]);
        flipped >>= 16;
    }
    ++eval->feature_idx;
    eval->features[eval->feature_idx].f256[2] = f2;
        return;
    }
#endif

    const Bit_groups16 flipped_group(flip->flip);
    const Bit_groups16 player_group(board->player);
    const Bit_groups16 opponent_group(board->opponent);
    // put cell 2 -> 1
    __m256i f2 = _mm256_sub_epi16(eval->features[eval->feature_idx].f256[2], coord_to_feature_simd[flip->pos][2]);
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) {
        // player discs 0 -> 1
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[~flipped_group[i] & player_group[i]][i][2]);
        // opponent discs 1 -> 0
        f2 = _mm256_sub_epi16(f2, eval_move_unflipped_16bit[~flipped_group[i] & opponent_group[i]][i][2]);
    }
    ++eval->feature_idx;
    eval->features[eval->feature_idx].f256[2] = f2;
}

inline void eval_undo_endsearch(Eval_search *eval) {
    --eval->feature_idx;
}

inline void eval_pass_endsearch(Eval_search *eval, const Board *board) {
#ifndef EGAROUCID_EVAL_NNUE_PATTERNS
    if (eval_use_ternary_complement()) {
    eval->features[eval->feature_idx].f256[2] =
        _mm256_sub_epi16(eval_index_complement[2], eval->features[eval->feature_idx].f256[2]);
        return;
    }
#endif

    const Bit_groups16 player_group(board->player);
    const Bit_groups16 opponent_group(board->opponent);
    __m256i f2 = eval->features[eval->feature_idx].f256[2];
    for (int i = 0; i < N_SIMD_EVAL_FEATURE_GROUP; ++i) {
        f2 = _mm256_add_epi16(f2, eval_move_unflipped_16bit[player_group[i]][i][2]);
        f2 = _mm256_sub_epi16(f2, eval_move_unflipped_16bit[opponent_group[i]][i][2]);
    }
    eval->features[eval->feature_idx].f256[2] = f2;
}
