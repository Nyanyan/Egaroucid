/*
    Egaroucid Project

    @file multi_probcut.hpp
        MPC (Multi-ProbCut)
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <iostream>
#include <cassert>
#include "board.hpp"
#include "evaluate.hpp"
#include "search.hpp"
#include "mpc_probe.hpp"
#include "midsearch.hpp"
#include "util.hpp"

#if defined(EGAROUCID_NNUE_MPC_DEEP_HEADER) && !defined(EGAROUCID_NNUE_MPC_NET)
#error EGAROUCID_NNUE_MPC_DEEP_HEADER requires EGAROUCID_NNUE_MPC_NET
#endif

constexpr int USE_MPC_MIN_DEPTH = 3;

//constexpr int MPC_ADD_DEPTH_VALUE_THRESHOLD = 5;
//constexpr int MPC_SUB_DEPTH_VALUE_THRESHOLD = 20;
constexpr double MPC_ERROR_SCALE = 1.0;
constexpr int MPC_ERROR0_OFFSET = 3;
constexpr int MPC_DEPTH_NUMERATOR = 2;
constexpr int MPC_DEPTH_DENOMINATOR = 5;
#ifndef MID_MPC_SHALLOW_DEPTH_OFFSET
    #define MID_MPC_SHALLOW_DEPTH_OFFSET 0
#endif
#ifndef END_MPC_SHALLOW_DEPTH_OFFSET
    #define END_MPC_SHALLOW_DEPTH_OFFSET 0
#endif
static_assert((MID_MPC_SHALLOW_DEPTH_OFFSET & 1) == 0);
static_assert((END_MPC_SHALLOW_DEPTH_OFFSET & 1) == 0);
#ifndef MPC_SIGMA_SCALE
    #define MPC_SIGMA_SCALE 1.0
#endif
#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
    // midgame: margin multiplier exp(B * (u - mean u for the disc count)); off by default (no gain in
    // warm searches, reports/20261019_2_nnue_speed_accuracy.md)
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_B
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_B 0.0
    #endif
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_MIN_DEPTH
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_MIN_DEPTH 8  // shallower nodes keep the plain margins (the network costs a little)
    #endif
    // endgame: clamp(K exp(B u_dev), LO, HI) at depths >= MIN_DEPTH; B = 0.3 in 0.75-1.33 had fewer 読み切り
    // mistakes at the same time (bin/yomikiritest.py, reports/20261019_3_yomikiri_mpc_clock_report.md)
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_END
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_END 1
    #endif
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_END_B
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_END_B 0.3
    #endif
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_END_MIN_DEPTH
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_END_MIN_DEPTH 10
    #endif
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_END_K
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_END_K 1.0
    #endif
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_END_LO
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_END_LO 0.75
    #endif
    #ifndef EGAROUCID_NNUE_MPC_UNCERTAINTY_END_HI
        #define EGAROUCID_NNUE_MPC_UNCERTAINTY_END_HI 1.33
    #endif
#endif
#ifdef EGAROUCID_NNUE
    #ifndef EGAROUCID_NNUE_END_MPC_SCALE
        // factor on the endgame MPC margins (they were fitted with the pattern evaluation; the NNUE
        // values have about 10% smaller errors), for depths >= EGAROUCID_NNUE_END_MPC_SCALE_MIN_DEPTH
        #define EGAROUCID_NNUE_END_MPC_SCALE 1.0
    #endif
    #ifndef EGAROUCID_NNUE_END_MPC_SCALE_MIN_DEPTH
        #define EGAROUCID_NNUE_END_MPC_SCALE_MIN_DEPTH 10
    #endif
#endif
#if defined(EGAROUCID_NNUE) && defined(EGAROUCID_NNUE_MID_SIGMA_REFIT)
    #include "nnue/nnue_mid_sigma_correction.hpp"
#endif
#ifndef MID_MPC_SIGMA_EXTRA_SCALE
    // extra factor on the midgame MPC sigma (an evaluation other than the one it was fitted on).
    // The sigma was fitted with the pattern evaluation; the NNUE build's shallow/deep errors are 5-13%
    // smaller (more so in lopsided positions), and with the same margins it cut less and visited more
    // nodes there. 0.9 gives the pattern build's wrong-cut rate (reports/20261020_1_node_count_analysis.md).
    #ifdef EGAROUCID_NNUE
        #define MID_MPC_SIGMA_EXTRA_SCALE 0.9
    #else
        #define MID_MPC_SIGMA_EXTRA_SCALE 1.0
    #endif
#endif
#if defined(MID_MPC_SIGMA_SCALE_74) || \
    defined(MID_MPC_SIGMA_SCALE_88) || \
    defined(MID_MPC_SIGMA_SCALE_93) || \
    defined(MID_MPC_SIGMA_SCALE_98) || \
    defined(MID_MPC_SIGMA_SCALE_99) || \
    defined(MID_MPC_SIGMA_SCALE_999) || \
    defined(MID_MPC_SIGMA_SCALE_99_9)
    #error MID_MPC_SIGMA_SCALE_* was replaced by MPC_SELECTIVITY_Z_MID in level.hpp
#endif
#ifndef MPC_PROBCUT_G_OFFSET
    #define MPC_PROBCUT_G_OFFSET 0.3
#endif
#ifndef MID_MPC_RECALIBRATED_VARIANT
    #define MID_MPC_RECALIBRATED_VARIANT 0
#endif
#if MID_MPC_RECALIBRATED_VARIANT < 0 || MID_MPC_RECALIBRATED_VARIANT > 5
    #error MID_MPC_RECALIBRATED_VARIANT must be an index from 0 through 5
#endif
#if MID_MPC_RECALIBRATED_VARIANT != 0 && MID_MPC_SHALLOW_DEPTH_OFFSET != 0
    #error MID_MPC_SHALLOW_DEPTH_OFFSET must stay zero for a recalibrated variant
#endif
#ifndef MID_MPC_POLICY_VARIANT
    #define MID_MPC_POLICY_VARIANT 1
#endif
#if MID_MPC_POLICY_VARIANT < 0 || MID_MPC_POLICY_VARIANT > 1
    #error MID_MPC_POLICY_VARIANT must be 0 or 1
#endif
#if MID_MPC_POLICY_VARIANT != 0 && MID_MPC_RECALIBRATED_VARIANT != 0
    #error MID_MPC_POLICY_VARIANT and MID_MPC_RECALIBRATED_VARIANT cannot be combined
#endif
#ifndef MID_MPC_POLICY_USE_DIRECTIONAL_COEFFICIENTS
    #define MID_MPC_POLICY_USE_DIRECTIONAL_COEFFICIENTS MID_MPC_POLICY_VARIANT
#endif
#ifndef MID_MPC_POLICY_USE_DEPTH_TABLE
    #define MID_MPC_POLICY_USE_DEPTH_TABLE MID_MPC_POLICY_VARIANT
#endif
#ifndef MID_MPC_POLICY_USE_GATE_TABLE
    #define MID_MPC_POLICY_USE_GATE_TABLE MID_MPC_POLICY_VARIANT
#endif
#ifndef END_MPC_SIGMA_MODEL_VARIANT
    #define END_MPC_SIGMA_MODEL_VARIANT 0
#endif
#if END_MPC_SIGMA_MODEL_VARIANT < 0 || END_MPC_SIGMA_MODEL_VARIANT > 2
    #error END_MPC_SIGMA_MODEL_VARIANT must be 0, 1, or 2
#endif
#ifndef END_MPC_POLICY_VARIANT
    #define END_MPC_POLICY_VARIANT 1
#endif
#if END_MPC_POLICY_VARIANT < 0 || END_MPC_POLICY_VARIANT > 1
    #error END_MPC_POLICY_VARIANT must be 0 or 1
#endif

/*
    @brief constants for ProbCut error calculation
*/
#if MID_MPC_RECALIBRATED_VARIANT == 1
// Four plies shallower; root-CV-filtered coefficient refit (ridge 1).
constexpr double probcut_a = 0.82401064177795602;
constexpr double probcut_b = -4.707256854709466;
constexpr double probcut_c = 1.195936197029992;
constexpr double probcut_d = -0.51602485095990669;
constexpr double probcut_e = 6.2720872514018389;
constexpr double probcut_f = 4.1311395597893092;
constexpr double probcut_g = 1.8452655938095068;
#elif MID_MPC_RECALIBRATED_VARIANT == 2
// Two plies shallower; root-CV-filtered coefficient refit (ridge 10).
constexpr double probcut_a = 0.83654221440046617;
constexpr double probcut_b = -4.7141339417062573;
constexpr double probcut_c = 1.1595957590980255;
constexpr double probcut_d = -0.52741323914425797;
constexpr double probcut_e = 6.4488921340359813;
constexpr double probcut_f = 3.9629396156378216;
constexpr double probcut_g = 1.8652402791855631;
#elif MID_MPC_RECALIBRATED_VARIANT == 3
// Production shallow depth; root-CV-filtered coefficient refit (ridge 10).
constexpr double probcut_a = 0.83953848974506118;
constexpr double probcut_b = -4.7144109706221009;
constexpr double probcut_c = 1.1562994186860498;
constexpr double probcut_d = -0.5266829769832837;
constexpr double probcut_e = 6.4194366178442852;
constexpr double probcut_f = 3.9616392064435049;
constexpr double probcut_g = 1.8537318252529329;
#elif MID_MPC_RECALIBRATED_VARIANT == 4
// Two plies deeper; root-CV-filtered coefficient refit (ridge 3).
constexpr double probcut_a = 0.81802231199785347;
constexpr double probcut_b = -4.7208452849479272;
constexpr double probcut_c = 1.1454184012830171;
constexpr double probcut_d = -0.52880205200077901;
constexpr double probcut_e = 6.4682004696076323;
constexpr double probcut_f = 3.9772925548531921;
constexpr double probcut_g = 1.9224434471584249;
#elif MID_MPC_RECALIBRATED_VARIANT == 5
// Four plies deeper; root-CV-filtered coefficient refit (ridge 3).
constexpr double probcut_a = 0.82597593080465503;
constexpr double probcut_b = -4.71706030657485;
constexpr double probcut_c = 1.1552618089448403;
constexpr double probcut_d = -0.52298829335719277;
constexpr double probcut_e = 6.458107516892567;
constexpr double probcut_f = 3.9807918334215708;
constexpr double probcut_g = 1.8945888345974715;
#else
constexpr double probcut_a = 0.8335834703936896;
constexpr double probcut_b = -4.71778909968251;
constexpr double probcut_c = 1.1467905781538477;
constexpr double probcut_d = -0.5274699259330169;
constexpr double probcut_e = 6.5091001393587335;
constexpr double probcut_f = 3.9546352081550378;
constexpr double probcut_g = 1.5719077939546169 + MPC_PROBCUT_G_OFFSET;
#endif

/*
    Direction-specific midgame coefficients selected by minimizing the
    measured shallow-search plus remaining deep-search time, subject to the
    development and verification samples not increasing 2-disc or 4-disc
    wrong cuts.  Variant zero keeps the historical symmetric model.
*/
#if MID_MPC_POLICY_USE_DIRECTIONAL_COEFFICIENTS
constexpr double probcut_high_a = 0.7935834703936896;
constexpr double probcut_high_b = -4.86778909968251;
constexpr double probcut_high_c = 1.0967905781538476;
constexpr double probcut_high_d = -0.5574699259330169;
constexpr double probcut_high_e = 6.5091001393587335;
constexpr double probcut_high_f = 3.9546352081550378;
constexpr double probcut_high_g = 1.7719077939546168;

constexpr double probcut_low_a = 0.8335834703936896;
constexpr double probcut_low_b = -4.71778909968251;
constexpr double probcut_low_c = 1.1467905781538477;
constexpr double probcut_low_d = -0.5274699259330169;
constexpr double probcut_low_e = 6.5091001393587335;
constexpr double probcut_low_f = 3.9546352081550378;
constexpr double probcut_low_g = 1.871907793954617;
#else
constexpr double probcut_high_a = probcut_a;
constexpr double probcut_high_b = probcut_b;
constexpr double probcut_high_c = probcut_c;
constexpr double probcut_high_d = probcut_d;
constexpr double probcut_high_e = probcut_e;
constexpr double probcut_high_f = probcut_f;
constexpr double probcut_high_g = probcut_g;

constexpr double probcut_low_a = probcut_a;
constexpr double probcut_low_b = probcut_b;
constexpr double probcut_low_c = probcut_c;
constexpr double probcut_low_d = probcut_d;
constexpr double probcut_low_e = probcut_e;
constexpr double probcut_low_f = probcut_f;
constexpr double probcut_low_g = probcut_g;
#endif

constexpr int MID_MPC_POLICY_MIN_DEPTH = 3;
constexpr int MID_MPC_POLICY_MAX_DEPTH = 16;
constexpr int MID_MPC_POLICY_SIZE =
    MID_MPC_POLICY_MAX_DEPTH - MID_MPC_POLICY_MIN_DEPTH + 1;
constexpr int MID_MPC_POLICY_SHALLOW_DEPTH[MID_MPC_POLICY_SIZE] = {
    1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 4, 7, 6
};
constexpr int MID_MPC_POLICY_HIGH_GATE_SLACK[MID_MPC_POLICY_SIZE] = {
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 3
};
constexpr int MID_MPC_POLICY_LOW_GATE_SLACK[MID_MPC_POLICY_SIZE] = {
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 6, 3, 3
};

#if defined(EGAROUCID_MPC_RUNTIME_TUNING)
inline bool mid_mpc_runtime_tuning_enabled = false;
inline double mid_mpc_runtime_high_coefficients[7] = {};
inline double mid_mpc_runtime_low_coefficients[7] = {};
inline int mid_mpc_runtime_shallow_depth[HW2 - 2] = {};
inline int mid_mpc_runtime_high_gate_slack[HW2 - 2] = {};
inline int mid_mpc_runtime_low_gate_slack[HW2 - 2] = {};

inline void mid_mpc_runtime_tuning_reset() {
    constexpr double high_coefficients[7] = {
        probcut_high_a, probcut_high_b, probcut_high_c, probcut_high_d,
        probcut_high_e, probcut_high_f, probcut_high_g
    };
    constexpr double low_coefficients[7] = {
        probcut_low_a, probcut_low_b, probcut_low_c, probcut_low_d,
        probcut_low_e, probcut_low_f, probcut_low_g
    };
    for (int i = 0; i < 7; ++i) {
        mid_mpc_runtime_high_coefficients[i] = high_coefficients[i];
        mid_mpc_runtime_low_coefficients[i] = low_coefficients[i];
    }
    for (int depth = 0; depth < HW2 - 2; ++depth) {
        mid_mpc_runtime_shallow_depth[depth] = -1;
        mid_mpc_runtime_high_gate_slack[depth] = -1;
        mid_mpc_runtime_low_gate_slack[depth] = -1;
    }
    mid_mpc_runtime_tuning_enabled = true;
}
#endif

#if END_MPC_SIGMA_MODEL_VARIANT == 1
// Root-balanced, positivity-constrained Bernstein refit (prior 0.03).
constexpr double probcut_end_a = -1.0;
constexpr double probcut_end_b = -11.448275;
constexpr double probcut_end_c = -0.009220543666708233;
constexpr double probcut_end_d = 0.1244938461474535;
constexpr double probcut_end_e = 1.5497336326511917;
constexpr double probcut_end_f = 6.930503478663672;
#elif END_MPC_SIGMA_MODEL_VARIANT == 2
// Search-depth-domain-balanced, positivity-constrained refit (prior 3).
constexpr double probcut_end_a = -1.0;
constexpr double probcut_end_b = -5.73455;
constexpr double probcut_end_c = -0.061512649507899114;
constexpr double probcut_end_d = 0.49761744911268796;
constexpr double probcut_end_e = 3.3512295919218524;
constexpr double probcut_end_f = 8.023007749425771;
#else
constexpr double probcut_end_a = -1.3182333120273682;
constexpr double probcut_end_b = -6.99290557735024;
constexpr double probcut_end_c = -0.05280654146244756;
constexpr double probcut_end_d = 0.48284187178125065;
constexpr double probcut_end_e = 5.289589936037036;
constexpr double probcut_end_f = 11.940601436361513;
#endif

#if END_MPC_POLICY_VARIANT == 1
constexpr double probcut_end_high_a = -1.4382333120273683;
constexpr double probcut_end_high_b = -7.29290557735024;
constexpr double probcut_end_high_c = -0.058806541462447556;
constexpr double probcut_end_high_d = 0.48284187178125065;
constexpr double probcut_end_high_e = 5.289589936037036;
constexpr double probcut_end_high_f = 11.940601436361513;

constexpr double probcut_end_low_a = -1.3982333120273682;
constexpr double probcut_end_low_b = -7.29290557735024;
constexpr double probcut_end_low_c = -0.06480654146244756;
constexpr double probcut_end_low_d = 0.3828418717812507;
constexpr double probcut_end_low_e = 5.289589936037036;
constexpr double probcut_end_low_f = 11.940601436361513;
#else
constexpr double probcut_end_high_a = probcut_end_a;
constexpr double probcut_end_high_b = probcut_end_b;
constexpr double probcut_end_high_c = probcut_end_c;
constexpr double probcut_end_high_d = probcut_end_d;
constexpr double probcut_end_high_e = probcut_end_e;
constexpr double probcut_end_high_f = probcut_end_f;

constexpr double probcut_end_low_a = probcut_end_a;
constexpr double probcut_end_low_b = probcut_end_b;
constexpr double probcut_end_low_c = probcut_end_c;
constexpr double probcut_end_low_d = probcut_end_d;
constexpr double probcut_end_low_e = probcut_end_e;
constexpr double probcut_end_low_f = probcut_end_f;
#endif

/*
    Recalibrated endgame MPC model.  The tables were fitted from exact-labelled
    search contexts and are intentionally restricted to their covered range.
    Outside depth 10--18 and selectivity 74--93, the generic polynomial model
    selected by END_MPC_SIGMA_MODEL_VARIANT is used.

    Variant 0 is the production table.  Experimental variants 1--4 contain
    candidate-specific shallow depths and independently refitted sigma, tail,
    and integer-margin tables; they are selected only at compile time.
*/
constexpr int END_MPC_MODEL_MIN_DEPTH = 10;
constexpr int END_MPC_MODEL_MAX_DEPTH = 18;
constexpr int END_MPC_MODEL_SIZE = END_MPC_MODEL_MAX_DEPTH - END_MPC_MODEL_MIN_DEPTH + 1;

#ifndef END_MPC_USE_RECALIBRATED_SHALLOW
    #define END_MPC_USE_RECALIBRATED_SHALLOW 1
#endif
#ifndef END_MPC_USE_STATIC_EVAL_CUT
    #define END_MPC_USE_STATIC_EVAL_CUT 1
#endif
#ifndef END_MPC_SHALLOW_GATE_SLACK_VALUE
    #define END_MPC_SHALLOW_GATE_SLACK_VALUE 4
#endif
#ifndef END_MPC_RECALIBRATED_VARIANT
    #define END_MPC_RECALIBRATED_VARIANT 0
#endif
#if END_MPC_RECALIBRATED_VARIANT < 0 || END_MPC_RECALIBRATED_VARIANT > 4
    #error END_MPC_RECALIBRATED_VARIANT must be 0, 1, 2, 3, or 4
#endif
#if MID_MPC_RECALIBRATED_VARIANT != 0 || \
    END_MPC_SIGMA_MODEL_VARIANT != 0 || \
    END_MPC_RECALIBRATED_VARIANT != 0
static_assert(
    MPC_SIGMA_SCALE == 1.0,
    "Coefficient-refitted MPC variants must not be combined with a global sigma multiplier"
);
#endif

constexpr double END_MPC_SHALLOW_CUSHION = 1.10;
constexpr int END_MPC_SHALLOW_GATE_SLACK = END_MPC_SHALLOW_GATE_SLACK_VALUE;
#if END_MPC_RECALIBRATED_VARIANT == 1
// Candidate-specific refit: two plies shallower than the production table.
constexpr int END_MPC_SHALLOW_DEPTH[END_MPC_MODEL_SIZE] = {
    2, 3, 2, 3, 2, 5, 4, 5, 4
};
constexpr double END_MPC_SHALLOW_SIGMA[END_MPC_MODEL_SIZE] = {
    6.3326980278439, 5.4529530431798179, 6.9197790376266193,
    5.3277865054234566, 6.6376090103328362, 4.6405948203129688,
    6.0042595220952615, 4.8872730739065169, 6.3001675601829428
};
constexpr double END_MPC_SHALLOW_LOWER_TAIL[3] = {
    0.789552885360358, 1.2837081017514214, 1.5791057707207159
};
constexpr double END_MPC_SHALLOW_UPPER_TAIL[3] = {
    1.2837081017514214, 1.7370163477927876, 2.023185989592204
};
constexpr int END_MPC_SHALLOW_ERROR_HIGH[3][END_MPC_MODEL_SIZE] = {
    {6, 5, 7, 5, 6, 5, 6, 5, 6},
    {9, 8, 10, 8, 10, 7, 9, 7, 9},
    {11, 10, 13, 10, 12, 9, 11, 9, 11}
};
constexpr int END_MPC_SHALLOW_ERROR_LOW[3][END_MPC_MODEL_SIZE] = {
    {9, 8, 10, 8, 10, 7, 9, 7, 9},
    {13, 11, 14, 11, 13, 9, 12, 10, 13},
    {15, 13, 16, 12, 15, 11, 14, 11, 15}
};
#elif END_MPC_RECALIBRATED_VARIANT == 2
// Candidate-specific refit at the production shallow depths.
constexpr int END_MPC_SHALLOW_DEPTH[END_MPC_MODEL_SIZE] = {
    4, 5, 4, 5, 4, 7, 6, 7, 6
};
constexpr double END_MPC_SHALLOW_SIGMA[END_MPC_MODEL_SIZE] = {
    5.0456062855878052, 4.36382530970134, 5.5198974322357817,
    4.1467431707457258, 5.29876481813961, 4.1417840321439359,
    4.7645333338182132, 4.39259905102411, 4.9794348052161173
};
constexpr double END_MPC_SHALLOW_LOWER_TAIL[3] = {
    0.90581393248366882, 1.2593048635870716, 1.6040972090331176
};
constexpr double END_MPC_SHALLOW_UPPER_TAIL[3] = {
    1.2681395054771365, 1.6880717497488906, 1.981922376417647
};
constexpr int END_MPC_SHALLOW_ERROR_HIGH[3][END_MPC_MODEL_SIZE] = {
    {6, 5, 6, 5, 6, 5, 5, 5, 5},
    {7, 7, 8, 6, 8, 6, 7, 7, 7},
    {9, 8, 10, 8, 10, 8, 9, 8, 9}
};
constexpr int END_MPC_SHALLOW_ERROR_LOW[3][END_MPC_MODEL_SIZE] = {
    {8, 7, 8, 6, 8, 6, 7, 7, 7},
    {10, 9, 11, 8, 10, 8, 9, 9, 10},
    {11, 10, 13, 10, 12, 10, 11, 10, 11}
};
#elif END_MPC_RECALIBRATED_VARIANT == 3
// Candidate-specific refit: two plies deeper than the production table.
constexpr int END_MPC_SHALLOW_DEPTH[END_MPC_MODEL_SIZE] = {
    6, 7, 6, 7, 6, 9, 8, 9, 8
};
constexpr double END_MPC_SHALLOW_SIGMA[END_MPC_MODEL_SIZE] = {
    3.8317143476526434, 3.2712334735982385, 4.3005002683225451,
    3.6092506713620649, 4.4674553342230983, 3.494365212065579,
    4.2444026769614807, 3.69598585206777, 4.5778955029041013
};
constexpr double END_MPC_SHALLOW_LOWER_TAIL[3] = {
    0.91708525979960365, 1.3048989424441473, 1.5674524711029629
};
constexpr double END_MPC_SHALLOW_UPPER_TAIL[3] = {
    1.2227803463994713, 1.6623949252423942, 2.014569665880078
};
constexpr int END_MPC_SHALLOW_ERROR_HIGH[3][END_MPC_MODEL_SIZE] = {
    {4, 4, 5, 4, 5, 4, 5, 4, 5},
    {6, 5, 7, 6, 7, 6, 7, 6, 7},
    {7, 6, 8, 7, 8, 7, 8, 7, 8}
};
constexpr int END_MPC_SHALLOW_ERROR_LOW[3][END_MPC_MODEL_SIZE] = {
    {6, 5, 6, 5, 7, 5, 6, 5, 7},
    {8, 6, 8, 7, 9, 7, 8, 7, 9},
    {9, 8, 10, 8, 10, 8, 10, 9, 11}
};
#elif END_MPC_RECALIBRATED_VARIANT == 4
// Candidate-specific refit: four plies deeper than the production table.
constexpr int END_MPC_SHALLOW_DEPTH[END_MPC_MODEL_SIZE] = {
    8, 9, 8, 9, 8, 11, 10, 11, 10
};
constexpr double END_MPC_SHALLOW_SIGMA[END_MPC_MODEL_SIZE] = {
    2.9102833842355489, 2.69574454400468, 3.3314035290793131,
    2.6991871200643089, 3.6689596387729759, 2.823936957981112,
    3.2845401387793092, 3.0228552777031461, 3.6053853280272969
};
constexpr double END_MPC_SHALLOW_LOWER_TAIL[3] = {
    1.03082745008628, 1.4819276404611397, 1.8010426979580574
};
constexpr double END_MPC_SHALLOW_UPPER_TAIL[3] = {
    1.112865092010288, 1.7180457501437998, 1.85477515335048
};
constexpr int END_MPC_SHALLOW_ERROR_HIGH[3][END_MPC_MODEL_SIZE] = {
    {4, 4, 4, 4, 5, 4, 4, 4, 5},
    {5, 5, 6, 5, 6, 5, 6, 5, 6},
    {6, 6, 7, 6, 8, 6, 7, 6, 8}
};
constexpr int END_MPC_SHALLOW_ERROR_LOW[3][END_MPC_MODEL_SIZE] = {
    {4, 4, 5, 4, 5, 4, 5, 4, 5},
    {6, 6, 7, 6, 7, 6, 7, 6, 7},
    {6, 6, 7, 6, 8, 6, 7, 7, 8}
};
#else
constexpr int END_MPC_SHALLOW_DEPTH[END_MPC_MODEL_SIZE] = {
    4, 5, 4, 5, 4, 7, 6, 7, 6
};
constexpr double END_MPC_SHALLOW_SIGMA[END_MPC_MODEL_SIZE] = {
    4.784937620133198, 4.404753276200285, 5.2572064673113585,
    4.228319028081452, 5.128290894292946, 3.8714224779536655,
    4.498944083748551, 3.5529833917572193, 3.9725633191799896
};
constexpr double END_MPC_SHALLOW_LOWER_TAIL[3] = {
    1.0550310553705888, 1.4922446086063115, 1.7959223408965452
};
constexpr double END_MPC_SHALLOW_UPPER_TAIL[3] = {
    1.0859804512675133, 1.5634343141830378, 1.8446710563924853
};
// ceil((cushion * directional_tail * sigma) * SEARCH_SCORE_SCALE), precomputed for the hot path.
constexpr int END_MPC_SHALLOW_ERROR_HIGH[3][END_MPC_MODEL_SIZE] = {
    {6, 6, 7, 5, 6, 5, 6, 5, 5},
    {8, 8, 9, 7, 9, 7, 8, 6, 7},
    {10, 9, 11, 9, 11, 8, 9, 8, 8}
};
constexpr int END_MPC_SHALLOW_ERROR_LOW[3][END_MPC_MODEL_SIZE] = {
    {6, 6, 7, 6, 7, 5, 6, 5, 5},
    {9, 8, 10, 8, 9, 7, 8, 7, 7},
    {10, 9, 11, 9, 11, 8, 10, 8, 9}
};
#endif

// The static model predicts exact_value = static_eval + bias.  Its independent
// 99% tails are deliberately more conservative than the requested selectivity.
constexpr double END_MPC_STATIC_BIAS = 3.2015961138098543;
constexpr double END_MPC_STATIC_CUSHION = 1.05;
constexpr double END_MPC_STATIC_SIGMA[END_MPC_MODEL_SIZE] = {
    7.451537457705234, 7.716189916857538, 7.9373539190235975,
    8.298192366205916, 8.207674719706846, 7.795496183403784,
    7.969549491857762, 7.768698310940474, 7.755365107145744
};
constexpr double END_MPC_STATIC_LOWER_TAIL = 2.6966500549415615;
constexpr double END_MPC_STATIC_UPPER_TAIL = 3.0400938484780884;
constexpr int END_MPC_STATIC_HIGH_OFFSET[END_MPC_MODEL_SIZE] = {
    18, 19, 20, 21, 21, 19, 20, 19, 19
};
constexpr int END_MPC_STATIC_LOW_OFFSET[END_MPC_MODEL_SIZE] = {
    -27, -28, -29, -30, -30, -29, -29, -29, -28
};

/*
    Generic endgame MPC policy for depths 19--25.  The shallow depth is
    explicit for every deep depth, and the admission condition is independent
    for upper and lower cuts.
*/
constexpr int END_MPC_GENERIC_POLICY_MIN_DEPTH = 19;
constexpr int END_MPC_GENERIC_POLICY_MAX_DEPTH = 25;
constexpr int END_MPC_GENERIC_POLICY_SIZE =
    END_MPC_GENERIC_POLICY_MAX_DEPTH - END_MPC_GENERIC_POLICY_MIN_DEPTH + 1;
constexpr int END_MPC_GENERIC_SHALLOW_DEPTH[END_MPC_GENERIC_POLICY_SIZE] = {
    7, 8, 9, 8, 9, 8, 11
};
constexpr int END_MPC_GENERIC_GATE_HIGH[END_MPC_GENERIC_POLICY_SIZE] = {
    7, 6, 6, 3, 4, 7, 4
};
constexpr int END_MPC_GENERIC_GATE_LOW[END_MPC_GENERIC_POLICY_SIZE] = {
    4, 3, 0, 3, 0, 6, 0
};

inline bool use_recalibrated_end_mpc(uint_fast8_t mpc_level, int depth) {
    return
        mpc_level <= MPC_93_LEVEL &&
        END_MPC_MODEL_MIN_DEPTH <= depth && depth <= END_MPC_MODEL_MAX_DEPTH;
}

inline int end_mpc_shallow_depth(int depth) {
    return END_MPC_SHALLOW_DEPTH[depth - END_MPC_MODEL_MIN_DEPTH];
}

inline int end_mpc_shallow_error(uint_fast8_t mpc_level, int depth, bool high) {
    const int index = depth - END_MPC_MODEL_MIN_DEPTH;
    if constexpr (SEARCH_SCORE_SCALE == 1) {
        return high
            ? END_MPC_SHALLOW_ERROR_HIGH[mpc_level][index]
            : END_MPC_SHALLOW_ERROR_LOW[mpc_level][index];
    }
    const double tail = high ? END_MPC_SHALLOW_LOWER_TAIL[mpc_level] : END_MPC_SHALLOW_UPPER_TAIL[mpc_level];
    return std::ceil(END_MPC_SHALLOW_CUSHION * tail * END_MPC_SHALLOW_SIGMA[index] * SEARCH_SCORE_SCALE);
}

inline int end_mpc_shallow_gate_slack(
    uint_fast8_t mpc_level, int depth, bool high
) {
    (void)mpc_level;
    (void)depth;
    (void)high;
    return END_MPC_SHALLOW_GATE_SLACK * SEARCH_SCORE_SCALE;
}

inline int end_mpc_static_threshold(int depth, int boundary, bool high) {
    const int index = depth - END_MPC_MODEL_MIN_DEPTH;
    if constexpr (SEARCH_SCORE_SCALE == 1) {
        return boundary + (high
            ? END_MPC_STATIC_HIGH_OFFSET[index]
            : END_MPC_STATIC_LOW_OFFSET[index]);
    }
    const double offset = high
        ? -END_MPC_STATIC_BIAS + END_MPC_STATIC_CUSHION * END_MPC_STATIC_LOWER_TAIL * END_MPC_STATIC_SIGMA[index]
        : -END_MPC_STATIC_BIAS - END_MPC_STATIC_CUSHION * END_MPC_STATIC_UPPER_TAIL * END_MPC_STATIC_SIGMA[index];
    return boundary + (high ? std::ceil(offset * SEARCH_SCORE_SCALE) : std::floor(offset * SEARCH_SCORE_SCALE));
}

#if defined(END_PROBCUT_CONTEXT_TRACE)
inline thread_local int end_probcut_context_trace_remaining = 0;
inline thread_local int end_probcut_context_trace_min_depth = 0;
inline thread_local int end_probcut_context_trace_max_depth = HW2;
inline thread_local int end_probcut_context_trace_per_depth_remaining[HW2 + 1] = {};

inline void end_probcut_trace_context(
    const Search *search,
    int deep_depth,
    int shallow_depth,
    int alpha,
    int beta,
    const char *direction,
    int d0_value,
    int legal_count,
    int threshold,
    bool gate_passed,
    bool static_probe,
    uint_fast8_t mpc_level
) {
    if (
        end_probcut_context_trace_remaining <= 0 ||
        deep_depth < end_probcut_context_trace_min_depth ||
        deep_depth > end_probcut_context_trace_max_depth ||
        end_probcut_context_trace_per_depth_remaining[deep_depth] <= 0
    ) {
        return;
    }
    --end_probcut_context_trace_remaining;
    --end_probcut_context_trace_per_depth_remaining[deep_depth];
    std::cout
        << "END_PROBCUT_CONTEXT_V2\t"
        << search->board.to_str() << '\t'
        << deep_depth << '\t'
        << shallow_depth << '\t'
        << static_cast<int>(search->n_discs) << '\t'
        << static_cast<int>(search->n_discs - search->root_n_discs) << '\t'
        << search_score_to_disc(alpha) << '\t'
        << search_score_to_disc(beta) << '\t'
        << direction << '\t'
        << search_score_to_disc(d0_value) << '\t'
        << legal_count << '\t'
        << static_cast<int>(mpc_level) << '\t'
        << search_score_to_disc(threshold) << '\t'
        << static_cast<int>(gate_passed) << '\t'
        << static_cast<int>(static_probe)
        << '\n';
}
#endif


#if USE_MPC_PRE_CALCULATION
int mpc_error[N_SELECTIVITY_LEVEL][HW2 + 1][HW2 - 3][HW2 - 3];
int mpc_error_low[N_SELECTIVITY_LEVEL][HW2 + 1][HW2 - 3][HW2 - 3];
int mpc_error_end[N_SELECTIVITY_LEVEL][HW2 + 1][HW2 - 3];
int mpc_error_end_low[N_SELECTIVITY_LEVEL][HW2 + 1][HW2 - 3];
#endif

/*
    @brief ProbCut error calculation for midgame

    @param n_discs              number of discs on the board
    @param depth1               depth of shallow search
    @param depth2               depth of deep search
    @return expected error
*/
inline double probcut_sigma(int n_discs, int depth1, int depth2) {
    double res = probcut_a * ((double)n_discs / 64.0) + probcut_b * ((double)depth1 / 60.0) + probcut_c * ((double)depth2 / 60.0);
    res = probcut_d * res * res * res + probcut_e * res * res + probcut_f * res + probcut_g;
    return MPC_SIGMA_SCALE * res;
}

inline double probcut_sigma_mid_direction(
    int n_discs,
    int depth1,
    int depth2,
    bool high
) {
    double a = high ? probcut_high_a : probcut_low_a;
    double b = high ? probcut_high_b : probcut_low_b;
    double c = high ? probcut_high_c : probcut_low_c;
    double d = high ? probcut_high_d : probcut_low_d;
    double e = high ? probcut_high_e : probcut_low_e;
    double f = high ? probcut_high_f : probcut_low_f;
    double g = high ? probcut_high_g : probcut_low_g;
#if defined(EGAROUCID_MPC_RUNTIME_TUNING)
    if (mid_mpc_runtime_tuning_enabled) {
        const double *coefficients = high
            ? mid_mpc_runtime_high_coefficients
            : mid_mpc_runtime_low_coefficients;
        a = coefficients[0];
        b = coefficients[1];
        c = coefficients[2];
        d = coefficients[3];
        e = coefficients[4];
        f = coefficients[5];
        g = coefficients[6];
    }
#endif
    double res =
        a * ((double)n_discs / 64.0) +
        b * ((double)depth1 / 60.0) +
        c * ((double)depth2 / 60.0);
    res = d * res * res * res + e * res * res + f * res + g;
#if defined(EGAROUCID_NNUE) && defined(EGAROUCID_NNUE_MID_SIGMA_REFIT)
    // NNUE refit (replaces MID_MPC_SIGMA_EXTRA_SCALE): the same safety as the pattern build at every disc
    // count and depth, sigma * exp(c . [1, (discs - 28) / 14, s / 13, (D - s) / 13, s == 0])
    {
        const double *cc = high ? NNUE_MID_SIGMA_CORRECTION_HIGH : NNUE_MID_SIGMA_CORRECTION_LOW;
        const double phi[5] = {1.0, (n_discs - 28.0) / 14.0, depth1 / 13.0, (depth2 - depth1) / 13.0, depth1 == 0 ? 1.0 : 0.0};
        double x = 0.0;
        for (int i = 0; i < 5; ++i) {
            x += cc[i] * phi[i];
        }
        return MPC_SIGMA_SCALE * std::exp(x) * res;
    }
#else
    return MPC_SIGMA_SCALE * MID_MPC_SIGMA_EXTRA_SCALE * res;
#endif
}

/*
    @brief ProbCut error calculation for endgame

    @param n_discs              number of discs on the board
    @param depth                depth of shallow search
    @return expected error
*/
inline double probcut_sigma_end_direction(int n_discs, int depth, bool high) {
    const double a = high ? probcut_end_high_a : probcut_end_low_a;
    const double b = high ? probcut_end_high_b : probcut_end_low_b;
    const double c = high ? probcut_end_high_c : probcut_end_low_c;
    const double d = high ? probcut_end_high_d : probcut_end_low_d;
    const double e = high ? probcut_end_high_e : probcut_end_low_e;
    const double f = high ? probcut_end_high_f : probcut_end_low_f;
    double res = a * ((double)n_discs / 64.0) + b * ((double)depth / 60.0);
    res = c * res * res * res + d * res * res + e * res + f;
    return MPC_SIGMA_SCALE * res;
}

inline double probcut_sigma_end(int n_discs, int depth) {
    return probcut_sigma_end_direction(n_discs, depth, true);
}

inline int probcut_error_end(uint_fast8_t mpc_level, double sigma) {
    return ceil((
        MPC_ERROR_SCALE * MPC_SELECTIVITY_Z_END[mpc_level] * sigma
    ) * SEARCH_SCORE_SCALE);
}

// Historical helper name; it has always represented the endgame/base table.
inline int probcut_error(uint_fast8_t mpc_level, double sigma) {
    return probcut_error_end(mpc_level, sigma);
}

inline int probcut_error_mid(uint_fast8_t mpc_level, double sigma) {
    return ceil((
        MPC_ERROR_SCALE * MPC_SELECTIVITY_Z_MID[mpc_level] * sigma
    ) * SEARCH_SCORE_SCALE);
}

template<bool IsEndSearch>
constexpr int mpc_shallow_depth(int depth) {
#if defined(EGAROUCID_MPC_RUNTIME_TUNING)
    if constexpr (!IsEndSearch) {
        if (
            mid_mpc_runtime_tuning_enabled &&
            0 <= depth && depth < HW2 - 2 &&
            mid_mpc_runtime_shallow_depth[depth] >= 0
        ) {
            return mid_mpc_runtime_shallow_depth[depth];
        }
    }
#endif
#if END_MPC_POLICY_VARIANT == 1
    if constexpr (IsEndSearch) {
        if (
            END_MPC_GENERIC_POLICY_MIN_DEPTH <= depth &&
            depth <= END_MPC_GENERIC_POLICY_MAX_DEPTH
        ) {
            return END_MPC_GENERIC_SHALLOW_DEPTH[
                depth - END_MPC_GENERIC_POLICY_MIN_DEPTH
            ];
        }
    }
#endif
#if MID_MPC_POLICY_USE_DEPTH_TABLE
    if constexpr (!IsEndSearch) {
        if (MID_MPC_POLICY_MIN_DEPTH <= depth && depth <= MID_MPC_POLICY_MAX_DEPTH) {
            return MID_MPC_POLICY_SHALLOW_DEPTH[depth - MID_MPC_POLICY_MIN_DEPTH];
        }
    }
#endif
    constexpr int recalibrated_mid_offsets[] = {0, -4, -2, 0, 2, 4};
    const int offset = IsEndSearch
        ? END_MPC_SHALLOW_DEPTH_OFFSET
        : (MID_MPC_RECALIBRATED_VARIANT == 0
            ? MID_MPC_SHALLOW_DEPTH_OFFSET
            : recalibrated_mid_offsets[MID_MPC_RECALIBRATED_VARIANT]);
    int result =
        ((depth * MPC_DEPTH_NUMERATOR / MPC_DEPTH_DENOMINATOR) & ~1) +
        (depth & 1) + offset;
    const int minimum = depth & 1;
    const int maximum = depth - 2;
    if (result < minimum) {
        result = minimum;
    }
    if (result > maximum) {
        result = maximum;
    }
    return result;
}


#ifdef EGAROUCID_MPC_U_ENV
// experiment builds: EGAROUCID_MPC_GATE_SLACK = "high,low" or "high,low,high_deep,low_deep,deep_from" overrides the
// midgame shallow-search gate slack (the deep pair from depth deep_from on)
struct Mpc_gate_slack_env {
    bool on = false;
    int h = 0, l = 0, hd = 0, ld = 0, from = 99;
};
inline Mpc_gate_slack_env mpc_gate_slack_from_env() {
    Mpc_gate_slack_env e;
    if (const char *env = std::getenv("EGAROUCID_MPC_GATE_SLACK")) {
        const int k = std::sscanf(env, "%d,%d,%d,%d,%d", &e.h, &e.l, &e.hd, &e.ld, &e.from);
        if (k == 2) {
            e.hd = e.h;
            e.ld = e.l;
            e.on = true;
        } else if (k == 5) {
            e.on = true;
        }
    }
    return e;
}
inline const Mpc_gate_slack_env mpc_gate_slack_env = mpc_gate_slack_from_env();
#endif

inline int mpc_shallow_gate_slack_discs(int depth, bool high, bool is_end_search) {
#ifdef EGAROUCID_MPC_U_ENV
    if (!is_end_search && mpc_gate_slack_env.on) {
        const Mpc_gate_slack_env &e = mpc_gate_slack_env;
        return depth >= e.from ? (high ? e.hd : e.ld) : (high ? e.h : e.l);
    }
#endif
#if defined(EGAROUCID_MPC_RUNTIME_TUNING)
    if (
        mid_mpc_runtime_tuning_enabled && !is_end_search &&
        0 <= depth && depth < HW2 - 2
    ) {
        const int value = high
            ? mid_mpc_runtime_high_gate_slack[depth]
            : mid_mpc_runtime_low_gate_slack[depth];
        if (value >= 0) {
            return value;
        }
    }
#endif
#if END_MPC_POLICY_VARIANT == 1
    if (
        is_end_search &&
        END_MPC_GENERIC_POLICY_MIN_DEPTH <= depth &&
        depth <= END_MPC_GENERIC_POLICY_MAX_DEPTH
    ) {
        const int index = depth - END_MPC_GENERIC_POLICY_MIN_DEPTH;
        return high
            ? END_MPC_GENERIC_GATE_HIGH[index]
            : END_MPC_GENERIC_GATE_LOW[index];
    }
#endif
#if MID_MPC_POLICY_USE_GATE_TABLE
    if (
        !is_end_search &&
        MID_MPC_POLICY_MIN_DEPTH <= depth && depth <= MID_MPC_POLICY_MAX_DEPTH
    ) {
        const int index = depth - MID_MPC_POLICY_MIN_DEPTH;
        return high
            ? MID_MPC_POLICY_HIGH_GATE_SLACK[index]
            : MID_MPC_POLICY_LOW_GATE_SLACK[index];
    }
#endif
    return MPC_ERROR0_OFFSET;
}

inline int mpc_shallow_gate_slack(int depth, bool high, bool is_end_search) {
    return mpc_shallow_gate_slack_discs(depth, high, is_end_search) * SEARCH_SCORE_SCALE;
}

int nega_alpha_ordering_nws(Search *search, int alpha, int depth, Nws_node_hint node_hint, uint64_t legal, const bool is_end_search, const Search_cancellation_context &cancellation);
int nega_alpha_ordering_nws(Search *search, int alpha, int depth, Nws_node_hint node_hint, uint64_t legal, const bool is_end_search, bool *searching);

/*
    Depth-0 value for the MPC gates (side to move). With the NNUE and EGAROUCID_NNUE_LAZY_MPC = C, a
    comparison with a threshold more than C away from the pattern value takes the pattern value,
    and the network runs at most once, for a threshold within C (the same approximation as the
    leaves of the null window search).
*/
struct Mpc_d0 {
    Search *search;
    int value;
#if defined(EGAROUCID_NNUE) && (defined(EGAROUCID_NNUE_LAZY_MPC) || defined(EGAROUCID_NNUE_LAZY_MPC_ALWAYS))
    int raw = 0;
    bool exact = true;
#endif

    int at(int threshold) {
#if defined(EGAROUCID_NNUE) && (defined(EGAROUCID_NNUE_LAZY_MPC) || defined(EGAROUCID_NNUE_LAZY_MPC_ALWAYS))
        if (!exact
#ifndef EGAROUCID_NNUE_LAZY_MPC_ALWAYS
            && value - EGAROUCID_NNUE_LAZY_MPC * SEARCH_SCORE_SCALE <= threshold && threshold <= value + EGAROUCID_NNUE_LAZY_MPC * SEARCH_SCORE_SCALE
#endif
        ) {
            value = mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search, raw, Nnue_lazy_site::mpc_d0);
            exact = true;
        }
#else
        (void)threshold;
#endif
        return value;
    }
    bool ge(int threshold) { return at(threshold) >= threshold; }
    bool le(int threshold) { return at(threshold) <= threshold; }
    // the full value (trace builds log it, so they skip the shortcut to keep log and decision equal)
    int exact_value() {
#if defined(EGAROUCID_NNUE) && (defined(EGAROUCID_NNUE_LAZY_MPC) || defined(EGAROUCID_NNUE_LAZY_MPC_ALWAYS))
        if (!exact) {
            value = mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search, raw, Nnue_lazy_site::mpc_d0);
            exact = true;
        }
#endif
        return value;
    }
#ifdef EGAROUCID_NNUE_LAZY_STATS
    // Register both sides before production comparisons, including a side that
    // an earlier cut short-circuits. Endgame static + shallow gives at most 4.
    int stats_thresholds[4] = {};
    int stats_gate_count = 0;
    void stats_gates(int high, int low) {
        assert(stats_gate_count + 2 <= 4);
        stats_thresholds[stats_gate_count++] = high;
        stats_thresholds[stats_gate_count++] = low;
    }
#endif
};

#ifdef EGAROUCID_NNUE_LAZY_STATS
// A separate guard avoids destructors/copy side effects on the production d0.
// It runs after every production comparison/probe and after probe scopes unwind.
// It never calls exact_value(), at(), ge(), or le(), and never writes d0.
class Mpc_lazy_stats_scope {
    const Mpc_d0 &d0;
    const int depth;
public:
    Mpc_lazy_stats_scope(const Mpc_d0 &value, int d) : d0(value), depth(d) {}
    ~Mpc_lazy_stats_scope() {
        if (depth < 3 || d0.stats_gate_count == 0 || search_uses_separate_shallow_evaluation(d0.search)) return;
        const int raw = mid_evaluate_raw(d0.search);
        const int pattern = mid_evaluate_round<SEARCH_SCORE_SCALE>(raw);
#if defined(EGAROUCID_NNUE_LAZY_MPC) || defined(EGAROUCID_NNUE_LAZY_MPC_ALWAYS)
        const int network = d0.exact ? d0.value
            : mid_evaluate_nnue<SEARCH_SCORE_SCALE>(d0.search, raw, Nnue_lazy_site::diagnostic);
#else
        const int network = d0.value;
#endif
        int distance = INT_MAX;
        bool changed = false;
        for (int i = 0; i < d0.stats_gate_count; ++i) {
            const int gate = d0.stats_thresholds[i];
            distance = std::min(distance, std::abs(pattern - gate));
            // Pairs are registered high (>=), low (<=).
            changed |= (i % 2 == 0) ? ((pattern >= gate) != (network >= gate))
                                    : ((pattern <= gate) != (network <= gate));
        }
        nnue_lazy_hist(depth <= 4 ? 1 : 2, distance, changed);
    }
};
#define EGAROUCID_LAZY_GATES(d0, high, low) (d0).stats_gates(high, low)
#else
#define EGAROUCID_LAZY_GATES(d0, high, low) do {} while (0)
#endif

#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
/*
    Per-position MPC margin multiplier m = clamp(k * exp(b * (u - mean u for the disc count)), lo, hi)
    from the learned uncertainty network. Experiments override the compiled parameters with
    EGAROUCID_MPC_U_MID / EGAROUCID_MPC_U_END = "b,k,lo,hi,min_depth" (b = 0 and k = 1: plain margins)
    in builds with EGAROUCID_MPC_U_ENV.
*/
struct Nnue_mpc_u_params {
    double b, k, lo, hi;
    int min_depth;
    bool on;
};
inline Nnue_mpc_u_params nnue_mpc_u_params_from_env(const char *name, Nnue_mpc_u_params p) {
#ifdef EGAROUCID_MPC_U_ENV  // experiment builds only
    if (const char *env = std::getenv(name)) {
        double b, k, lo, hi;
        int min_depth;
        const bool parsed = std::sscanf(env, "%lf,%lf,%lf,%lf,%d", &b, &k, &lo, &hi, &min_depth) == 5;
        if (parsed && std::isfinite(b) && std::isfinite(k) && std::isfinite(lo) && std::isfinite(hi) &&
            std::fabs(b) <= 4.0 && 0.0 < lo && lo <= hi && hi <= 4.0 && 0.0 < k && 0 <= min_depth) {
            p = {b, k, lo, hi, min_depth, true};
            std::cerr << name << " = " << env << std::endl;
        } else {
            std::cerr << "[WARNING] ignored " << name << " = " << env << " (expected b,k,lo,hi,min_depth)" << std::endl;
        }
    }
#else
    (void)name;
#endif
    p.on = p.on && !(p.b == 0.0 && p.k == 1.0);
    return p;
}
inline const Nnue_mpc_u_params nnue_mpc_u_mid = nnue_mpc_u_params_from_env("EGAROUCID_MPC_U_MID",
    {EGAROUCID_NNUE_MPC_UNCERTAINTY_B, 1.0, 0.6, 1.8, EGAROUCID_NNUE_MPC_UNCERTAINTY_MIN_DEPTH, true});
inline const Nnue_mpc_u_params nnue_mpc_u_end = nnue_mpc_u_params_from_env("EGAROUCID_MPC_U_END",
    {EGAROUCID_NNUE_MPC_UNCERTAINTY_END_B, EGAROUCID_NNUE_MPC_UNCERTAINTY_END_K, EGAROUCID_NNUE_MPC_UNCERTAINTY_END_LO,
     EGAROUCID_NNUE_MPC_UNCERTAINTY_END_HI, EGAROUCID_NNUE_MPC_UNCERTAINTY_END_MIN_DEPTH, EGAROUCID_NNUE_MPC_UNCERTAINTY_END != 0});

inline double nnue_mpc_u_multiplier(Search *search, int depth, bool is_end_search) {
    const Nnue_mpc_u_params &p = is_end_search ? nnue_mpc_u_end : nnue_mpc_u_mid;
    if (!p.on || depth < p.min_depth) {
        return 1.0;
    }
    if (p.b == 0.0) {
        return std::clamp(p.k, p.lo, p.hi);
    }
    return std::clamp(p.k * std::exp(p.b * nnue_uncertainty_dev(search)), p.lo, p.hi);
}

#endif

#ifdef EGAROUCID_NNUE
inline int nnue_mpc_scale_error(int error, double mult) {
    return mult == 1.0 ? error : std::max(SEARCH_SCORE_SCALE, (int)std::ceil(error * mult));
}
#endif

#ifdef EGAROUCID_NNUE_MPC_NET
#ifdef EGAROUCID_NNUE_MPC_DUAL
#ifdef EGAROUCID_NNUE_MPC_DUAL_HEADER
#include EGAROUCID_NNUE_MPC_DUAL_HEADER
#else
#include "nnue/nnue_mpc_dual_head.hpp"  // coefficients fitted with u from the uncertainty head (dual network)
#endif
#else
#include "nnue/nnue_mpc_net_head.hpp"
#endif
#ifndef EGAROUCID_NNUE_MPC_NET_MIN_DEPTH
    #define EGAROUCID_NNUE_MPC_NET_MIN_DEPTH 5  // shallower MPC nodes use the disc-count mean of u (no network call)
#endif
// The network's endgame data has 10-22 empties. Endgame shallow-search margins at deeper nodes
// (depth > EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH) are those of the pattern build (sigma formula); there the
// network, extrapolated, gave about twice the pattern margins at 40-44 empties. 30 since 2026-10-23: 40-42 empties
// at 74% took 0.53 times the time (20 threads), 36-39 empties at 88% / 93% kept the accuracy against 99% results,
// the 28-31 empty 読み切り benchmark was unchanged; 24 cost accuracy at 28-31 empties. 64 keeps the network everywhere.
// Since 2026-11-09 depths 31-40 use their own group of the error model (EGAROUCID_NNUE_MPC_DEEP_HEADER, setting.hpp);
// the pattern margins remain at depths above EGAROUCID_NNUE_END_MPC_DEEP_MAX_DEPTH.
#ifndef EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH
    #define EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH 30
#endif
#ifndef EGAROUCID_NNUE_END_MPC_DEEP_MAX_DEPTH
    #define EGAROUCID_NNUE_END_MPC_DEEP_MAX_DEPTH 40
#endif
#ifdef EGAROUCID_NNUE_MPC_DEEP_HEADER
#include EGAROUCID_NNUE_MPC_DEEP_HEADER
static_assert(std::size(nnue_mpc_deep::Z) == N_SELECTIVITY_LEVEL);
static_assert(0 <= EGAROUCID_NNUE_END_MPC_DEEP_MAX_DEPTH && EGAROUCID_NNUE_END_MPC_DEEP_MAX_DEPTH <= 64);
#endif
// Experiments for the midgame shallow-search group at remaining depth > 18:
// 0 = unchanged network, 1 = pattern margins, 2 = rescale network sigma only.
#ifndef EGAROUCID_NNUE_MID_MPC_DEEP_MODE
    #define EGAROUCID_NNUE_MID_MPC_DEEP_MODE 0
#endif
static_assert(0 <= EGAROUCID_NNUE_MID_MPC_DEEP_MODE && EGAROUCID_NNUE_MID_MPC_DEEP_MODE <= 2);
// the recalibrated endgame path (depths 10-18) always takes the network's margins
static_assert(EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH >= 18, "EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH below 18 is not supported");
/*
    MPC margins from the MPC error network alone: for the test (deep depth D, shallow depth s; s = 0: the
    static evaluation) e = deep - shallow has mean mu and scale sigma from the head of the network output u
    (src/tools/nnue/train_mpc_error.py); high margin ceil((z sigma - mu) * SEARCH_SCORE_SCALE), low margin ceil((z sigma + mu) * SEARCH_SCORE_SCALE), with z
    per group and MPC level (nnue_mpc_net_head.hpp). No depth / disc-count sigma formula, no u03.
*/
enum Mpc_net_group { MPC_NET_MID_STATIC = 0, MPC_NET_MID_SHALLOW = 1, MPC_NET_END_STATIC = 2, MPC_NET_END_SHALLOW = 3 };

static_assert(std::size(nnue_mpc_net::Z[MPC_NET_END_SHALLOW]) == N_SELECTIVITY_LEVEL);
static_assert(std::size(nnue_mpc_net::Z_END_STATIC_CUT) == N_SELECTIVITY_LEVEL);
static_assert(nnue_mpc_net::Z[MPC_NET_END_SHALLOW][MPC_9999_LEVEL] >
              nnue_mpc_net::Z[MPC_NET_END_SHALLOW][MPC_999_LEVEL]);
inline double mpc_net_zscale_from_env(int group) {
#ifdef EGAROUCID_MPC_U_ENV
    if (const char *env = std::getenv("EGAROUCID_MPC_NET_ZSCALE")) {  // "mid_static,mid_shallow,end_static,end_shallow"
        double z[4];
        if (std::sscanf(env, "%lf,%lf,%lf,%lf", &z[0], &z[1], &z[2], &z[3]) == 4 && std::isfinite(z[group]) && 0.2 <= z[group] && z[group] <= 5.0) {
            return z[group];
        }
    }
#else
    (void)group;
#endif
    return 1.0;
}
inline const double mpc_net_zscale[4] = {mpc_net_zscale_from_env(0), mpc_net_zscale_from_env(1), mpc_net_zscale_from_env(2), mpc_net_zscale_from_env(3)};

struct Mpc_net_margins {
    int high = -1, low = -1;
};

inline Mpc_net_margins mpc_net_margins_coefficients(const double (&mu_coeff)[5], const double (&ls_coeff)[7],
        double s_max, double gap_max, double zscale, double z, double u, int n_discs,
        int deep_depth, int shallow_depth, int static_value, bool rescale_mid = false) {
    const double n = (n_discs - 28.0) / 14.0;
    const double fm[5] = {1.0, (double)(deep_depth & 1), n, u, static_value / (32.0 * SEARCH_SCORE_SCALE)};
    // depths beyond the training data keep the edge value
    const double fs[7] = {
        1.0, n, std::min<double>(shallow_depth, s_max) / 13.0,
        std::min<double>(deep_depth - shallow_depth, gap_max) / 13.0, u, u * u, std::abs(static_value) / (32.0 * SEARCH_SCORE_SCALE)
    };
    double mu = 0.0, ls = 0.0;
    for (int i = 0; i < 5; ++i) {
        mu += mu_coeff[i] * fm[i];
    }
    for (int i = 0; i < 7; ++i) {
        ls += ls_coeff[i] * fs[i];
    }
    const double zs = z * zscale * std::exp(std::clamp(ls, -1.0, 4.2));  // sigma within 0.37-67 discs
    Mpc_net_margins m;
#if EGAROUCID_NNUE_MID_MPC_DEEP_MODE == 2
    if (rescale_mid && deep_depth > 18) {
        const int sc = std::min<double>(shallow_depth, s_max);
        const int dc = sc + std::min<double>(deep_depth - shallow_depth, gap_max);
        const double denominator_high = probcut_sigma_mid_direction(n_discs, sc, dc, true);
        const double denominator_low = probcut_sigma_mid_direction(n_discs, sc, dc, false);
        assert(std::isfinite(denominator_high) && denominator_high > 0.0);
        assert(std::isfinite(denominator_low) && denominator_low > 0.0);
        // The common pattern sigma scales cancel. Apply the ratio after the
        // network sigma clamp, leaving mu and all per-position features intact.
        const double ratio_high = probcut_sigma_mid_direction(n_discs, shallow_depth, deep_depth, true) / denominator_high;
        const double ratio_low = probcut_sigma_mid_direction(n_discs, shallow_depth, deep_depth, false) / denominator_low;
        assert(std::isfinite(ratio_high) && ratio_high > 0.0);
        assert(std::isfinite(ratio_low) && ratio_low > 0.0);
        m.high = std::max(SEARCH_SCORE_SCALE, (int)std::ceil((zs * ratio_high - mu) * SEARCH_SCORE_SCALE));
        m.low = std::max(SEARCH_SCORE_SCALE, (int)std::ceil((zs * ratio_low + mu) * SEARCH_SCORE_SCALE));
        return m;
    }
#endif
    m.high = std::max(SEARCH_SCORE_SCALE, (int)std::ceil((zs - mu) * SEARCH_SCORE_SCALE));
    m.low = std::max(SEARCH_SCORE_SCALE, (int)std::ceil((zs + mu) * SEARCH_SCORE_SCALE));
    return m;
}

inline Mpc_net_margins mpc_net_margins(int group, double z, double u, int n_discs, int deep_depth, int shallow_depth, int static_value) {
    return mpc_net_margins_coefficients(nnue_mpc_net::MU[group], nnue_mpc_net::LOG_SIGMA[group],
        nnue_mpc_net::S_MAX[group], nnue_mpc_net::GAP_MAX[group], mpc_net_zscale[group],
        z, u, n_discs, deep_depth, shallow_depth, static_value, group == MPC_NET_MID_SHALLOW);
}

#if EGAROUCID_MPC_ERR_LUT && defined(EGAROUCID_NNUE_MPC_DUAL) && EGAROUCID_NNUE_MPC_NET_MIN_DEPTH > 4
// Only the two midgame probes with a fixed disc-count mean are tabulated.
// Keep the original double arithmetic and round both margins before packing.
struct Mpc_error_table {
    struct Entry { uint8_t high, low; };
    Entry entries[2][MPC_100_LEVEL][HW2 + 1][2 * HW2 + 1]{};

    Mpc_error_table() {
        for (int depth = 3; depth <= 4; ++depth) {
            const int shallow = depth == 3 ? 1 : 0;
            const int group = shallow ? MPC_NET_MID_SHALLOW : MPC_NET_MID_STATIC;
            for (int level = 0; level < MPC_100_LEVEL; ++level) {
                for (int n = 0; n <= HW2; ++n) {
                    for (int v = -HW2; v <= HW2; ++v) {
                        const auto m = mpc_net_margins(group, nnue_mpc_net::Z[group][level],
                            nnue_mpc_net::MEAN_U[n], n, depth, shallow, v);
                        // Zero is reserved for margins outside the byte range.
                        if (m.high <= UINT8_MAX && m.low <= UINT8_MAX) {
                            entries[depth - 3][level][n][v + HW2] = {uint8_t(m.high), uint8_t(m.low)};
                        }
                    }
                }
            }
        }
    }
};
inline const Mpc_error_table mpc_error_table;
#endif

template<int Group>
inline Mpc_net_margins mpc_probe_margins(int level, double u, int n, int depth, int shallow, int v) {
#if EGAROUCID_MPC_ERR_LUT && defined(EGAROUCID_NNUE_MPC_DUAL) && EGAROUCID_NNUE_MPC_NET_MIN_DEPTH > 4
    if constexpr (Group == MPC_NET_MID_SHALLOW || Group == MPC_NET_MID_STATIC) {
        constexpr int d = Group == MPC_NET_MID_SHALLOW ? 3 : 4;
        if (depth == d && shallow == (d & 1) && level < MPC_100_LEVEL && unsigned(v) + HW2 <= 2 * HW2) {
            const auto m = mpc_error_table.entries[d - 3][level][n][v + HW2];
            if (m.high) {
                return {m.high, m.low};
            }
        }
    }
#endif
    return mpc_net_margins(Group, nnue_mpc_net::Z[Group][level], u, n, depth, shallow, v);
}

#ifdef EGAROUCID_NNUE_MPC_DUAL
/*
    u from the uncertainty head on the main network's first layer. The same pass gives the exact NNUE value,
    which replaces a lazy depth-0 value (the MPC error data used the exact value).
*/
inline double mpc_net_u(Search *search, int depth, Mpc_d0 &d0) {
    if (depth >= EGAROUCID_NNUE_MPC_NET_MIN_DEPTH) {
        double u;
#if defined(EGAROUCID_NNUE_LAZY_MPC) || defined(EGAROUCID_NNUE_LAZY_MPC_ALWAYS)
        const int value = mid_evaluate_nnue_and_u<SEARCH_SCORE_SCALE>(search, d0.exact ? INT_MIN : d0.raw, &u);
        if (!d0.exact) {
            d0.value = value;
            d0.exact = true;
        }
#else
        (void)d0;
        mid_evaluate_nnue_and_u<SEARCH_SCORE_SCALE>(search, INT_MIN, &u);
#endif
        return u;
    }
    return nnue_mpc_net::MEAN_U[search->n_discs];
}
#else
// EGAROUCID_NNUE_MPC_EXACT_D0 (experiment): the exact NNUE depth-0 value wherever the network u is computed
inline double mpc_net_u(Search *search, int depth, Mpc_d0 &d0) {
    if (depth >= EGAROUCID_NNUE_MPC_NET_MIN_DEPTH) {
#ifdef EGAROUCID_NNUE_MPC_EXACT_D0
        d0.exact_value();
#else
        (void)d0;
#endif
        return nnue_uncertainty_raw(search);
    }
    return nnue_uncertainty::MEAN_U[search->n_discs];
}
#endif
#endif

inline Mpc_d0 mpc_d0_evaluate(Search *search) {
#if defined(EGAROUCID_NNUE) && (defined(EGAROUCID_NNUE_LAZY_MPC) || defined(EGAROUCID_NNUE_LAZY_MPC_ALWAYS))
    if (!search_uses_separate_shallow_evaluation(search)) {
        Mpc_d0 d0{search, 0};
        d0.raw = mid_evaluate_raw(search);
        d0.value = mid_evaluate_round<SEARCH_SCORE_SCALE>(d0.raw);
        d0.exact = false;
        return d0;
    }
#endif
    return Mpc_d0{search, mid_evaluate_for_search(search, Nnue_lazy_site::mpc_d0)};
}

inline bool mpc_end_static_eval_cut(
    Search *search,
    int alpha,
    int beta,
    int depth,
    Mpc_d0 &d0,
    uint64_t legal,
    int *v,
    double u_mult = 1.0,
    int net_high = -1,
    int net_low = -1
) {
#if END_MPC_USE_STATIC_EVAL_CUT
    const int legal_count = pop_count_ull(legal);
    int static_high_threshold = end_mpc_static_threshold(depth, beta, true);
    int static_low_threshold = end_mpc_static_threshold(depth, alpha, false);
    if (net_high >= 0) {  // margins from the MPC error network
        static_high_threshold = beta + net_high;
        static_low_threshold = alpha - net_low;
        u_mult = 1.0;
    }
#ifdef EGAROUCID_NNUE
    if (u_mult != 1.0) {
        static_high_threshold = beta + (int)std::ceil(-END_MPC_STATIC_BIAS * SEARCH_SCORE_SCALE + (end_mpc_static_threshold(depth, 0, true) + END_MPC_STATIC_BIAS * SEARCH_SCORE_SCALE) * u_mult);
        static_low_threshold = alpha + (int)std::floor(-END_MPC_STATIC_BIAS * SEARCH_SCORE_SCALE + (end_mpc_static_threshold(depth, 0, false) + END_MPC_STATIC_BIAS * SEARCH_SCORE_SCALE) * u_mult);
    }
#else
    (void)u_mult;
#endif
#if defined(END_PROBCUT_CONTEXT_TRACE)
    d0.exact_value();
    end_probcut_trace_context(
        search, depth, 0, alpha, beta, "high", d0.value, legal_count,
        static_high_threshold, d0.value >= static_high_threshold, true,
        search->mpc_level
    );
    end_probcut_trace_context(
        search, depth, 0, alpha, beta, "low", d0.value, legal_count,
        static_low_threshold, d0.value <= static_low_threshold, true,
        search->mpc_level
    );
#endif
    EGAROUCID_LAZY_GATES(d0, static_high_threshold, static_low_threshold);
    if (d0.ge(static_high_threshold)) {
        *v = search_score_even_ceil(beta);
        return true;
    }
    if (d0.le(static_low_threshold)) {
        *v = search_score_even_floor(alpha);
        return true;
    }
#else
    (void)search;
    (void)alpha;
    (void)beta;
    (void)depth;
    (void)d0;
    (void)legal;
    (void)v;
    (void)u_mult;
    (void)net_high;
    (void)net_low;
#endif
    return false;
}

template<typename Searchings>
inline bool mpc_end_recalibrated_shallow(
    Search *search,
    int alpha,
    int beta,
    int depth,
    Mpc_d0 &d0,
    uint64_t legal,
    int *v,
    Searchings &searchings,
    double u_mult = 1.0,
    int net_high = -1,
    int net_low = -1
) {
    const uint_fast8_t mpc_level = search->mpc_level;
    const int legal_count = pop_count_ull(legal);
    const int shallow_depth = end_mpc_shallow_depth(depth);
#ifdef EGAROUCID_NNUE
    const int high_threshold = beta + (net_high >= 0 ? net_high : nnue_mpc_scale_error(end_mpc_shallow_error(mpc_level, depth, true), u_mult));
    const int low_threshold = alpha - (net_low >= 0 ? net_low : nnue_mpc_scale_error(end_mpc_shallow_error(mpc_level, depth, false), u_mult));
#else
    (void)net_high;
    (void)net_low;
    (void)u_mult;
    const int high_threshold = beta + end_mpc_shallow_error(mpc_level, depth, true);
    const int low_threshold = alpha - end_mpc_shallow_error(mpc_level, depth, false);
#endif
#if defined(END_PROBCUT_CONTEXT_TRACE)
    d0.exact_value();
#endif
    EGAROUCID_LAZY_GATES(d0, high_threshold - end_mpc_shallow_gate_slack(mpc_level, depth, true),
        low_threshold + end_mpc_shallow_gate_slack(mpc_level, depth, false));
    const bool high_gate = d0.ge(high_threshold -
        end_mpc_shallow_gate_slack(mpc_level, depth, true));
    const bool low_gate = d0.le(low_threshold +
        end_mpc_shallow_gate_slack(mpc_level, depth, false));
#if defined(END_PROBCUT_CONTEXT_TRACE)
    end_probcut_trace_context(
        search, depth, shallow_depth, alpha, beta, "high", d0.value,
        legal_count, high_threshold, high_gate, false, mpc_level
    );
    end_probcut_trace_context(
        search, depth, shallow_depth, alpha, beta, "low", d0.value,
        legal_count, low_threshold, low_gate, false, mpc_level
    );
#endif
    if (!high_gate && !low_gate) {
        return false;
    }

    Mpc_probe_scope probe(*search, false, true);
    Move_ordering_eval_scope evaluation_scope(*search, shallow_depth, true);
    if (
        high_gate && high_threshold <= SEARCH_SCORE_MAX &&
        nega_alpha_ordering_nws(
            search, high_threshold - 1, shallow_depth,
            Nws_node_hint::no_static_eval(), legal, false,
            searchings
        ) >= high_threshold
    ) {
        *v = search_score_even_ceil(beta);
        return true;
    }
    if (
        low_gate && low_threshold >= -SEARCH_SCORE_MAX &&
        nega_alpha_ordering_nws(
            search, low_threshold, shallow_depth,
            Nws_node_hint::no_static_eval(), legal, false,
            searchings
        ) <= low_threshold
    ) {
        *v = search_score_even_floor(alpha);
        return true;
    }
    return false;
}

template<bool IsEndSearch>
inline int mpc_static_error(
    uint_fast8_t mpc_level,
    int n_discs,
    int depth,
    bool high = true
) {
#if USE_MPC_PRE_CALCULATION
    if constexpr (IsEndSearch) {
        return high
            ? mpc_error_end[mpc_level][n_discs][0]
            : mpc_error_end_low[mpc_level][n_discs][0];
    } else {
        return high
            ? mpc_error[mpc_level][n_discs][0][depth]
            : mpc_error_low[mpc_level][n_discs][0][depth];
    }
#else
    const double mpct = mpc_selectivity_z(mpc_level, IsEndSearch);
    if constexpr (IsEndSearch) {
        return ceil((
            MPC_ERROR_SCALE * mpct *
            probcut_sigma_end_direction(n_discs, 0, high)
        ) * SEARCH_SCORE_SCALE);
    } else {
        return ceil((
            MPC_ERROR_SCALE * mpct *
            probcut_sigma_mid_direction(n_discs, 0, depth, high)
        ) * SEARCH_SCORE_SCALE);
    }
#endif
}

template<bool IsEndSearch>
inline void mpc_search_errors(
    uint_fast8_t mpc_level,
    int n_discs,
    int search_depth,
    int depth,
    int *error_search,
    int *eval_error,
    bool high = true
) {
#if USE_MPC_PRE_CALCULATION
    if constexpr (IsEndSearch) {
        *error_search = high
            ? mpc_error_end[mpc_level][n_discs][search_depth]
            : mpc_error_end_low[mpc_level][n_discs][search_depth];
        if (eval_error) {
            int error_0 = high
                ? mpc_error_end[mpc_level][n_discs][0]
                : mpc_error_end_low[mpc_level][n_discs][0];
            *eval_error = (error_0 + *error_search + 1) / 2;
        }
    } else {
        *error_search = high
            ? mpc_error[mpc_level][n_discs][search_depth][depth]
            : mpc_error_low[mpc_level][n_discs][search_depth][depth];
        if (eval_error) {
            int error_0 = high
                ? mpc_error[mpc_level][n_discs][0][depth]
                : mpc_error_low[mpc_level][n_discs][0][depth];
            *eval_error = (error_0 + *error_search + 1) / 2;
        }
    }
#else
    const double mpct = mpc_selectivity_z(mpc_level, IsEndSearch);
    double sigma_search;
    if constexpr (IsEndSearch) {
        sigma_search = probcut_sigma_end_direction(
            n_discs, search_depth, high
        );
        if (eval_error) {
            double sigma_0 = probcut_sigma_end_direction(n_discs, 0, high);
            *eval_error = ceil((MPC_ERROR_SCALE * mpct * 0.5 * (sigma_0 + sigma_search)) * SEARCH_SCORE_SCALE);
        }
    } else {
        sigma_search = probcut_sigma_mid_direction(
            n_discs, search_depth, depth, high
        );
        if (eval_error) {
            double sigma_0 = probcut_sigma_mid_direction(
                n_discs, 0, depth, high
            );
            *eval_error = ceil((MPC_ERROR_SCALE * mpct * 0.5 * (sigma_0 + sigma_search)) * SEARCH_SCORE_SCALE);
        }
    }
    *error_search = ceil((MPC_ERROR_SCALE * mpct * sigma_search) * SEARCH_SCORE_SCALE);
#endif
}

/*
    @brief Multi-ProbCut for normal search

    @param search               search information
    @param alpha                alpha value
    @param beta                 beta value
    @param depth                depth of deep search
    @param legal                for use of previously calculated legal bitboard
    @param v                    an integer to store result
    @param searchings           flag or linked flags for terminating this search
    @return cutoff occurred?
*/
#if defined(EGAROUCID_MPC_COUNTERS)
#ifndef EGAROUCID_MPC_COUNTERS_END
#define EGAROUCID_MPC_COUNTERS_END 0  // 1: count the endgame MPC instead of the midgame MPC
#endif
// diagnostic (one search thread): midgame (or endgame) MPC calls, gates passed and cuts per deep depth, and the nodes of the
// shallow searches that cut or did not (per depth, and counted once at the outermost probe), printed at exit
struct Mpc_counters {
    uint64_t calls[HW2 + 1] = {}, gate_high[HW2 + 1] = {}, cut_high[HW2 + 1] = {}, gate_low[HW2 + 1] = {}, cut_low[HW2 + 1] = {};
    uint64_t nodes_cut_high[HW2 + 1] = {}, nodes_fail_high[HW2 + 1] = {}, nodes_cut_low[HW2 + 1] = {}, nodes_fail_low[HW2 + 1] = {};
    uint64_t outer_cut = 0, outer_fail = 0;
    int nest = 0;
    // shallow-search attempts by depth, side (0 high, 1 low), gap g = how far the depth-0 value passes the probe
    // threshold (beta + error_search, or alpha - error_search for low; -8..+23) and u - mean u (4 bins)
    uint64_t h_n[19][2][32][4] = {}, h_cut[19][2][32][4] = {}, h_nodes[19][2][32][4] = {};
    void hist(int depth, int side, int gap, double du, bool cut, uint64_t nodes) {
        if (depth > 18) return;
        const int g = std::clamp(score_floor_div(gap) + 8, 0, 31);
        const int ub = du < -0.4 ? 0 : (du < 0.0 ? 1 : (du < 0.4 ? 2 : 3));
        ++h_n[depth][side][g][ub];
        h_cut[depth][side][g][ub] += cut;
        h_nodes[depth][side][g][ub] += nodes;
    }
    ~Mpc_counters() {
        for (int d = 0; d <= 18; ++d) for (int sd = 0; sd < 2; ++sd) for (int g = 0; g < 32; ++g) for (int ub = 0; ub < 4; ++ub) {
            if (h_n[d][sd][g][ub]) {
                std::cerr << "mpc_hist " << d << ' ' << sd << ' ' << g - 8 << ' ' << ub << ' ' << h_n[d][sd][g][ub] << ' ' << h_cut[d][sd][g][ub] << ' ' << h_nodes[d][sd][g][ub] << std::endl;
            }
        }
        std::cerr << "mpc_counters depth calls gate_high cut_high gate_low cut_low nodes_cut_high nodes_fail_high nodes_cut_low nodes_fail_low" << std::endl;
        for (int d = 0; d <= HW2; ++d) {
            if (calls[d]) {
                std::cerr << "mpc_counters " << d << ' ' << calls[d] << ' ' << gate_high[d] << ' ' << cut_high[d] << ' ' << gate_low[d] << ' ' << cut_low[d]
                          << ' ' << nodes_cut_high[d] << ' ' << nodes_fail_high[d] << ' ' << nodes_cut_low[d] << ' ' << nodes_fail_low[d] << std::endl;
            }
        }
        std::cerr << "mpc_counters outermost probe nodes: cut " << outer_cut << " no cut " << outer_fail << std::endl;
    }
};
inline Mpc_counters mpc_counters;
#define EGAROUCID_MPC_COUNT(field, depth) do { if constexpr (IsEndSearch == (bool)EGAROUCID_MPC_COUNTERS_END) ++mpc_counters.field[depth]; } while (0)
#define EGAROUCID_MPC_PROBE_BEGIN() const uint64_t mpc_probe_n0 = search->n_nodes; if constexpr (IsEndSearch == (bool)EGAROUCID_MPC_COUNTERS_END) ++mpc_counters.nest
#define EGAROUCID_MPC_PROBE_END(side, depth, cut) do { if constexpr (IsEndSearch == (bool)EGAROUCID_MPC_COUNTERS_END) { --mpc_counters.nest; const uint64_t dn = search->n_nodes - mpc_probe_n0; \
    ((cut) ? mpc_counters.nodes_cut_##side : mpc_counters.nodes_fail_##side)[depth] += dn; \
    if (mpc_counters.nest == 0) ((cut) ? mpc_counters.outer_cut : mpc_counters.outer_fail) += dn; } } while (0)
#else
#define EGAROUCID_MPC_COUNT(field, depth) do {} while (0)
#define EGAROUCID_MPC_PROBE_BEGIN() do {} while (0)
#define EGAROUCID_MPC_PROBE_END(side, depth, cut) do {} while (0)
#endif

template<bool IsEndSearch, typename Searchings>
inline bool mpc_impl(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, const Nws_node_hint node_hint, Searchings &searchings) {
    EGAROUCID_MPC_COUNT(calls, depth);
    int search_depth = mpc_shallow_depth<IsEndSearch>(depth);
    const uint_fast8_t mpc_level = search->mpc_level;
    // int search_depth = ((depth / 2) & 0b11111110) + (depth & 1); // depth / 2 + parity
#if USE_DIM0_ONLY_EVALUATION
    Mpc_d0 d0{search, 0};
    if constexpr (!IsEndSearch) {
        if (node_hint.has_static_eval()) {
            d0.value = node_hint.get_static_eval();
#if defined(EGAROUCID_VALIDATE_NWS_STATIC_EVAL_REUSE)
            assert(d0.value == mid_evaluate_for_search(search));
#endif
        } else {
            d0 = mpc_d0_evaluate(search);
        }
    } else {
        d0 = mpc_d0_evaluate(search);
    }
#else
    const bool use_dim0_mpc_eval = eval_fm_enabled && eval_fm_use_dim0_mpc_search && !IsEndSearch;
    int d0value;
    if constexpr (!IsEndSearch) {
        if (!use_dim0_mpc_eval && node_hint.has_static_eval()) {
            d0value = node_hint.get_static_eval();
#if defined(EGAROUCID_VALIDATE_NWS_STATIC_EVAL_REUSE)
            assert(d0value == mid_evaluate_for_search(search));
#endif
        } else {
            d0value = search_uses_separate_shallow_evaluation(search) ? mid_evaluate_for_search(search)
                : (use_dim0_mpc_eval ? mid_evaluate_dim0<SEARCH_SCORE_SCALE>(search) : mid_evaluate_diff<SEARCH_SCORE_SCALE>(search));
        }
    } else {
        d0value = mid_evaluate_for_search(search);
    }
    Mpc_d0 d0{search, d0value};
#endif
#ifdef EGAROUCID_NNUE_LAZY_STATS
    Mpc_lazy_stats_scope lazy_stats_scope(d0, depth);
#endif
    /*
    if (alpha - MPC_ADD_DEPTH_VALUE_THRESHOLD < d0value && d0value < beta + MPC_ADD_DEPTH_VALUE_THRESHOLD && depth >= 20 && search_depth < depth - 2) {
        search_depth += 2; // if value is near [alpha, beta], increase search_depth
        //if (search_depth >= depth) {
        //    return false;
        //}
    }
    */
    /*
    if ((d0value < alpha - MPC_SUB_DEPTH_VALUE_THRESHOLD || beta + MPC_SUB_DEPTH_VALUE_THRESHOLD < d0value) && search_depth >= 2) {
        search_depth -= 2; // if value is far from [alpha, beta], decrease search_depth
    }
    */

#if defined(EGAROUCID_NNUE_MPC_NET)
    constexpr double u_mult = 1.0;
    const double net_u = mpc_net_u(search, depth, d0);
    const int net_static_v = d0.value;
#elif defined(EGAROUCID_NNUE_MPC_UNCERTAINTY)
    const double u_mult = nnue_mpc_u_multiplier(search, depth, IsEndSearch);
#elif defined(EGAROUCID_NNUE)
    const double u_mult = IsEndSearch && depth >= EGAROUCID_NNUE_END_MPC_SCALE_MIN_DEPTH ? EGAROUCID_NNUE_END_MPC_SCALE : 1.0;
#else
    constexpr double u_mult = 1.0;
#endif
    if constexpr (IsEndSearch) {
        // Use the odd-disc midpoint of each gap between exact scores.
        if constexpr (SEARCH_SCORE_SCALE == 1) {
            if ((alpha & 1) == 0) alpha += 1;
            if ((beta & 1) == 0) beta -= 1;
        } else {
            alpha = search_score_even_floor(alpha) + SEARCH_SCORE_SCALE;
            beta = search_score_even_ceil(beta) - SEARCH_SCORE_SCALE;
        }
        if (use_recalibrated_end_mpc(mpc_level, depth)) {
#if defined(EGAROUCID_NNUE_MPC_NET)
            const Mpc_net_margins net_static = mpc_net_margins(MPC_NET_END_STATIC, nnue_mpc_net::Z_END_STATIC_CUT[mpc_level], net_u, search->n_discs, depth, 0, net_static_v);
#if !EGAROUCID_MPC_DEFER_SHALLOW
            const Mpc_net_margins net_shallow = mpc_net_margins(MPC_NET_END_SHALLOW, nnue_mpc_net::Z[MPC_NET_END_SHALLOW][mpc_level], net_u, search->n_discs, depth, end_mpc_shallow_depth(depth), net_static_v);
#endif
            if (mpc_end_static_eval_cut(
                search, alpha, beta, depth, d0, legal, v, u_mult, net_static.high, net_static.low
            )) {
                return true;
            }
#if END_MPC_USE_RECALIBRATED_SHALLOW
#if EGAROUCID_MPC_DEFER_SHALLOW
            const Mpc_net_margins net_shallow = mpc_net_margins(MPC_NET_END_SHALLOW, nnue_mpc_net::Z[MPC_NET_END_SHALLOW][mpc_level], net_u, search->n_discs, depth, end_mpc_shallow_depth(depth), net_static_v);
#endif
            return mpc_end_recalibrated_shallow(
                search, alpha, beta, depth, d0, legal, v, searchings, u_mult, net_shallow.high, net_shallow.low
            );
#endif
#else
            if (mpc_end_static_eval_cut(
                search, alpha, beta, depth, d0, legal, v, u_mult
            )) {
                return true;
            }
#if END_MPC_USE_RECALIBRATED_SHALLOW
            return mpc_end_recalibrated_shallow(
                search, alpha, beta, depth, d0, legal, v, searchings, u_mult
            );
#endif
#endif
        }
    }

    if (search_depth == 0) {
#if defined(EGAROUCID_NNUE_MPC_NET)
        constexpr int net_group = IsEndSearch ? MPC_NET_END_STATIC : MPC_NET_MID_STATIC;
        const Mpc_net_margins net_m = mpc_probe_margins<net_group>(mpc_level, net_u, search->n_discs, depth, 0, net_static_v);
        const int static_error_high = net_m.high;
        const int static_error_low = net_m.low;
#elif defined(EGAROUCID_NNUE)
        const int static_error_high = nnue_mpc_scale_error(mpc_static_error<IsEndSearch>(
            mpc_level, search->n_discs, depth, true
        ), u_mult);
        const int static_error_low = nnue_mpc_scale_error(mpc_static_error<IsEndSearch>(
            mpc_level, search->n_discs, depth, false
        ), u_mult);
#else
        const int static_error_high = mpc_static_error<IsEndSearch>(
            mpc_level, search->n_discs, depth, true
        );
        const int static_error_low = mpc_static_error<IsEndSearch>(
            mpc_level, search->n_discs, depth, false
        );
#endif
#if defined(END_PROBCUT_CONTEXT_TRACE)
        if constexpr (IsEndSearch) {
            d0.exact_value();
            end_probcut_trace_context(
                search, depth, 0, alpha, beta, "high", d0.value,
                pop_count_ull(legal), beta + static_error_high,
                d0.value >= beta + static_error_high, true, mpc_level
            );
            end_probcut_trace_context(
                search, depth, 0, alpha, beta, "low", d0.value,
                pop_count_ull(legal), alpha - static_error_low,
                d0.value <= alpha - static_error_low, true, mpc_level
            );
        }
#endif
        EGAROUCID_LAZY_GATES(d0, beta + static_error_high, alpha - static_error_low);
        if (d0.ge(beta + static_error_high)) {
            *v = beta;
            if constexpr (IsEndSearch) {
                *v = search_score_even_ceil(beta);
            }
            return true;
        }
        if (d0.le(alpha - static_error_low)) {
            *v = alpha;
            if constexpr (IsEndSearch) {
                *v = search_score_even_floor(alpha);
            }
            return true;
        }
    } else {
        int error_search_high;
        int error_search_low;
        mpc_search_errors<IsEndSearch>(
            mpc_level, search->n_discs, search_depth, depth,
            &error_search_high, nullptr, true
        );
        mpc_search_errors<IsEndSearch>(
            mpc_level, search->n_discs, search_depth, depth,
            &error_search_low, nullptr, false
        );
#if defined(EGAROUCID_NNUE_MPC_NET)
        if (IsEndSearch ? depth <= EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH
                        : (EGAROUCID_NNUE_MID_MPC_DEEP_MODE != 1 || depth <= 18)) {
            constexpr int net_group = IsEndSearch ? MPC_NET_END_SHALLOW : MPC_NET_MID_SHALLOW;
            const Mpc_net_margins net_m = mpc_probe_margins<net_group>(mpc_level, net_u, search->n_discs, depth, search_depth, net_static_v);
            error_search_high = net_m.high;
            error_search_low = net_m.low;
        }
#ifdef EGAROUCID_NNUE_MPC_DEEP_HEADER
        if constexpr (IsEndSearch) {
            if (depth > EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH && depth <= EGAROUCID_NNUE_END_MPC_DEEP_MAX_DEPTH) {
                const Mpc_net_margins net_m = mpc_net_margins_coefficients(
                    nnue_mpc_deep::MU, nnue_mpc_deep::LOG_SIGMA, nnue_mpc_deep::S_MAX, nnue_mpc_deep::GAP_MAX,
                    mpc_net_zscale[MPC_NET_END_SHALLOW], nnue_mpc_deep::Z[mpc_level], net_u,
                    search->n_discs, depth, search_depth, net_static_v);
                error_search_high = net_m.high;
                error_search_low = net_m.low;
            }
        }
#endif
#elif defined(EGAROUCID_NNUE)
        // margin multiplier: the NNUE endgame scale, or the learned per-position uncertainty
        error_search_high = nnue_mpc_scale_error(error_search_high, u_mult);
        error_search_low = nnue_mpc_scale_error(error_search_low, u_mult);
#endif
        // if (IsEndSearch) {
        //     error_search += 1.5;
        // }
        const int error_0_high = std::max(
            SEARCH_SCORE_SCALE,  // at least one disc
            error_search_high - mpc_shallow_gate_slack(
                depth, true, IsEndSearch
            )
        );
        const int error_0_low = std::max(
            SEARCH_SCORE_SCALE,  // at least one disc
            error_search_low - mpc_shallow_gate_slack(
                depth, false, IsEndSearch
            )
        );
#if defined(END_PROBCUT_CONTEXT_TRACE)
        if constexpr (IsEndSearch) {
            d0.exact_value();
            end_probcut_trace_context(
                search, depth, search_depth, alpha, beta, "high", d0.value,
                pop_count_ull(legal), beta + error_search_high,
                d0.value >= beta + error_0_high, false, mpc_level
            );
            end_probcut_trace_context(
                search, depth, search_depth, alpha, beta, "low", d0.value,
                pop_count_ull(legal), alpha - error_search_low,
                d0.value <= alpha - error_0_low, false, mpc_level
            );
        }
#endif
        Mpc_probe_scope probe(*search, false
#if !USE_DIM0_ONLY_EVALUATION
            || use_dim0_mpc_eval
#endif
            , IsEndSearch
        );
        Move_ordering_eval_scope evaluation_scope(*search, search_depth, IsEndSearch);
#if USE_MPC_TT_PROBE_CUT
        // A stored result at least as deep and as selective as the probe
        // decides it, as the probe's own transposition cutoff would, even
        // when the static evaluation did not suggest running the probe.
        {
            int tt_lower = -SEARCH_SCORE_MAX, tt_upper = SEARCH_SCORE_MAX;
            if (transposition_table.get_bounds(search, search->board.hash(), search_depth, &tt_lower, &tt_upper)) {
                const int pc_beta = beta + error_search_high;
                if (pc_beta <= SEARCH_SCORE_MAX && pc_beta <= tt_lower) {
                    *v = beta;
                    if constexpr (IsEndSearch) {
                        *v = search_score_even_ceil(beta);
                    }
                    return true;
                }
                const int pc_alpha = alpha - error_search_low;
                if (pc_alpha >= -SEARCH_SCORE_MAX && tt_upper <= pc_alpha) {
                    *v = alpha;
                    if constexpr (IsEndSearch) {
                        *v = search_score_even_floor(alpha);
                    }
                    return true;
                }
            }
        }
#endif
        EGAROUCID_LAZY_GATES(d0, beta + error_0_high, alpha - error_0_low);
        if (d0.ge(beta + error_0_high)) {
            EGAROUCID_MPC_COUNT(gate_high, depth);
            int pc_beta = beta + error_search_high;
            if (pc_beta <= SEARCH_SCORE_MAX) {
                EGAROUCID_MPC_PROBE_BEGIN();
                const bool probe_cut = nega_alpha_ordering_nws(search, pc_beta - 1, search_depth, Nws_node_hint::no_static_eval(), legal, false, searchings) >= pc_beta;
                EGAROUCID_MPC_PROBE_END(high, depth, probe_cut);
#if defined(EGAROUCID_MPC_COUNTERS) && defined(EGAROUCID_NNUE_MPC_NET) && defined(EGAROUCID_NNUE_MPC_UNCERTAINTY)
                if constexpr (!IsEndSearch) mpc_counters.hist(depth, 0, d0.value - pc_beta, net_u - nnue_uncertainty::MEAN_U[search->n_discs], probe_cut, search->n_nodes - mpc_probe_n0);
#endif
                if (probe_cut) {
                    EGAROUCID_MPC_COUNT(cut_high, depth);
                    *v = beta;
                    if constexpr (IsEndSearch) {
                        *v = search_score_even_ceil(beta);
                    }
                    return true;
                }
            }
        }
        if (d0.le(alpha - error_0_low)) {
            EGAROUCID_MPC_COUNT(gate_low, depth);
            int pc_alpha = alpha - error_search_low;
            if (pc_alpha >= -SEARCH_SCORE_MAX) {
                EGAROUCID_MPC_PROBE_BEGIN();
                const bool probe_cut = nega_alpha_ordering_nws(search, pc_alpha, search_depth, Nws_node_hint::no_static_eval(), legal, false, searchings) <= pc_alpha;
                EGAROUCID_MPC_PROBE_END(low, depth, probe_cut);
#if defined(EGAROUCID_MPC_COUNTERS) && defined(EGAROUCID_NNUE_MPC_NET) && defined(EGAROUCID_NNUE_MPC_UNCERTAINTY)
                if constexpr (!IsEndSearch) mpc_counters.hist(depth, 1, pc_alpha - d0.value, net_u - nnue_uncertainty::MEAN_U[search->n_discs], probe_cut, search->n_nodes - mpc_probe_n0);
#endif
                if (probe_cut) {
                    EGAROUCID_MPC_COUNT(cut_low, depth);
                    *v = alpha;
                    if constexpr (IsEndSearch) {
                        *v = search_score_even_floor(alpha);
                    }
                    return true;
                }
            }
        }
    }
    return false;
}

inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, const Search_cancellation_context &cancellation) {
    return mpc_impl<false>(search, alpha, beta, depth, legal, v, Nws_node_hint::no_static_eval(), cancellation);
}

inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, const Nws_node_hint node_hint, const Search_cancellation_context &cancellation) {
    return mpc_impl<false>(search, alpha, beta, depth, legal, v, node_hint, cancellation);
}

inline bool mpc_end(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, const Search_cancellation_context &cancellation) {
    return mpc_impl<true>(search, alpha, beta, depth, legal, v, Nws_node_hint::no_static_eval(), cancellation);
}

inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, bool *searching) {
    return mpc_impl<false>(search, alpha, beta, depth, legal, v, Nws_node_hint::no_static_eval(), searching);
}

inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, const Nws_node_hint node_hint, bool *searching) {
    return mpc_impl<false>(search, alpha, beta, depth, legal, v, node_hint, searching);
}

inline bool mpc_end(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, bool *searching) {
    return mpc_impl<true>(search, alpha, beta, depth, legal, v, Nws_node_hint::no_static_eval(), searching);
}


#if USE_ALL_NODE_PREDICTION_NWS
inline bool predict_all_node(Search* search, int alpha, int depth, uint64_t legal, const bool is_end_search, bool *searching) {
    uint_fast8_t mpc_level = MPC_93_LEVEL;
    int search_depth = mpc_search_depth_arr[is_end_search][depth];
    int error_search, error_0;
#if USE_MPC_PRE_CALCULATION
    if (is_end_search) {
        error_search = mpc_error_end_low[mpc_level][search->n_discs][search_depth];
        error_0 = mpc_error_end_low[mpc_level][search->n_discs][0];
    } else{
        error_search = mpc_error[mpc_level][search->n_discs][search_depth][depth];
        error_0 = mpc_error[mpc_level][search->n_discs][0][depth];
    }
#else
    const double mpct = mpc_selectivity_z(mpc_level, is_end_search);
    if (is_end_search) {
        error_search = ceil((
            mpct * probcut_sigma_end_direction(
                search->n_discs, search_depth, false
            )
        ) * SEARCH_SCORE_SCALE);
        error_0 = ceil((
            mpct * probcut_sigma_end_direction(search->n_discs, 0, false)
        ) * SEARCH_SCORE_SCALE);
    }else{
        error_search = ceil((mpct * probcut_sigma(search->n_discs, search_depth, depth)) * SEARCH_SCORE_SCALE);
        error_0 = ceil((mpct * probcut_sigma(search->n_discs, 0, depth)) * SEARCH_SCORE_SCALE);
    }
#endif
#if USE_DIM0_ONLY_EVALUATION
    int d0value = mid_evaluate_for_search(search);
#else
    const bool use_dim0_mpc_eval = eval_fm_enabled && eval_fm_use_dim0_mpc_search && !is_end_search;
    int d0value = search_uses_separate_shallow_evaluation(search) ? mid_evaluate_for_search(search)
        : (use_dim0_mpc_eval ? mid_evaluate_dim0<SEARCH_SCORE_SCALE>(search) : mid_evaluate_diff<SEARCH_SCORE_SCALE>(search));
#endif
    if (d0value <= alpha - (error_search + error_0) / 2) {
        int pc_alpha = alpha - error_search;
        if (pc_alpha > -SEARCH_SCORE_MAX) {
            Move_ordering_eval_scope evaluation_scope(*search, search_depth, is_end_search);
#if !USE_DIM0_ONLY_EVALUATION
            const bool saved_use_dim0_mpc_eval = search->use_dim0_mpc_eval;
            search->use_dim0_mpc_eval = use_dim0_mpc_eval;
#endif
            if (nega_alpha_ordering_nws(search, pc_alpha, search_depth, Nws_node_hint::no_static_eval(), legal, false, searching) <= pc_alpha) {
#if !USE_DIM0_ONLY_EVALUATION
                search->use_dim0_mpc_eval = saved_use_dim0_mpc_eval;
#endif
                return true;
            }
#if !USE_DIM0_ONLY_EVALUATION
            search->use_dim0_mpc_eval = saved_use_dim0_mpc_eval;
#endif
        }
    }
    return false;
}
#endif



#if USE_MPC_PRE_CALCULATION
void mpc_init() {
    int mpc_level, n_discs, depth1, depth2;
    for (mpc_level = 0; mpc_level < N_SELECTIVITY_LEVEL; ++mpc_level) {
        for (n_discs = 0; n_discs < HW2 + 1; ++n_discs) {
            for (depth1 = 0; depth1 < HW2 - 3; ++depth1) {
                mpc_error_end[mpc_level][n_discs][depth1] = probcut_error_end(
                    mpc_level,
                    probcut_sigma_end_direction(n_discs, depth1, true)
                );
                mpc_error_end_low[mpc_level][n_discs][depth1] =
                    probcut_error_end(
                        mpc_level,
                        probcut_sigma_end_direction(n_discs, depth1, false)
                    );
                for (depth2 = 0; depth2 < HW2 - 3; ++depth2) {
                    mpc_error[mpc_level][n_discs][depth1][depth2] =
                        probcut_error_mid(
                            mpc_level,
                            probcut_sigma_mid_direction(
                                n_discs, depth1, depth2, true
                            )
                        );
                    mpc_error_low[mpc_level][n_discs][depth1][depth2] =
                        probcut_error_mid(
                            mpc_level,
                            probcut_sigma_mid_direction(
                                n_discs, depth1, depth2, false
                            )
                        );
                }
            }
        }
    }
}
#endif

#if TUNE_PROBCUT_MID
inline Search_result tree_search_legal(Board board, int alpha, int beta, int depth, uint_fast8_t mpc_level, bool show_log, uint64_t use_legal, bool use_multi_thread, uint64_t time_limit, thread_id_t thread_id, bool *searching);
void get_data_probcut_mid() {
    std::ofstream ofs("probcut_mid.txt");
    Board board;
    Flip flip;
    Search_result short_ans, long_ans;
    bool searching = true;
    for (int i = 0; i < 10000; ++i) {
        // for (int depth = 18; depth <= 18; ++depth) {
        for (int depth = 4; depth <= 14; ++depth) {
            for (int n_discs = 4; n_discs < HW2 - depth - 2; ++n_discs) {
                board.reset();
                for (int j = 4; j < n_discs && board.check_pass(); ++j) { // random move
                    uint64_t legal = board.get_legal();
                    int random_idx = myrandrange(0, pop_count_ull(legal));
                    int t = 0;
                    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
                        if (t == random_idx) {
                            calc_flip(&flip, &board, cell);
                            break;
                        }
                        ++t;
                    }
                    board.move_board(&flip);
                }
                if (board.check_pass()) {
                    int short_depth = myrandrange(1, depth - 1);
                    short_depth &= 0xfffffffe;
                    short_depth |= depth & 1;
                    //int short_depth = mpc_search_depth_arr[0][depth];
                    if (short_depth == 0) {
                        short_ans.value = mid_evaluate(&board);
                    } else {
                        short_ans = tree_search_legal(board, -SCORE_MAX, SCORE_MAX, short_depth, MPC_100_LEVEL, false, board.get_legal(), true, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
                    }
                    long_ans = tree_search_legal(board, -SCORE_MAX, SCORE_MAX, depth, MPC_100_LEVEL, false, board.get_legal(), true, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
                    // n_discs short_depth long_depth error
                    std::cerr << i << " " << n_discs << " " << short_depth << " " << depth << " " << long_ans.value - short_ans.value << std::endl;
                    ofs << n_discs << " " << short_depth << " " << depth << " " << long_ans.value - short_ans.value << std::endl;
                }
            }
        }
    }
}
#endif

#if TUNE_PROBCUT_END
inline Search_result tree_search_legal(Board board, int alpha, int beta, int depth, uint_fast8_t mpc_level, bool show_log, uint64_t use_legal, bool use_multi_thread, uint64_t time_limit, thread_id_t thread_id, bool *searching);
void get_data_probcut_end() {
    std::ofstream ofs("probcut_end.txt");
    Board board;
    Flip flip;
    Search_result short_ans, long_ans;
    bool searching = true;
    for (int i = 0; i < 10000; ++i) {
        for (int depth = 2; depth <= 24; ++depth) {
            board.reset();
            for (int j = 0; j < HW2 - 4 - depth && board.check_pass(); ++j) { // random move
                uint64_t legal = board.get_legal();
                int random_idx = myrandrange(0, pop_count_ull(legal));
                int t = 0;
                for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
                    if (t == random_idx) {
                        calc_flip(&flip, &board, cell);
                        break;
                    }
                    ++t;
                }
                board.move_board(&flip);
            }
            if (board.check_pass()) {
                int short_depth = myrandrange(2, std::min(18, depth - 1));
                short_depth &= 0xfffffffe;
                short_depth |= depth & 1;
                //int short_depth = mpc_search_depth_arr[1][depth];
                if (short_depth == 0) {
                    short_ans.value = mid_evaluate(&board);
                } else {
                    short_ans = tree_search_legal(board, -SCORE_MAX, SCORE_MAX, short_depth, MPC_100_LEVEL, false, board.get_legal(), true, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
                }
                long_ans = tree_search_legal(board, -SCORE_MAX, SCORE_MAX, depth, MPC_100_LEVEL, false, board.get_legal(), true, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
                // n_discs short_depth error
                std::cerr << i << " " << HW2 - depth << " " << short_depth << " " << long_ans.value - short_ans.value << std::endl;
                ofs << HW2 - depth << " " << short_depth << " " << long_ans.value - short_ans.value << std::endl;
            }
        }
    }
}
#endif
