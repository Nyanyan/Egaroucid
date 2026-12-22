/*
    Egaroucid Project

    @file setting.hpp
        Main settings of Egaroucid
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

/* Compile Options
    -DNO_BOOK           : Exclude opening book support
    -DHAS_AVX512        : Use AVX-512
    -DHAS_NO_AVX2       : no AVX2
    -DHAS_ARM_PROCESSOR : ARM Processor
    -DHAS_AMD_PROCESSOR : Optimization for AMD CPU, including packed64 pattern evaluation
                         Add -mno-gather with Clang when supported to disable compiler-generated gathers.
    -DEGAROUCID_PATTERN_EVAL_GATHER   : Use the original gather kernel in non-AMD x86 SIMD builds
    -DEGAROUCID_PATTERN_EVAL_PACKED64 : Use packed64 scalar pattern evaluation in x86 SIMD builds
    By default, x86-64 SIMD selects packed64 on verified Intel efficiency cores
    and gather on other cores. Auto falls back to gather if probing is unavailable.
    -DHAS_32_BIT_OS     : 32bit environment
    -DEGAROUCID_SCORE_SCALE=1|2|4 : search units per disc (default 1)
    -DIS_GGS_TOURNAMENT -DIS_GGS_3MIN : 3-minute tournament defaults, including INCLUDE_GGS.
                         Each -D switch accepts 1 (on) or 0 (off).
    -DEGAROUCID_NNUE=0 : pattern-only comparison build
    -DEGAROUCID_LARGE_PAGES=0 : disable the Windows GGS large pages requirement (see large_pages.hpp)
*/

#pragma once

// The 2026-12-19 GGS profile needs both switches. A lone 3MIN must
// also leave the existing 3-minute ponder and endgame paths disabled.
#ifndef IS_GGS_3MIN
    #define IS_GGS_3MIN 0
#endif
#if defined(IS_GGS_TOURNAMENT) && IS_GGS_TOURNAMENT && IS_GGS_3MIN
    #define EGAROUCID_GGS3_PROFILE 1
#else
    #define EGAROUCID_GGS3_PROFILE 0
    #if IS_GGS_3MIN
        #undef IS_GGS_3MIN
        #define IS_GGS_3MIN 0
    #endif
#endif

// Native builds use the shipped residual network and its MPC head. Web has
// its own engine. Keep the pattern-only and custom evaluation experiments.
#if !defined(HAS_NO_AVX2) && (defined(HAS_ARM_PROCESSOR) || defined(HAS_32_BIT_OS) || defined(__aarch64__) || \
    defined(_M_ARM64) || defined(__arm__) || defined(_M_ARM) || defined(__i386__) || defined(_M_IX86))
    #define HAS_NO_AVX2 1
#endif
#ifdef HAS_NO_AVX2
    #define EGAROUCID_SIMD_BUILD 0
#else
    #define EGAROUCID_SIMD_BUILD 1
#endif
#if defined(__EMSCRIPTEN__)
    #undef EGAROUCID_NNUE
#elif defined(EGAROUCID_NNUE)
    #if !EGAROUCID_NNUE
        #undef EGAROUCID_NNUE
    #endif
#elif !defined(USE_NNUE_EVALUATION) && !defined(EGAROUCID_EVAL_NNUE_PATTERNS)
    #define EGAROUCID_NNUE 1
    // The optional W512 network is distributed separately.
    #if !defined(EGAROUCID_NNUE_MAX_WIDTH) && !defined(EGAROUCID_NNUE_LEAF_LARGE) && !defined(EGAROUCID_NNUE_LARGE_PV) && \
        !defined(EGAROUCID_NNUE_LARGE_PV_NEAR) && !defined(EGAROUCID_NNUE_LARGE_NWS)
        #define EGAROUCID_NNUE_MAX_WIDTH 256
    #endif
#endif

#if EGAROUCID_GGS3_PROFILE
    // These switches are tested with #ifdef downstream. Translate explicit
    // -D...=0 overrides to absence before any dependent defaults are set.
    #ifndef INCLUDE_GGS
        #define INCLUDE_GGS 1
    #elif !INCLUDE_GGS
        #undef INCLUDE_GGS
    #endif
    #ifndef EGAROUCID_GGS3_MID_EXTRA_MSEC
        #define EGAROUCID_GGS3_MID_EXTRA_MSEC 5000
    #endif
    #ifndef EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP
        #define EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP 1
    #endif
    #ifndef EGAROUCID_GGS3_MID_88_FIRST
        #define EGAROUCID_GGS3_MID_88_FIRST 1
    #endif
#endif

#ifdef _MSC_VER
    #define EGAROUCID_NOINLINE __declspec(noinline)
    #define EGAROUCID_FORCE_INLINE __forceinline
#else
    #define EGAROUCID_NOINLINE [[gnu::noinline]]
    #define EGAROUCID_FORCE_INLINE [[gnu::always_inline]]
#endif

// Search and evaluation optimizations are independent of the game clock.
#ifdef EGAROUCID_NNUE
    #ifndef EGAROUCID_NNUE_LAZY
        #define EGAROUCID_NNUE_LAZY 6
    #endif
    #ifndef HAS_NO_AVX2
        #ifndef EGAROUCID_NNUE_PACKED_W128_SUM
            #define EGAROUCID_NNUE_PACKED_W128_SUM 1
        #endif
        // The actual dot product is selected once at model load on portable AVX2 builds.
        #if !defined(EGAROUCID_NNUE_W128_VPDPBUSD) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || \
            (defined(_MSC_VER) && _MSC_VER >= 1930) || (defined(__clang__) && __clang_major__ >= 14) || (defined(__GNUC__) && __GNUC__ >= 12))
            #define EGAROUCID_NNUE_W128_VPDPBUSD 1
        #endif
    #endif
#endif
#ifndef EGAROUCID_LOOKAHEAD_PASS_FIX
#define EGAROUCID_LOOKAHEAD_PASS_FIX 1
#endif

#ifndef EGAROUCID_W7_END6_REUSE_NOINLINE
#define EGAROUCID_W7_END6_REUSE_NOINLINE 1
#endif
static_assert(EGAROUCID_W7_END6_REUSE_NOINLINE == 0 || EGAROUCID_W7_END6_REUSE_NOINLINE == 1);

#ifndef EGAROUCID_W7_TT_GET_COMPACT4
#define EGAROUCID_W7_TT_GET_COMPACT4 1
#endif
static_assert(EGAROUCID_W7_TT_GET_COMPACT4 == 0 || EGAROUCID_W7_TT_GET_COMPACT4 == 1);


#ifndef EGAROUCID_SKIP_SINGLE_AND_PASS
    #if defined(INCLUDE_GGS) || defined(INCLUDE_FLIPSIGHT)
        #define EGAROUCID_SKIP_SINGLE_AND_PASS 1
    #else
        #define EGAROUCID_SKIP_SINGLE_AND_PASS 0
    #endif
#endif
// Half width in discs. Zero preserves the ordinary root aspiration window.
#ifndef EGAROUCID_EXACT100_ASPIRATION
#define EGAROUCID_EXACT100_ASPIRATION 0
#endif
#ifndef EGAROUCID_EXACT100_STEP
#define EGAROUCID_EXACT100_STEP 0
#endif
static_assert(EGAROUCID_SKIP_SINGLE_AND_PASS == 0 || EGAROUCID_SKIP_SINGLE_AND_PASS == 1);
static_assert(0 <= EGAROUCID_EXACT100_ASPIRATION && EGAROUCID_EXACT100_ASPIRATION <= 64);
static_assert(EGAROUCID_EXACT100_STEP == 0 || EGAROUCID_EXACT100_STEP == 1);
#ifndef EGAROUCID_NNUE_W128_VPDPBUSD
#define EGAROUCID_NNUE_W128_VPDPBUSD 0
#endif
static_assert(EGAROUCID_NNUE_W128_VPDPBUSD == 0 || EGAROUCID_NNUE_W128_VPDPBUSD == 1);

#ifndef EGAROUCID_MPC_ERR_LUT
#define EGAROUCID_MPC_ERR_LUT 1
#endif
static_assert(EGAROUCID_MPC_ERR_LUT == 0 || EGAROUCID_MPC_ERR_LUT == 1);

#ifndef EGAROUCID_END_LAST4_ISOLATED_SKIP
#define EGAROUCID_END_LAST4_ISOLATED_SKIP EGAROUCID_SIMD_BUILD
#endif
static_assert(EGAROUCID_END_LAST4_ISOLATED_SKIP == 0 || EGAROUCID_END_LAST4_ISOLATED_SKIP == 1);

#ifndef EGAROUCID_NWS_CHILD_TT_PREFETCH
#define EGAROUCID_NWS_CHILD_TT_PREFETCH EGAROUCID_SIMD_BUILD
#endif
static_assert(EGAROUCID_NWS_CHILD_TT_PREFETCH == 0 || EGAROUCID_NWS_CHILD_TT_PREFETCH == 1);

#ifndef EGAROUCID_TT_SINGLE_SCAN
#define EGAROUCID_TT_SINGLE_SCAN 1
#endif
static_assert(EGAROUCID_TT_SINGLE_SCAN == 0 || EGAROUCID_TT_SINGLE_SCAN == 1);

#ifndef EGAROUCID_ETC_CHILD_PREFETCH
#define EGAROUCID_ETC_CHILD_PREFETCH EGAROUCID_SIMD_BUILD
#endif
static_assert(EGAROUCID_ETC_CHILD_PREFETCH == 0 || EGAROUCID_ETC_CHILD_PREFETCH == 1);

#ifndef EGAROUCID_END_ESC
#define EGAROUCID_END_ESC 1
#endif
#ifndef EGAROUCID_END_ESC_SKIP_CHILD_SC
#define EGAROUCID_END_ESC_SKIP_CHILD_SC 1
#endif
static_assert(EGAROUCID_END_ESC == 0 || EGAROUCID_END_ESC == 1);
static_assert(EGAROUCID_END_ESC_SKIP_CHILD_SC == 0 || EGAROUCID_END_ESC_SKIP_CHILD_SC == 1);
#define EGAROUCID_ESC_SKIP (EGAROUCID_END_ESC && EGAROUCID_END_ESC_SKIP_CHILD_SC)
#ifndef EGAROUCID_END_ESC_V2
#define EGAROUCID_END_ESC_V2 0
#endif
static_assert(EGAROUCID_END_ESC_V2 == 0 || EGAROUCID_END_ESC_V2 == 1);

#ifndef EGAROUCID_MPC_DEFER_SHALLOW
#define EGAROUCID_MPC_DEFER_SHALLOW 0
#endif
static_assert(EGAROUCID_MPC_DEFER_SHALLOW == 0 || EGAROUCID_MPC_DEFER_SHALLOW == 1);

#ifndef EGAROUCID_GGS3_CLOCK10S_V3
#define EGAROUCID_GGS3_CLOCK10S_V3 EGAROUCID_GGS3_PROFILE
#endif
static_assert(EGAROUCID_GGS3_CLOCK10S_V3 == 0 || EGAROUCID_GGS3_CLOCK10S_V3 == 1);
#define EGAROUCID_GGS3_CLOCK10S_V3_ENABLED (IS_GGS_TOURNAMENT && IS_GGS_3MIN && EGAROUCID_GGS3_CLOCK10S_V3)

#ifndef EGAROUCID_BOOK_EXIT_SURPLUS_CAP
#define EGAROUCID_BOOK_EXIT_SURPLUS_CAP EGAROUCID_GGS3_PROFILE
#endif
static_assert(EGAROUCID_BOOK_EXIT_SURPLUS_CAP == 0 || EGAROUCID_BOOK_EXIT_SURPLUS_CAP == 1);

#include <string>
#include "pv_ordering_config.hpp"

// Midgame move ordering. Pattern-only builds keep their original coefficients.
#ifndef EGAROUCID_MO_NNUE_MIN_DEPTH
#ifdef EGAROUCID_NNUE
#define EGAROUCID_MO_NNUE_MIN_DEPTH 9
#else
#define EGAROUCID_MO_NNUE_MIN_DEPTH 0
#endif
#endif
#ifndef EGAROUCID_MO_NNUE_W_MUL
#ifdef EGAROUCID_NNUE
#define EGAROUCID_MO_NNUE_W_MUL 800
#else
#define EGAROUCID_MO_NNUE_W_MUL 100
#endif
#endif
#ifndef EGAROUCID_MO_PATTERN_W_MUL
#ifdef EGAROUCID_NNUE
#define EGAROUCID_MO_PATTERN_W_MUL 800
#else
#define EGAROUCID_MO_PATTERN_W_MUL 100
#endif
#endif
// Pattern term at midgame NWS nodes with zero move-ordering search depth.
#ifndef EGAROUCID_MO_SHALLOW_NWS_PATTERN_W_MUL
#define EGAROUCID_MO_SHALLOW_NWS_PATTERN_W_MUL EGAROUCID_MO_PATTERN_W_MUL
#endif
#ifndef EGAROUCID_MO_END_PATTERN_W_MUL
#define EGAROUCID_MO_END_PATTERN_W_MUL EGAROUCID_MO_PATTERN_W_MUL
#endif
// Move ordering experiments, in percent of the existing coefficients.
#ifndef EGAROUCID_MO_PV_PATTERN_W_MUL
#define EGAROUCID_MO_PV_PATTERN_W_MUL EGAROUCID_MO_PATTERN_W_MUL
#endif
#ifndef EGAROUCID_MO_NWS_MOBILITY_MUL
#define EGAROUCID_MO_NWS_MOBILITY_MUL 100
#endif
#ifndef EGAROUCID_MO_NWS_TT_BONUS_MUL
#define EGAROUCID_MO_NWS_TT_BONUS_MUL 100
#endif
#ifndef EGAROUCID_MO_NWS_DEEP_VALUE_MUL
#define EGAROUCID_MO_NWS_DEEP_VALUE_MUL 100
#endif
#ifndef EGAROUCID_MO_TT_VALUE_W_MUL
#define EGAROUCID_MO_TT_VALUE_W_MUL 100
#endif
#ifndef EGAROUCID_MO_NNUE_CLOSE_M
#define EGAROUCID_MO_NNUE_CLOSE_M 0
#endif
#ifndef EGAROUCID_MO_NNUE_CLOSE_DELTA
#define EGAROUCID_MO_NNUE_CLOSE_DELTA 2
#endif
// R5: static endgame NWS ordering. MIN_DEPTH=0 disables it; DELTA=-1
// replaces all eligible non-TT evaluation terms without a closeness test.
#ifndef EGAROUCID_MO_END_NNUE_MIN_DEPTH
#define EGAROUCID_MO_END_NNUE_MIN_DEPTH 0
#endif
#ifndef EGAROUCID_MO_END_NNUE_MAX_DEPTH
#define EGAROUCID_MO_END_NNUE_MAX_DEPTH 17
#endif
#ifndef EGAROUCID_MO_END_NNUE_CLOSE_M
#define EGAROUCID_MO_END_NNUE_CLOSE_M 2
#endif
#ifndef EGAROUCID_MO_END_NNUE_CLOSE_DELTA
#define EGAROUCID_MO_END_NNUE_CLOSE_DELTA 2
#endif
static_assert(EGAROUCID_MO_END_NNUE_MIN_DEPTH >= 0);
static_assert(EGAROUCID_MO_END_NNUE_MAX_DEPTH >= EGAROUCID_MO_END_NNUE_MIN_DEPTH);
static_assert(EGAROUCID_MO_END_NNUE_CLOSE_M == 2 || EGAROUCID_MO_END_NNUE_CLOSE_M == 3);
static_assert(EGAROUCID_MO_END_NNUE_CLOSE_DELTA >= -1);
#if defined(EGAROUCID_MO_NNUE_PV_ONLY) || defined(EGAROUCID_MO_NNUE_PV_ALL)
#define EGAROUCID_MO_TRACK_PV_NODE
#endif
#if EGAROUCID_MO_NNUE_MIN_DEPTH > 0 || EGAROUCID_MO_END_NNUE_MIN_DEPTH > 0 || defined(EGAROUCID_MO_STATS) || defined(EGAROUCID_MO_NNUE_PV_ALL)
#define EGAROUCID_MO_METADATA
#ifndef EGAROUCID_NNUE
#error "NNUE move ordering and diagnostics require EGAROUCID_NNUE"
#endif
#endif
static_assert(EGAROUCID_MO_NNUE_MIN_DEPTH >= 0);
static_assert(EGAROUCID_MO_NNUE_CLOSE_M == 0 || EGAROUCID_MO_NNUE_CLOSE_M == 2 || EGAROUCID_MO_NNUE_CLOSE_M == 3);
static_assert(EGAROUCID_MO_NNUE_CLOSE_DELTA >= 0);
#if defined(EGAROUCID_MO_NNUE_PV_ONLY) && EGAROUCID_MO_NNUE_CLOSE_M != 0
#error "PV_ONLY supports R1 only"
#endif
#if defined(EGAROUCID_MO_NNUE_PV_ALL) && (defined(EGAROUCID_MO_NNUE_PV_ONLY) || EGAROUCID_MO_NNUE_CLOSE_M != 0 || defined(EGAROUCID_MO_NNUE_ONLY_NO_TT_MOVE))
#error "PV_ALL requires unrestricted R1 ordering at PV nodes"
#endif

// MPC and null-window leaves keep the historical shared threshold by default.
#if !defined(EGAROUCID_NNUE_LAZY_MPC) && defined(EGAROUCID_NNUE_LAZY)
#define EGAROUCID_NNUE_LAZY_MPC EGAROUCID_NNUE_LAZY
#endif

// Only Windows GGS builds may require locked memory. Allocation is strict:
// the tournament engine must not silently switch to ordinary pages.
#if !defined(_WIN32) || !(INCLUDE_GGS || IS_GGS_TOURNAMENT) || (defined(EGAROUCID_LARGE_PAGES) && !EGAROUCID_LARGE_PAGES)
    #undef EGAROUCID_LARGE_PAGES
    #undef EGAROUCID_LARGE_PAGES_TT
    #undef EGAROUCID_LARGE_PAGES_EVAL
#elif !defined(EGAROUCID_LARGE_PAGES_TT) && !defined(EGAROUCID_LARGE_PAGES_EVAL) && !defined(EGAROUCID_LARGE_PAGES)
    #define EGAROUCID_LARGE_PAGES 1
#endif
#ifdef EGAROUCID_LARGE_PAGES
    #if !defined(EGAROUCID_LARGE_PAGES_TT) && (!defined(USE_CLUSTERED_TT) || USE_CLUSTERED_TT)
        #define EGAROUCID_LARGE_PAGES_TT 1
    #endif
    #ifndef EGAROUCID_LARGE_PAGES_EVAL
        #define EGAROUCID_LARGE_PAGES_EVAL 1
    #endif
#endif

// folder (below the executable) of the pattern evaluation and its companion files (ordering tables, NNUE weights)
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    #define EGAROUCID_EVAL_DIR "resources/unused/p12/"  // experiment: the pattern evaluation over the NNUE patterns
#else
    #define EGAROUCID_EVAL_DIR "resources/"
#endif

// NNUE build: the 16-pattern NNUE that reads its first-layer rows with the pattern evaluation's indices
// ("shared" version, reports/20261119_3_nnue_patterns16.md; 1-minute round robin in
// reports/20261120_1_nnue16_search_positions_training.md) is the default since 2026-11-21 (the user's decision).
// Its weights are bin/resources/nnue.egnn and nnue_mpc.egnh, and its MPC error model is
// nnue/nnue_mpc_dual_head_shared16.hpp and nnue/nnue_mpc_deep_head_shared16.hpp.
// EGAROUCID_NNUE_PATTERNS12 restores the 12-pattern NNUE; its weights are in bin/resources/unused/nnue12_20261104/
// (copy them to bin/resources/ to run that build).
#if defined(EGAROUCID_NNUE) && !defined(EGAROUCID_NNUE_PATTERNS12)
    #ifndef EGAROUCID_NNUE_PATTERNS16
        #define EGAROUCID_NNUE_PATTERNS16 1
    #elif !EGAROUCID_NNUE_PATTERNS16
        #undef EGAROUCID_NNUE_PATTERNS16
    #endif
    // Generic uses the network's file-order rows, indexed directly from the board.
    #if defined(HAS_NO_AVX2)
        #undef EGAROUCID_NNUE_REUSE16
    #elif !defined(EGAROUCID_NNUE_REUSE16)
        #ifdef EGAROUCID_NNUE_PATTERNS16
            #define EGAROUCID_NNUE_REUSE16 1
        #endif
    #elif !EGAROUCID_NNUE_REUSE16
        #undef EGAROUCID_NNUE_REUSE16
    #endif
#endif
#if defined(EGAROUCID_NNUE_PATTERNS12) && (defined(EGAROUCID_NNUE_PATTERNS16) || defined(EGAROUCID_NNUE_REUSE16))
    #error "EGAROUCID_NNUE_PATTERNS12 and the 16-pattern NNUE are both defined"
#endif
#if defined(EGAROUCID_NNUE_PATTERNS16) && !defined(EGAROUCID_NNUE_MPC_DUAL_HEADER)
    #define EGAROUCID_NNUE_MPC_DUAL_HEADER "nnue/nnue_mpc_dual_head_shared16.hpp"
#endif

// NNUE build: the MPC uncertainty u comes from the dual network (EGAROUCID_NNUE_MPC_DUAL below) unless
// EGAROUCID_NNUE_MPC_SEPARATE (the separate uncertainty network) or one of the options without it is defined
#if defined(EGAROUCID_NNUE) && !defined(EGAROUCID_NNUE_MPC_DUAL) && !defined(EGAROUCID_NNUE_MPC_SEPARATE) && \
    !defined(EGAROUCID_NNUE_MPC_UNCERTAINTY) && !defined(EGAROUCID_NNUE_NO_MPC_UNCERTAINTY) && !defined(EGAROUCID_NNUE_NO_MPC_NET)
    #define EGAROUCID_NNUE_MPC_DUAL 1
#endif
#if defined(EGAROUCID_NNUE_MPC_DUAL) && defined(EGAROUCID_NNUE_MPC_SEPARATE)
    #error "EGAROUCID_NNUE_MPC_DUAL and EGAROUCID_NNUE_MPC_SEPARATE are both defined"
#endif
// NNUE build: the endgame MPC margins follow the learned per-position uncertainty (multi_probcut.hpp)
// unless EGAROUCID_NNUE_NO_MPC_UNCERTAINTY is defined
#if defined(EGAROUCID_NNUE) && !defined(EGAROUCID_NNUE_NO_MPC_UNCERTAINTY) && !defined(EGAROUCID_NNUE_MPC_UNCERTAINTY) && !defined(EGAROUCID_NNUE_MPC_DUAL)
    #define EGAROUCID_NNUE_MPC_UNCERTAINTY
#endif
// EGAROUCID_NNUE_MPC_NET: MPC margins from the MPC error network alone (multi_probcut.hpp); it reads the
// network through the uncertainty network loader. The default of NNUE builds unless
// EGAROUCID_NNUE_NO_MPC_NET is defined (then the sigma formula x0.9 and u03 are used)
#if defined(EGAROUCID_NNUE) && !defined(EGAROUCID_NNUE_NO_MPC_NET) && !defined(EGAROUCID_NNUE_MPC_NET)
    #define EGAROUCID_NNUE_MPC_NET
#endif
// EGAROUCID_NNUE_MPC_DUAL: the MPC error network's u comes from an uncertainty head on the main network's
// first layer plus 16 private units (dual network, nnue_eval.hpp init_uhead); the separate uncertainty
// network is not loaded. The default of NNUE builds since 2026-10-21 (same strength per time as the
// separate network, slightly stronger at the same depth, 2.6 MB of weights instead of 10.1 MB)
#if defined(EGAROUCID_NNUE_MPC_DUAL) && defined(EGAROUCID_NNUE_NO_MPC_NET)
    #error "EGAROUCID_NNUE_MPC_DUAL needs the MPC error network (EGAROUCID_NNUE_NO_MPC_NET is defined)"
#endif
#if defined(EGAROUCID_NNUE_MPC_DUAL) && !defined(EGAROUCID_NNUE_MPC_NET)
    #define EGAROUCID_NNUE_MPC_NET
#endif
// EGAROUCID_NNUE_MPC_DEEP_HEADER: the group of the MPC error model for endgame shallow probes deeper than
// EGAROUCID_NNUE_END_MPC_NET_MAX_DEPTH (multi_probcut.hpp), used up to EGAROUCID_NNUE_END_MPC_DEEP_MAX_DEPTH (default 40).
// Default since 2026-11-09 (the user's decision after reports/20261109_1_overnight_results.md: 8 threads, 40-42 empties
// at MPC 74%: 0.78 times the time; 36-39 empties at 93% / 98%: 0.75 / 0.64 times; no measurable accuracy loss on 198
// test boards). EGAROUCID_NNUE_NO_MPC_DEEP_HEADER restores the pattern margins at those depths.
#if defined(EGAROUCID_NNUE_MPC_NET) && !defined(EGAROUCID_NNUE_NO_MPC_DEEP_HEADER) && !defined(EGAROUCID_NNUE_MPC_DEEP_HEADER)
    #ifdef EGAROUCID_NNUE_PATTERNS16
        #define EGAROUCID_NNUE_MPC_DEEP_HEADER "nnue/nnue_mpc_deep_head_shared16.hpp"
    #else
        #define EGAROUCID_NNUE_MPC_DEEP_HEADER "nnue/nnue_mpc_deep_head_mpcdeep2.hpp"
    #endif
#endif
#if defined(EGAROUCID_NNUE_MPC_NET) && !defined(EGAROUCID_NNUE_MPC_DUAL) && !defined(EGAROUCID_NNUE_MPC_UNCERTAINTY)
    #define EGAROUCID_NNUE_MPC_UNCERTAINTY
#endif
// NNUE builds keep their own incremental instance lanes, except when the pattern evaluation uses the NNUE patterns
// (EGAROUCID_EVAL_NNUE_PATTERNS: the search features are the lanes). EGAROUCID_NNUE_SEPARATE_LANES keeps them anyway,
// as a timing reference for the shared lanes (same values, same search tree)
#if defined(EGAROUCID_NNUE_REUSE16) && (!defined(EGAROUCID_NNUE) || !defined(EGAROUCID_NNUE_PATTERNS16))
    #error "EGAROUCID_NNUE_REUSE16 requires the 16-pattern NNUE"
#endif
#if defined(EGAROUCID_NNUE_PATTERNS16) && defined(EGAROUCID_EVAL_NNUE_PATTERNS)
    #error "The 16-pattern NNUE uses the production pattern layout"
#endif
#if defined(EGAROUCID_NNUE) && !defined(HAS_NO_AVX2) && !defined(EGAROUCID_NNUE_REUSE16) && (!defined(EGAROUCID_EVAL_NNUE_PATTERNS) || defined(EGAROUCID_NNUE_SEPARATE_LANES))
    #define EGAROUCID_NNUE_OWN_LANES
#endif

// Also used for the default path in GUI settings shared between builds.
#define BOOK_EXTENSION ".egbk3"

/*
    @brief Option
*/
// use SIMD
#if EGAROUCID_SIMD_BUILD
    #define USE_SIMD true
    // #define HAS_AVX512
    #ifdef HAS_AVX512 // AVX512 build
        #define USE_AVX512 true
    #endif
#endif

// use ARM
#ifdef HAS_ARM_PROCESSOR
    #define USE_ARM true
#endif

// optimize for AMD processors
#ifdef HAS_AMD_PROCESSOR
    #define USE_AMD true
#endif

#ifndef HAS_32_BIT_OS
    #ifdef _WIN32
        #ifdef _WIN64
            #define USE_64_BIT true
        #else
            #define USE_64_BIT false
        #endif
    #else
        #define USE_64_BIT true
    #endif
#endif




/*
@brief performance settings
*/

#if USE_SIMD
    #if USE_ARM
        // vertical mirror
        #define USE_FAST_VERTICAL_MIRROR true

        // pop_count
        #define USE_BUILTIN_POPCOUNT true

        // NTZ
        #define USE_MINUS_NTZ false

        // use SIMD in evaluation (pattern) function
        #define USE_SIMD_EVALUATION true
    #else
        // vertical mirror
        #define USE_FAST_VERTICAL_MIRROR true

        // pop_count
        #define USE_BUILTIN_POPCOUNT true

        // NTZ
        #define USE_BUILTIN_NTZ true

        // next bit
        #define USE_FAST_NEXT_BIT true

        // use SIMD in evaluation (pattern) function
        #define USE_SIMD_EVALUATION true

        // use bit gather optimization
        #define USE_BIT_GATHER_OPTIMIZE true

        // use fast join_h_line
        #define USE_FAST_JOIN_H_LINE true

        #if USE_AVX512
            #define USE_AVX512_STABILITY true
        #endif

        // CRC32C Hash
        #define USE_CRC32C_HASH true
        #define USE_CRC32C_HASH_LTT true

        // TT init with SIMD
        #define USE_SIMD_TT_INIT false

    #endif
#else
    // NTZ
    #define USE_MINUS_NTZ false
#endif





/*
    @brief search settings
*/
// parity ordering
#define USE_END_PO true

// stability cut
#define USE_END_SC true
#define USE_LAST4_SC false

// enhanced transposition cutoff
#define USE_MID_ETC true

#ifndef USE_CLUSTERED_TT
// Define it as false on the command line to compare the previous 3-entry table.
#define USE_CLUSTERED_TT true
#endif

// Transposition-table replacement: when all four entries of a bucket are used, the
// entry with the smallest rank is overwritten, rank = depth * 256 + MPC level
// + W * (bit width of the node count of the search that stored the entry)
// - generation difference * 2048. W = EGAROUCID_TT_COST_REPLACEMENT (1024: doubling
// the node count counts as four more depths). 0 drops the node-count term.
// Adopted 2026-11-04 (idea 8 of reports/20261103_12_next_ideas.md).
#ifndef EGAROUCID_TT_COST_REPLACEMENT
#if USE_CLUSTERED_TT
#define EGAROUCID_TT_COST_REPLACEMENT 1024
#else
// The previous 3-entry table has no node-count term.
#define EGAROUCID_TT_COST_REPLACEMENT 0
#endif
#endif

// Endgame local table: child empties at which records are shared among
// positions that differ only in the colors of solid discs (all four lines
// full). Bit n set = used at n empties (6 <= n <= 12); 0 disables it. As in
// Edax, the side to move's solid discs are given to the opponent and the
// score is shifted, which is inexact when a game ending with empty squares
// changes the winner.
#ifndef DOGAI_LOCAL_TT_EMPTIES_MASK
#define DOGAI_LOCAL_TT_EMPTIES_MASK 0
#endif

// Multi-ProbCut
#define USE_MID_MPC true

// Let a stored result as deep as the MPC probe decide the probe, also when
// the static evaluation does not suggest probing.
#ifndef USE_MPC_TT_PROBE_CUT
#define USE_MPC_TT_PROBE_CUT true
#endif

#ifndef MPC_MAX_PROBE_NESTING
// Define it as 1 on the command line to compare the non-recursive probe search.
#define MPC_MAX_PROBE_NESTING 2
#endif
static_assert(MPC_MAX_PROBE_NESTING >= 1 && MPC_MAX_PROBE_NESTING <= 2);

// last parity ordering optimization
#define LAST_PO_OPTIMIZE true

// use parallel clog search
#define USE_PARALLEL_CLOG_SEARCH true

// The large network shares the production 16-pattern evaluation rows on x86-64 SIMD.
#if defined(EGAROUCID_NNUE) && !defined(EGAROUCID_NNUE_NO_LARGE) && defined(EGAROUCID_NNUE_REUSE16) && \
    USE_SIMD_EVALUATION && !USE_ARM && !defined(USE_NNUE_EVALUATION) && (defined(_M_X64) || defined(__x86_64__))
    #ifndef EGAROUCID_NNUE_MAX_WIDTH
        #define EGAROUCID_NNUE_MAX_WIDTH 512
    #endif
    #if EGAROUCID_NNUE_MAX_WIDTH == 512 && !defined(EGAROUCID_NNUE_LEAF_LARGE) && \
        !defined(EGAROUCID_NNUE_LARGE_PV) && !defined(EGAROUCID_NNUE_LARGE_PV_NEAR) && !defined(EGAROUCID_NNUE_LARGE_NWS)
        #define EGAROUCID_NNUE_LARGE_PV_NEAR 1
    #endif
#endif

// PV leaves can use the large network always or within a distance of alpha.
// NWS leaves have an independent threshold; LEAF_LARGE applies to both.
#if defined(EGAROUCID_NNUE_LEAF_LARGE) || defined(EGAROUCID_NNUE_LARGE_PV) || defined(EGAROUCID_NNUE_LARGE_PV_NEAR) || defined(EGAROUCID_NNUE_LARGE_NWS)
    #ifdef EGAROUCID_NNUE_NO_LARGE
        #error "EGAROUCID_NNUE_NO_LARGE cannot be combined with a large NNUE leaf policy"
    #endif
    #define EGAROUCID_NNUE_HAS_LARGE
#endif
#if defined(EGAROUCID_NNUE_LARGE_PV_NEAR)
static_assert(EGAROUCID_NNUE_LARGE_PV_NEAR >= 0);
#ifdef EGAROUCID_NNUE_LARGE_PV
#error "Choose either unconditional or near-alpha large NNUE at PV leaves"
#endif
#endif
#if defined(EGAROUCID_NNUE_LEAF_LARGE) && (defined(EGAROUCID_NNUE_LARGE_PV) || defined(EGAROUCID_NNUE_LARGE_PV_NEAR) || defined(EGAROUCID_NNUE_LARGE_NWS))
#error "Choose either the symmetric leaf policy or separate PV/NWS policies"
#endif
#ifdef EGAROUCID_NNUE_LARGE_NWS
static_assert(EGAROUCID_NNUE_LARGE_NWS >= 0);
#endif

#if USE_SIMD_EVALUATION && !USE_ARM && !defined(USE_NNUE_EVALUATION)
    #if defined(EGAROUCID_PATTERN_EVAL_GATHER) && defined(EGAROUCID_PATTERN_EVAL_PACKED64)
        #error "Select only one pattern evaluation override"
    #endif
    #if USE_AMD || defined(EGAROUCID_PATTERN_EVAL_PACKED64)
        #define USE_PATTERN_EVAL_PACKED64 1
    #elif defined(EGAROUCID_PATTERN_EVAL_GATHER) || !(defined(_M_X64) || defined(__x86_64__))
        #define USE_PATTERN_EVAL_GATHER 1
    #else
        #define USE_PATTERN_EVAL_AUTO 1
    #endif
#endif

// use only Dim0 evaluation
#define USE_DIM0_ONLY_EVALUATION true

// Separate pattern models for automatic static ordering and shallow probes.
// false builds an ordinary-evaluation baseline without additional models.
#ifndef USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION
#define USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION true
#endif

// MPC pre calculation
#ifndef USE_MPC_PRE_CALCULATION
    #define USE_MPC_PRE_CALCULATION true
#endif

// ALL-node early splitting. 0 preserves the established YBWC search.
// Only scheduling changes: bounds, pruning and returned values are unchanged.
#ifndef EGAROUCID_YBWC_ALL_SPLIT
#define EGAROUCID_YBWC_ALL_SPLIT 1
#endif
// In discs: MARGIN=2 means TT upper <= alpha + 2 discs (NOT alpha - 2).
#ifndef EGAROUCID_YBWC_ALL_SPLIT_MARGIN
#define EGAROUCID_YBWC_ALL_SPLIT_MARGIN 4
#endif
// Smallest CHILD depths; END also covers MPC probes from endgame nodes.
// The ordinary split-depth gates still apply. END=99 disables both paths.
#ifndef YBWC_MID_SPLIT_MIN_DEPTH
#define YBWC_MID_SPLIT_MIN_DEPTH 6
#endif
#ifndef EGAROUCID_YBWC_ALL_SPLIT_MID_MIN_DEPTH
#define EGAROUCID_YBWC_ALL_SPLIT_MID_MIN_DEPTH YBWC_MID_SPLIT_MIN_DEPTH
#endif
#ifndef EGAROUCID_YBWC_ALL_SPLIT_END_MIN_DEPTH
#define EGAROUCID_YBWC_ALL_SPLIT_END_MIN_DEPTH YBWC_END_SPLIT_MIN_DEPTH
#endif
// TT entry depth >= current node depth - G; negative G disables this filter.
// MPC level is deliberately unrestricted. This lookup is only a predictor.
#ifndef EGAROUCID_YBWC_ALL_SPLIT_TT_DEPTH_GAP
#define EGAROUCID_YBWC_ALL_SPLIT_TT_DEPTH_GAP -1
#endif
// Propagate expected CUT/ALL types in Nws_node_hint, without affecting eval.
#ifndef EGAROUCID_YBWC_ALL_SPLIT_PARENT
#define EGAROUCID_YBWC_ALL_SPLIT_PARENT 1
#endif
// Diagnostics only: visits/predictions, actual early splits, fail-high splits,
// and subtree nodes in moves ordered after the successful fail-high move.
#ifndef EGAROUCID_YBWC_ALL_SPLIT_STATS
#define EGAROUCID_YBWC_ALL_SPLIT_STATS 0
#endif

// Predicted CUT nodes: after the eldest fails low, search K more moves on
// the owner before publishing the remaining siblings. 0 disables the delay.
// CUT prediction uses a TT lower bound > alpha at any depth/MPC level, or
// the parent hint when ALL_SPLIT_PARENT=1. It never supplies a search bound.
#ifndef EGAROUCID_YBWC_CUT_DELAY
#define EGAROUCID_YBWC_CUT_DELAY 0
#endif
// Idle workers (and waiting owners within their existing descendant scope)
// prefer the joinable split with greatest depth, then an ALL prediction.
#ifndef EGAROUCID_YBWC_JOIN_PRIORITY
#define EGAROUCID_YBWC_JOIN_PRIORITY 0
#endif
// W5 experiments. 0 preserves 726e67041. Late hand-out changes only a
// retried split's minimum count of unstarted moves (owner move included).
#ifndef EGAROUCID_YBWC_LATE_MIN_MOVES
#define EGAROUCID_YBWC_LATE_MIN_MOVES 0
#endif
// A waiting owner may help elsewhere at child depth <= this value, without
// nested parallelism, checking its own completion between moves. 0 disables.
#ifndef EGAROUCID_YBWC_OWNER_ELSEWHERE_DEPTH
#define EGAROUCID_YBWC_OWNER_ELSEWHERE_DEPTH 0
#endif
// Idle pool workers first try the normal caps everywhere. Only if that
// fails, allow this many workers (owner included) on an endgame split and
// twice this many on a midgame split. 0 disables the second pass.
#ifndef EGAROUCID_YBWC_ADAPTIVE_CAP
#define EGAROUCID_YBWC_ADAPTIVE_CAP 0
#endif
static_assert(EGAROUCID_YBWC_LATE_MIN_MOVES == 0 || EGAROUCID_YBWC_LATE_MIN_MOVES >= 2);
static_assert(EGAROUCID_YBWC_OWNER_ELSEWHERE_DEPTH >= 0 && EGAROUCID_YBWC_ADAPTIVE_CAP >= 0);
#define EGAROUCID_YBWC_PREDICT (EGAROUCID_YBWC_ALL_SPLIT || EGAROUCID_YBWC_CUT_DELAY > 0 || EGAROUCID_YBWC_JOIN_PRIORITY)
static_assert(EGAROUCID_YBWC_CUT_DELAY >= 0, "CUT delay must be nonnegative");

// YBWC
#ifndef USE_SHARED_YBWC
// Define it as false on the command line to compare the one-task-per-move split.
#define USE_SHARED_YBWC true
#endif
// An owner of a shared YBWC split that has handed out all of its moves joins
// a split below its helpers instead of sleeping until they finish.
#ifndef USE_YBWC_HELPFUL_MASTER
#define USE_YBWC_HELPFUL_MASTER true
#endif
// Owner, helpers and joiners searching one split at the same time. With 5,
// the MPC endgame visited about 12% more nodes than with 4.
#ifndef YBWC_JOIN_MAX_WORKERS
#define YBWC_JOIN_MAX_WORKERS 4
#endif
// The same for midgame splits, including MPC probes from endgame nodes. With
// idle threads joining, 8 took about 0.97 times the midgame time of 4.
#ifndef YBWC_MID_JOIN_MAX_WORKERS
#define YBWC_MID_JOIN_MAX_WORKERS 8
#endif
// Join only splits where this many handed-out moves already failed low,
// i.e. nodes that look like ALL nodes whose remaining moves are all needed.
// 0 since 2026-10-23 (any split with moves left): about 40% of the thread time
// was idle in the 20-thread NNUE midgame; with 0 the midgame took 0.951 times
// the time at 20 threads (13 paired runs) and 0.960 at 10 threads, the 40-42
// empty MPC endgame 0.956 (6 runs), with 2-5% more nodes.
#ifndef YBWC_JOIN_MIN_FAIL_LOW
#define YBWC_JOIN_MIN_FAIL_LOW 0
#endif
// How far below its own split an owner looks for work.
#ifndef YBWC_JOIN_MAX_LEVELS
#define YBWC_JOIN_MAX_LEVELS 16
#endif
// An idle pool thread joins a split with unclaimed moves anywhere in the
// search instead of sleeping until a new split is created. Splits created
// while every thread was busy otherwise keep their moves to their owners.
#ifndef USE_YBWC_IDLE_JOIN
#define USE_YBWC_IDLE_JOIN true
#endif
// A shared split declined because every thread was busy is retried before
// each later move, instead of handing a thread that became free one move.
#ifndef YBWC_RETRY_SHARED_SPLIT
#define YBWC_RETRY_SHARED_SPLIT true
#endif
#define USE_YBWC_NWS true
#define USE_YBWC_NEGASCOUT true
#define USE_YBWC_NEGASCOUT_ANALYZE false
// Midgame LMR (ybwc.hpp mid_nws_lmr_reduction) is applied by the owner of a split only: moves that
// shared-split helpers take and moves of the serial NWS loop are searched at full depth, so the amount of
// LMR depends on how many threads help. true reduces those moves too (one thread already reduces every
// eligible move, because nothing is handed out).
// Midgame LMR at all (reduction 1 from depth 8 for the 4th and later young brothers, ybwc.hpp). Off since
// 2026-10-23: without it the NNUE GGS engine searched fewer nodes at the same depth (one thread, 120 GGS positions
// at depths 21-28: 0.78-0.84 times the time; 20 threads, depth 27: 0.95 times) and reached about 0.3 ply deeper in
// 3 s and 15 s per move at 20 threads (reports/20261022_3_overnight_improvements.md).
#ifndef USE_MID_LMR
#define USE_MID_LMR false
#endif
#ifndef USE_MID_LMR_ALL_PATHS
#define USE_MID_LMR_ALL_PATHS false
#endif
// A shared YBWC split copies the owner's Search for its seed and for every helper. true copies only the
// evaluation slots up to the current ply (about 24 KB of a NNUE Search are slots; the search is the same).
#ifndef YBWC_LIVE_SEARCH_COPY
#define YBWC_LIVE_SEARCH_COPY false
#endif
// W6 split-cost diagnostics: steady_clock (QPC on Windows), compiled out at 0.
#ifndef EGAROUCID_YBWC_COST_STATS
#define EGAROUCID_YBWC_COST_STATS 0
#endif
// Copy the current pattern slot and the NNUE anchor/pending move chain only.
// Helpers never undo below the split ply. Other evaluation layouts use the
// existing live-prefix copy. Independent of YBWC_LIVE_SEARCH_COPY.
// On by default since 2026-11-13; W8 time ratios: 10/12 <=1.01, mid27/20t 1.024, end25/8t 1.019; move rules passed.
#ifndef EGAROUCID_YBWC_COMPACT_SEARCH_COPY
#define EGAROUCID_YBWC_COMPACT_SEARCH_COPY 1
#endif
// Idle pool workers retry briefly before sleeping; microseconds, 0 = baseline.
// A bounded pause loop checks the notification epoch without scanning repeatedly.
#ifndef EGAROUCID_YBWC_SPIN_US
#define EGAROUCID_YBWC_SPIN_US 0
#endif
static_assert(EGAROUCID_YBWC_SPIN_US >= 0);
// Inside MPC probes started from endgame nodes (midgame searches), split only children at least this deep.
// In September most of the extra nodes of parallel endgame searches with MPC were inside such probes,
// which split from child depth 6 like the midgame. 0 keeps the midgame rule.
#ifndef YBWC_END_PROBE_SPLIT_MIN_DEPTH
#define YBWC_END_PROBE_SPLIT_MIN_DEPTH 0
#endif

// Order deep endgame NWS moves with shallow searches, like Edax and Melody,
// instead of only mobility and a static evaluation.  In the MPC40 benchmark
// this more than halved the time.
#ifndef USE_END_NWS_SEARCH_ORDERING
#define USE_END_NWS_SEARCH_ORDERING true
#endif
#ifndef END_NWS_SEARCH_ORDERING_MIN_DEPTH
#define END_NWS_SEARCH_ORDERING_MIN_DEPTH 18
#endif
// Highest MPC level (0: 74%, 1: 88%, 2: 93%, ... 5: 99.9%) that uses it from
// the depth above. Higher levels use it only from
// END_NWS_SEARCH_ORDERING_EXACT_MIN_DEPTH. 5 (up to 99.9%; exact searches still
// from that depth) since 2026-10-23: with the NNUE engine, 20 GGS positions at
// 36-39 empties took 0.93 times the time at 98% and 99% and 0.905 times at 99.9%
// (20 threads) with the same values as before (it was 2: up to 93%).
#ifndef END_NWS_SEARCH_ORDERING_MAX_MPC_LEVEL
#define END_NWS_SEARCH_ORDERING_MAX_MPC_LEVEL 6 // through 99.99%, excluding exact
#endif
// Remaining depth from which the other levels, including the exact search,
// use it.  Near the root of 32-34 empty exact searches it cut the time by
// 10-17%; from 24 empties the ordering cost exceeded the gain.
#ifndef END_NWS_SEARCH_ORDERING_EXACT_MIN_DEPTH
#define END_NWS_SEARCH_ORDERING_EXACT_MIN_DEPTH 26
#endif

// aspiration search in negascout
#define USE_ASPIRATION_NEGASCOUT false

// Root aspiration window (idea 4 of reports/20261103_12_next_ideas.md): half width in discs of the
// window around the value of the previous completed iteration in which the root of the next
// iteration is searched (timed and fixed-level iterative deepening). 0 = the original window.
// 3 by default since 2026-11-05 (the user adopted idea 4).
#ifndef EGAROUCID_ROOT_ASPIRATION
#define EGAROUCID_ROOT_ASPIRATION 3
#endif

// Extend a sufficiently deep midgame PV to the end of the game. The trigger
// follows Edax's depth-dependent schedule and does not depend on a time limit.
#ifndef USE_PV_EXTENSION
#define USE_PV_EXTENSION true
#endif

// Hash level setting
#define USE_CHANGEABLE_HASH_LEVEL true

// transposition table stack / heap
// if false, USE_CHANGEABLE_HASH_LEVEL must be true
#ifndef TT_USE_STACK
#define TT_USE_STACK true
#endif

// flip SIMD / AVX512 optimization for each compiler
#define AUTO_FLIP_OPT_BY_COMPILER true

// Root Lazy SMP search
#define USE_LAZY_SMP true

// YBWC splitted task termination (less idoling, more nodes)
#ifndef USE_YBWC_SPLITTED_TASK_TERMINATION
#define USE_YBWC_SPLITTED_TASK_TERMINATION false
#endif

// last flip pass optimization
#define LAST_FLIP_PASS_OPT true

// killer move in move ordering
#define USE_KILLER_MOVE_MO false
#define USE_KILLER_MOVE_NWS_MO false



/*
    @brief debug settings
*/

// search statistics
#define USE_SEARCH_STATISTICS false

// Local TT statistics
#ifndef USE_LOCAL_TT_STATISTICS
#define USE_LOCAL_TT_STATISTICS false
#endif

// thread monitor
#define USE_THREAD_MONITOR false

// YBWC split statistics
#ifndef USE_YBWC_SPLIT_STATISTICS
#define USE_YBWC_SPLIT_STATISTICS false
#endif

// Endgame YBWC tuning.  These remain externally overridable so cold-TT A/B
// binaries can differ by one scheduling factor without editing the source.
#ifndef YBWC_END_SPLIT_MIN_DEPTH
#define YBWC_END_SPLIT_MIN_DEPTH 15
#endif
#ifndef YBWC_SELECTIVE_END_SPLIT_MIN_DEPTH
// The tournament's first endgame pass is 74%.  Higher-selectivity and exact
// searches retain the established split depth.
#define YBWC_SELECTIVE_END_SPLIT_MIN_DEPTH 18
#endif
// Apply the selective endgame split floor at the parent-side split gates too.
// Keep this disabled by default until the A/B benchmark has validated it.
#ifndef YBWC_ENFORCE_SELECTIVE_END_SPLIT_MIN_DEPTH
#define YBWC_ENFORCE_SELECTIVE_END_SPLIT_MIN_DEPTH false
#endif
#ifndef YBWC_END_MAX_SPLIT_TASKS
#define YBWC_END_MAX_SPLIT_TASKS THREAD_SIZE_INF
#endif
// Zero preserves the depth-dependent defaults in ybwc.hpp.  Values 1-3 use a
// fixed minimum number of remaining younger moves at every endgame split.
#ifndef YBWC_END_MIN_REMAINING_MOVES
#define YBWC_END_MIN_REMAINING_MOVES 0
#endif
#ifndef YBWC_END_WAIT_HELP
#define YBWC_END_WAIT_HELP false
#endif

// Search the moves used by the GGS ambiguity probe concurrently.  Keep this
// externally overridable so the scheduling policy can be A/B benchmarked.
#ifndef USE_AI_GET_VALUES_CANDIDATE_PARALLEL
#define USE_AI_GET_VALUES_CANDIDATE_PARALLEL true
#endif

// Poll split cancellation inside the specialized endgame NWS.  A sparse poll
// avoids paying an atomic load at every endgame node.
#ifndef USE_END_NWS_CANCELLATION_POLLING
#define USE_END_NWS_CANCELLATION_POLLING true
#endif
#ifndef END_NWS_CANCELLATION_POLL_MASK
#define END_NWS_CANCELLATION_POLL_MASK 1023
#endif

// Tree-parallel midgame search scales poorly beyond this many in-flight split
// tasks on the tournament workload. Exact searches keep the full pool. With
// USE_YBWC_HELPFUL_MASTER, 14 tasks were faster than 9 in the midgame without
// more nodes, while MPC probes inside the endgame visited more nodes, so those
// probes keep 9. With 28 threads, that cap kept 55% of the thread time idle
// (see YBWC_IDLE_PROFILE). Idle threads that join splits which already
// failed low use the whole pool well: with YBWC_RETRY_SHARED_SPLIT, the
// midgame took about 0.93 times the time of the 14-task cap at both 20 and
// 28 threads.
#ifndef YBWC_MID_MAX_SPLIT_TASKS
    #if USE_YBWC_IDLE_JOIN
        #define YBWC_MID_MAX_SPLIT_TASKS THREAD_SIZE_INF
    #elif USE_YBWC_HELPFUL_MASTER
        #define YBWC_MID_MAX_SPLIT_TASKS 14
    #else
        #define YBWC_MID_MAX_SPLIT_TASKS 9
    #endif
#endif
#ifndef YBWC_END_PROBE_MAX_SPLIT_TASKS
    #define YBWC_END_PROBE_MAX_SPLIT_TASKS 9
#endif

/*
    @brief tuning
*/

// move ordering
#define TUNE_MOVE_ORDERING false

// probcut
#define TUNE_PROBCUT_MID false
#define TUNE_PROBCUT_END false

// local strategy
#define TUNE_LOCAL_STRATEGY false


/*
    @brief test
*/

// endgame accuracy test
#define TEST_ENDGAME_ACCURACY false




/*
    @brief path definition
*/
#ifdef __APPLE__
    #ifdef GUI_BUILD
        #include <Siv3D.hpp>
        const std::string EXE_DIRECTORY_PATH = FileSystem::RelativePath(Resource(U"")).narrow();
    #else
        const std::string EXE_DIRECTORY_PATH = "./";
    #endif
#elif __linux__
    #include <filesystem>
    #include <linux/limits.h>
    #include <unistd.h>
    inline std::string get_exe_directory_path_linux() {
        char raw_path[PATH_MAX + 1] = {};
        const ssize_t len = readlink("/proc/self/exe", raw_path, PATH_MAX);
        if (len <= 0) {
            return "./";
        }
        raw_path[len] = '\0';
        std::filesystem::path binary_path(raw_path);
        return binary_path.parent_path().string() + "/";
    }
    const std::string EXE_DIRECTORY_PATH = get_exe_directory_path_linux();
#else // Windows
    const std::string EXE_DIRECTORY_PATH = "./";
#endif
