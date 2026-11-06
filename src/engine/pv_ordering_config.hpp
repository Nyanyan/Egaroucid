// W5 PV move-ordering experiments. All behavior switches default to off.
#pragma once
#ifndef EGAROUCID_PV_MO_MIN_DEPTH
#define EGAROUCID_PV_MO_MIN_DEPTH 4
#endif
#ifndef EGAROUCID_PV_MO_SHALLOW
#define EGAROUCID_PV_MO_SHALLOW 0
#endif
#ifndef EGAROUCID_PV_MO_SHALLOW_MAX
#define EGAROUCID_PV_MO_SHALLOW_MAX 8
#endif
#ifndef EGAROUCID_PV_MO_SHALLOW_END_ADD
#define EGAROUCID_PV_MO_SHALLOW_END_ADD 1
#endif
// MPC enum level, not an integer percentage; MPC_74_LEVEL denotes 74%.
#ifndef EGAROUCID_PV_MO_SHALLOW_MPC
#define EGAROUCID_PV_MO_SHALLOW_MPC MPC_74_LEVEL
#endif
#ifndef EGAROUCID_PV_MO_TT_KIND
#define EGAROUCID_PV_MO_TT_KIND 0
#endif
#ifndef EGAROUCID_PV_MO_UNVERIFIED_BONUS
#define EGAROUCID_PV_MO_UNVERIFIED_BONUS 2
#endif
#ifndef EGAROUCID_PV_MO_SECOND_BONUS
#define EGAROUCID_PV_MO_SECOND_BONUS 1
#endif
#ifndef EGAROUCID_PV_MO_TT_COST_W
#define EGAROUCID_PV_MO_TT_COST_W 0
#else
// Test presence, not its numeric value in #if: fractional weights are valid.
#define EGAROUCID_PV_MO_COST_ENABLED
#endif
#ifndef EGAROUCID_PV_STATS_SAMPLE
#define EGAROUCID_PV_STATS_SAMPLE 1
#endif
#if EGAROUCID_PV_MO_TT_KIND && !EGAROUCID_PV_MO_SHALLOW
#error "PV TT-kind ordering requires EGAROUCID_PV_MO_SHALLOW != 0"
#endif
#if (defined(EGAROUCID_PV_MO_NNUE) || defined(EGAROUCID_PV_STATS)) && !defined(EGAROUCID_NNUE)
#error "PV NNUE ordering and PV signal diagnostics require EGAROUCID_NNUE"
#endif
#if EGAROUCID_PV_MO_SHALLOW || EGAROUCID_PV_MO_TT_KIND || defined(EGAROUCID_PV_MO_NNUE) || defined(EGAROUCID_PV_MO_TT_BOUNDS) || defined(EGAROUCID_PV_MO_COST_ENABLED)
#define EGAROUCID_PV_MO_ENABLED
#endif
static_assert(EGAROUCID_PV_MO_MIN_DEPTH >= 2);
static_assert(EGAROUCID_PV_MO_SHALLOW >= 0 && EGAROUCID_PV_MO_SHALLOW <= 3);
static_assert(EGAROUCID_PV_MO_SHALLOW_MAX >= 1);
static_assert(EGAROUCID_PV_MO_TT_KIND >= 0 && EGAROUCID_PV_MO_TT_KIND <= 2);
static_assert(EGAROUCID_PV_STATS_SAMPLE >= 1);
