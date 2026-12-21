/*
    Egaroucid Project

    @file time_management.hpp
        Time management system
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include "ai.hpp"

// Only a timed-out policy comparison may spend this once-per-own-move budget.
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_VERIFY_RESCUE_MSEC) && EGAROUCID_GGS3_VERIFY_RESCUE_MSEC > 0
    #define EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED 1
    #ifndef EGAROUCID_GGS3_VERIFY_RESCUE_MIN_N_EMPTY
        #define EGAROUCID_GGS3_VERIFY_RESCUE_MIN_N_EMPTY 43
    #endif
    #ifndef EGAROUCID_GGS3_VERIFY_RESCUE_MAX_N_EMPTY
        #define EGAROUCID_GGS3_VERIFY_RESCUE_MAX_N_EMPTY 50
    #endif
    #ifndef EGAROUCID_GGS3_VERIFY_RESCUE_MIN_REMAINING_MSEC
        #define EGAROUCID_GGS3_VERIFY_RESCUE_MIN_REMAINING_MSEC 100000
    #endif
    static_assert(EGAROUCID_GGS3_VERIFY_RESCUE_MSEC <= 3000,
        "Verification rescue must not exceed 3000 milliseconds per move");
    static_assert(EGAROUCID_GGS3_VERIFY_RESCUE_MIN_N_EMPTY >= 0 &&
        EGAROUCID_GGS3_VERIFY_RESCUE_MAX_N_EMPTY <= 60 &&
        EGAROUCID_GGS3_VERIFY_RESCUE_MIN_N_EMPTY <= EGAROUCID_GGS3_VERIFY_RESCUE_MAX_N_EMPTY);
    static_assert(EGAROUCID_GGS3_VERIFY_RESCUE_MIN_REMAINING_MSEC >= 0);

    struct Time_management_ggs3_verify_rescue {
        using Clock = std::chrono::steady_clock;
        using Time_point = Clock::time_point;
        bool eligible = false;
        bool used = false;
        uint64_t r0_msec = 0ULL;
        uint64_t extra_msec = 0ULL;
        uint64_t move_deadline_msec = 0ULL;
        uint64_t safe_deadline_msec = 0ULL;
        uint64_t deadline_msec = 0ULL;
        Time_point move_deadline{};
        Time_point safe_deadline{};
        Time_point deadline{};

        static bool applies(int n_empties, uint64_t r0) {
            return n_empties >= EGAROUCID_GGS3_VERIFY_RESCUE_MIN_N_EMPTY &&
                n_empties <= EGAROUCID_GGS3_VERIFY_RESCUE_MAX_N_EMPTY &&
                r0 >= EGAROUCID_GGS3_VERIFY_RESCUE_MIN_REMAINING_MSEC;
        }

        Time_management_ggs3_verify_rescue() = default;

        Time_management_ggs3_verify_rescue(int n_empties, uint64_t r0,
                uint64_t move_cap, uint64_t start, Time_point steady_start = Clock::now())
            : eligible(applies(n_empties, r0)), r0_msec(r0) {
            const uint64_t cap = move_cap > 0ULL ? std::min(move_cap, r0) : r0;
            move_deadline_msec = start + cap;
            safe_deadline_msec = start + r0;
            move_deadline = steady_start + std::chrono::milliseconds(cap);
            safe_deadline = steady_start + std::chrono::milliseconds(r0);
        }

        bool begin(uint64_t verify_deadline_msec, Time_point verify_deadline,
                uint64_t now, Time_point steady_now = Clock::now()) {
            if (!eligible || used) return false;
            used = true;
            // Anchor to the expired comparison deadline, never to a late wakeup.
            deadline_msec = std::min({verify_deadline_msec + EGAROUCID_GGS3_VERIFY_RESCUE_MSEC,
                move_deadline_msec + EGAROUCID_GGS3_VERIFY_RESCUE_MSEC, safe_deadline_msec});
            const auto extra = std::chrono::milliseconds(EGAROUCID_GGS3_VERIFY_RESCUE_MSEC);
            deadline = std::min({verify_deadline + extra, move_deadline + extra, safe_deadline});
            if (deadline_msec <= now || deadline <= steady_now) return false;
            extra_msec = deadline_msec > verify_deadline_msec ? deadline_msec - verify_deadline_msec : 0ULL;
            return extra_msec > 0ULL;
        }

        uint64_t remaining(uint64_t now) const {
            return deadline_msec > now ? deadline_msec - now : 0ULL;
        }
    };
#else
    #define EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED 0
#endif

#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
#if EGAROUCID_BOOK_EXIT_SURPLUS_CAP
constexpr uint64_t GGS3_BOOK_EXIT_PROBE_CAP_MSEC = 15000;
constexpr uint64_t GGS3_BOOK_EXIT_EXTRA_RESERVE_MSEC = 1000;
#endif
// The GGS caller supplies its quantized MAIN clock after communication safety.
// Keep allocation separate from the whole-move deadline. All probes, retries,
// aspiration re-searches and added milliseconds share this one anchored bound.
inline uint64_t time_management_ggs3_clock10s_v3_hard_cap(int empties, uint64_t safe_clock, bool contest_book = false) {
    const double r = static_cast<double>(safe_clock);
    // The caller has already rounded down to seconds and deducted the network
    // margin. Leave another 0.9 s for follow-up solves at the first exact turn.
    double reserve = (empties == 34 || empties == 35) ? 9650.0 : 8750.0;
#if EGAROUCID_BOOK_EXIT_SURPLUS_CAP
    // Keep one more clock tick for follow-up solves in contest games. This
    // raises the reserve once, without deducting a second on every move.
    if (contest_book && empties <= 35) reserve += GGS3_BOOK_EXIT_EXTRA_RESERVE_MSEC;
#endif
    const double fraction = empties >= 43 ? 0.50 : empties >= 36 ? 0.70 : 1.0;
    const double surplus = fraction * std::max(0.0, r - reserve);
    // Taper below the target. Even a short clock keeps a small legal-move budget.
    const double short_move = std::min(0.08 * r, std::max(0.025 * r, 0.16 * (r - 7000.0)));
    return std::max<uint64_t>(1ULL, static_cast<uint64_t>(std::max(short_move, surplus)));
}

inline uint64_t time_management_ggs3_clock10s_v3_allocation(int empties, uint64_t clock,
        uint64_t ordinary, uint64_t hard_cap) {
    const double scale = empties >= 49 ? 1.35 : empties >= 37 ? 1.60 : empties >= 33 ? 1.20 : 1.0;
    uint64_t allocation = static_cast<uint64_t>(static_cast<double>(ordinary) * scale);
    if (empties >= 21 && empties <= 32) {
        allocation = std::max(allocation, std::min<uint64_t>(1000ULL, clock / 12ULL));
    }
    return std::min(allocation, hard_cap);
}
#endif

// Whole-move budget; the caller supplies its initial clock after safety deductions.
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP
    #define EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED 1
    static_assert(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1, "Low-clock move cap must be 0 or 1");
    #ifndef EGAROUCID_GGS3_LOW_CLOCK_MAX_REMAINING_MSEC
        #define EGAROUCID_GGS3_LOW_CLOCK_MAX_REMAINING_MSEC 60000
    #endif
    #ifndef EGAROUCID_GGS3_LOW_CLOCK_MOVE_USE_PERCENT
        #define EGAROUCID_GGS3_LOW_CLOCK_MOVE_USE_PERCENT 40
    #endif
    #ifndef EGAROUCID_GGS3_LOW_CLOCK_MIN_N_EMPTY
        #define EGAROUCID_GGS3_LOW_CLOCK_MIN_N_EMPTY 29
    #endif
    #ifndef EGAROUCID_GGS3_LOW_CLOCK_MAX_N_EMPTY
        #define EGAROUCID_GGS3_LOW_CLOCK_MAX_N_EMPTY 36
    #endif
    static_assert(EGAROUCID_GGS3_LOW_CLOCK_MAX_REMAINING_MSEC > 0);
    static_assert(EGAROUCID_GGS3_LOW_CLOCK_MOVE_USE_PERCENT > 0 &&
        EGAROUCID_GGS3_LOW_CLOCK_MOVE_USE_PERCENT <= 100);
    static_assert(EGAROUCID_GGS3_LOW_CLOCK_MIN_N_EMPTY >= 0 &&
        EGAROUCID_GGS3_LOW_CLOCK_MAX_N_EMPTY <= 60 &&
        EGAROUCID_GGS3_LOW_CLOCK_MIN_N_EMPTY <= EGAROUCID_GGS3_LOW_CLOCK_MAX_N_EMPTY);

    struct Time_management_ggs3_low_clock {
        using Clock = std::chrono::steady_clock;
        using Time_point = Clock::time_point;
        Time_point steady_deadline{};
        bool active = false;
        uint64_t deadline_msec = 0ULL;
        uint64_t cap_msec = 0ULL;

        static bool applies(int n_empties, uint64_t initial_remaining_msec) {
            return n_empties >= EGAROUCID_GGS3_LOW_CLOCK_MIN_N_EMPTY &&
                n_empties <= EGAROUCID_GGS3_LOW_CLOCK_MAX_N_EMPTY &&
                initial_remaining_msec < EGAROUCID_GGS3_LOW_CLOCK_MAX_REMAINING_MSEC;
        }

        Time_management_ggs3_low_clock() = default;

        Time_management_ggs3_low_clock(int n_empties, uint64_t initial_remaining_msec,
                uint64_t old_move_cap_msec, uint64_t start_msec, Time_point steady_start = Clock::now()) {
            active = applies(n_empties, initial_remaining_msec);
            if (active) {
                // Integer arithmetic implements floor(percent * R0 / 100).
                uint64_t percentage_cap = initial_remaining_msec / 100ULL *
                    EGAROUCID_GGS3_LOW_CLOCK_MOVE_USE_PERCENT +
                    initial_remaining_msec % 100ULL * EGAROUCID_GGS3_LOW_CLOCK_MOVE_USE_PERCENT / 100ULL;
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
                // Only the amount above the reserve can exceed the 40% rule.
                if (n_empties <= 35 && initial_remaining_msec > 9650ULL) {
                    percentage_cap = std::max<uint64_t>(percentage_cap, initial_remaining_msec - 9650ULL);
                }
#endif
                // The existing plan uses zero to mean no whole-move bound.
                cap_msec = old_move_cap_msec > 0ULL ?
                    std::min(old_move_cap_msec, percentage_cap) : percentage_cap;
                deadline_msec = start_msec + cap_msec;
                steady_deadline = steady_start + std::chrono::milliseconds(cap_msec);
            }
        }

#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
        void bind_move_cap(uint64_t cap, uint64_t start, Time_point steady_start) {
            if (active) cap = std::min(cap, cap_msec);
            active = true;
            cap_msec = cap;
            deadline_msec = start + cap;
            steady_deadline = steady_start + std::chrono::milliseconds(cap);
        }
#endif

        // Capture the phase deadline before launching its task. The whole-move
        // deadline stays fixed even if the controlling thread is descheduled.
        Time_point wait_deadline(uint64_t phase_msec, Time_point phase_start = Clock::now()) const {
            const Time_point phase_deadline = phase_start + std::chrono::milliseconds(phase_msec);
            return active ? std::min(phase_deadline, steady_deadline) : phase_deadline;
        }

        uint64_t limit(uint64_t requested_msec, uint64_t now_msec) const {
            if (!active) return requested_msec;
            const uint64_t remaining = deadline_msec > now_msec ? deadline_msec - now_msec : 0ULL;
            return std::min(requested_msec, remaining);
        }
    };
#else
    #define EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED 0
#endif

// X1 time shift: two own moves at 44-41 gain 1500 each; the one own
// move at 36-35 gives up 3000. Total planned weight stays the same.
#ifndef EGAROUCID_GGS_SHIFT_44_41_TIME
    #define EGAROUCID_GGS_SHIFT_44_41_TIME 0
#endif
static_assert(EGAROUCID_GGS_SHIFT_44_41_TIME == 0 || EGAROUCID_GGS_SHIFT_44_41_TIME == 1);

// Start position of GGS s8r14 games; the first-move shares of IS_GGS_TOURNAMENT builds use it unless the caller
// passes another start (FlipSight legs). Other builds only pass it through.
constexpr int TIME_MANAGEMENT_INITIAL_N_EMPTIES = 50; // 64 - 14 (s8r14)

#if IS_GGS_TOURNAMENT
#if IS_GGS_3MIN && defined(EGAROUCID_GGS3_MID_EXTRA_MSEC) && EGAROUCID_GGS3_MID_EXTRA_MSEC > 0
    #ifndef EGAROUCID_GGS3_MID_MIN_N_EMPTY
        #define EGAROUCID_GGS3_MID_MIN_N_EMPTY 43
    #endif
    #ifndef EGAROUCID_GGS3_MID_MAX_N_EMPTY
        #define EGAROUCID_GGS3_MID_MAX_N_EMPTY 50
    #endif
    #ifndef EGAROUCID_GGS3_MID_MIN_REMAINING_MSEC
        #define EGAROUCID_GGS3_MID_MIN_REMAINING_MSEC 100000
    #endif
    static_assert(EGAROUCID_GGS3_MID_MIN_N_EMPTY >= 0 &&
        EGAROUCID_GGS3_MID_MAX_N_EMPTY <= 60 &&
        EGAROUCID_GGS3_MID_MIN_N_EMPTY <= EGAROUCID_GGS3_MID_MAX_N_EMPTY);
    static_assert(EGAROUCID_GGS3_MID_MIN_REMAINING_MSEC >= 0);

    // The GGS caller has already subtracted its communication safety margin.
    inline uint64_t time_management_ggs3_mid_extra_msec(int n_empties, uint64_t safe_remaining_msec) {
        return n_empties >= EGAROUCID_GGS3_MID_MIN_N_EMPTY &&
            n_empties <= EGAROUCID_GGS3_MID_MAX_N_EMPTY &&
            safe_remaining_msec >= EGAROUCID_GGS3_MID_MIN_REMAINING_MSEC ?
                EGAROUCID_GGS3_MID_EXTRA_MSEC : 0ULL;
    }

    inline uint64_t time_management_ggs3_mid_main_limit(uint64_t main_limit, uint64_t extra_msec,
            uint64_t move_cap, uint64_t elapsed_msec) {
        const uint64_t extended = main_limit + extra_msec;
        if (move_cap == 0ULL) return extended;
        const uint64_t remaining_cap = move_cap > elapsed_msec ? move_cap - elapsed_msec : 1ULL;
        return std::min(extended, remaining_cap);
    }
#endif
    #define TIME_MANAGEMENT_REMAINING_TIME_OFFSET 180 // ms / move
    #define TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE 2200 // ms
    #ifndef TIME_MANAGEMENT_GGS_FIRST_MOVE_COE
        #define TIME_MANAGEMENT_GGS_FIRST_MOVE_COE 0.14
    #endif
    #ifndef TIME_MANAGEMENT_GGS_FIRST_REPLY_MOVE_COE
        #define TIME_MANAGEMENT_GGS_FIRST_REPLY_MOVE_COE 0.14
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PHASE_TIME_COE_45_OR_MORE
        #define TIME_MANAGEMENT_GGS_PHASE_TIME_COE_45_OR_MORE 2.05
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PHASE_TIME_COE_34_OR_MORE
        #define TIME_MANAGEMENT_GGS_PHASE_TIME_COE_34_OR_MORE 2.25
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PHASE_TIME_COE_22_OR_MORE
        #define TIME_MANAGEMENT_GGS_PHASE_TIME_COE_22_OR_MORE 2.35
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PHASE_TIME_COE_LATE
        #define TIME_MANAGEMENT_GGS_PHASE_TIME_COE_LATE 2.55
    #endif
    #ifndef TIME_MANAGEMENT_GGS_REMAINING_MOVES_EXTRA
        #define TIME_MANAGEMENT_GGS_REMAINING_MOVES_EXTRA 0.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_TIME_COE
        #define TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_TIME_COE 0.60
    #endif
    #ifndef TIME_MANAGEMENT_GGS_COMPLETE_USE_TIME_COE
        #define TIME_MANAGEMENT_GGS_COMPLETE_USE_TIME_COE 0.72
    #endif
    #ifndef TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_CAP_32_OR_MORE
        #define TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_CAP_32_OR_MORE 22000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_COMPLETE_USE_CAP_32_OR_MORE
        #define TIME_MANAGEMENT_GGS_COMPLETE_USE_CAP_32_OR_MORE 28000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_CAP_30_OR_MORE
        #define TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_CAP_30_OR_MORE 15000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_COMPLETE_USE_CAP_30_OR_MORE
        #define TIME_MANAGEMENT_GGS_COMPLETE_USE_CAP_30_OR_MORE 30000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_ENDGAME_DEPTH_TIME_COE
        #define TIME_MANAGEMENT_GGS_ENDGAME_DEPTH_TIME_COE 0.10
    #endif
    #ifndef TIME_MANAGEMENT_GGS_ENDGAME_USE_TIME_COE
        #define TIME_MANAGEMENT_GGS_ENDGAME_USE_TIME_COE 0.19
    #endif
    #ifndef TIME_MANAGEMENT_GGS_TARGET_SAFE_REMAINING_MSEC
        #define TIME_MANAGEMENT_GGS_TARGET_SAFE_REMAINING_MSEC 3000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_SHORTAGE_SOFT_MSEC_PER_MOVE
        #define TIME_MANAGEMENT_GGS_SHORTAGE_SOFT_MSEC_PER_MOVE 2600.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_SHORTAGE_HARD_MSEC_PER_MOVE
        #define TIME_MANAGEMENT_GGS_SHORTAGE_HARD_MSEC_PER_MOVE 900.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_SHORTAGE_MIN_SCALE
        #define TIME_MANAGEMENT_GGS_SHORTAGE_MIN_SCALE 0.35
    #endif
    #ifndef TIME_MANAGEMENT_GGS_MAX_RESERVE_MSEC_PER_MOVE
        #define TIME_MANAGEMENT_GGS_MAX_RESERVE_MSEC_PER_MOVE 700.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_MAX_SURPLUS_USE_COE
        #define TIME_MANAGEMENT_GGS_MAX_SURPLUS_USE_COE 0.88
    #endif
    #ifndef TIME_MANAGEMENT_GGS_LOW_TIME_MAX_USE_COE
        #define TIME_MANAGEMENT_GGS_LOW_TIME_MAX_USE_COE 0.25
    #endif
    #ifndef TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MIN_N_EMPTY
        #define TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MIN_N_EMPTY 32
    #endif
    #ifndef TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MAX_N_EMPTY
        #define TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MAX_N_EMPTY 36
    #endif
    #ifndef TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_RAMP_START_REMAINING
        #define TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_RAMP_START_REMAINING 20000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_FULL_REMAINING
        #define TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_FULL_REMAINING 32000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_LEAVE_MSEC
        #define TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_LEAVE_MSEC 12000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MAX_TIME
        #define TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MAX_TIME 12000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MIN_N_EMPTY
        #define TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MIN_N_EMPTY 30
    #endif
    #ifndef TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MAX_N_EMPTY
        #define TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MAX_N_EMPTY 31
    #endif
    #ifndef TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_RAMP_START_REMAINING
        #define TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_RAMP_START_REMAINING 20000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_FULL_REMAINING
        #define TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_FULL_REMAINING 32000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_LEAVE_MSEC
        #define TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_LEAVE_MSEC 9000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MAX_TIME
        #define TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MAX_TIME 20000.0
    #endif
    // Phase plan for s8r14 games. Each own move before the late endgame gets a
    // share of the distributable clock proportional to its phase weight. The
    // weights are the intended search time per move (ms) in a 1:00 game.
    // Without trust mode GGS charged about 0.4 s of network lag per own move
    // beyond the search. Trust mode charges the client-measured time instead,
    // so the overhead is only local processing. In the 2026-09-26 tournament
    // the own moves at 28 empties or less searched at most 1.9 s in total.
    #ifndef TIME_MANAGEMENT_GGS_PLAN_ENABLED
        #define TIME_MANAGEMENT_GGS_PLAN_ENABLED true
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_MOVE_OVERHEAD_MSEC
        #define TIME_MANAGEMENT_GGS_PLAN_MOVE_OVERHEAD_MSEC 100.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_LATE_RESERVE_MSEC
        #define TIME_MANAGEMENT_GGS_PLAN_LATE_RESERVE_MSEC 3500.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_MIDGAME_MIN_N_EMPTY
        #define TIME_MANAGEMENT_GGS_PLAN_MIDGAME_MIN_N_EMPTY 37
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_MIDGAME_MAX_N_EMPTY
        #define TIME_MANAGEMENT_GGS_PLAN_MIDGAME_MAX_N_EMPTY 46
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_EARLY_ENDGAME_MIN_N_EMPTY
        #define TIME_MANAGEMENT_GGS_PLAN_EARLY_ENDGAME_MIN_N_EMPTY 35
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_MIN_N_EMPTY
        #define TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_MIN_N_EMPTY 29
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_FIRST_MOVE_WEIGHT
        #define TIME_MANAGEMENT_GGS_PLAN_FIRST_MOVE_WEIGHT 6600.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_OPENING_WEIGHT
        #define TIME_MANAGEMENT_GGS_PLAN_OPENING_WEIGHT 4400.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_MIDGAME_WEIGHT
        #define TIME_MANAGEMENT_GGS_PLAN_MIDGAME_WEIGHT 4000.0
    #endif
    #if EGAROUCID_GGS_SHIFT_44_41_TIME
        #ifndef TIME_MANAGEMENT_GGS_PLAN_44_TO_41_WEIGHT
            #define TIME_MANAGEMENT_GGS_PLAN_44_TO_41_WEIGHT 5500.0
        #endif
        #ifndef TIME_MANAGEMENT_GGS_PLAN_SHIFTED_36_TO_35_WEIGHT
            #define TIME_MANAGEMENT_GGS_PLAN_SHIFTED_36_TO_35_WEIGHT 4000.0
        #endif
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_EARLY_ENDGAME_WEIGHT
        // The 36/35 searches also fill the TT for 34-31: with weight 4000 in
        // the 2026-10-06 3:00 games, exact results at 32 empties fell from 24%
        // to 0%, so both profiles keep 7000.
        #define TIME_MANAGEMENT_GGS_PLAN_EARLY_ENDGAME_WEIGHT 7000.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_WEIGHT
        #define TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_WEIGHT 2500.0
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_32_TO_31_WEIGHT
        #define TIME_MANAGEMENT_GGS_PLAN_32_TO_31_WEIGHT TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_WEIGHT
    #endif
    #ifndef TIME_MANAGEMENT_GGS_PLAN_30_TO_29_WEIGHT
        #if IS_GGS_3MIN
            // The last planned own move (30 or 29 empties) gets the whole rest
            // of the plan, so its weight only decides how much the earlier
            // moves leave for it. In the 2026-10-16 3:00 games (10 threads)
            // these moves used 1.5 s / 0.4 s of a 15.5 s / 16.5 s mean share,
            // because the exact search or Ponder had mostly solved them. A
            // clock replay with 1000 moved 11 s per pair to the earlier moves
            // and cut 21 of the 274 moves at 30/29 by 4.4 s on average.
            #define TIME_MANAGEMENT_GGS_PLAN_30_TO_29_WEIGHT 1000.0
        #else
            #define TIME_MANAGEMENT_GGS_PLAN_30_TO_29_WEIGHT TIME_MANAGEMENT_GGS_PLAN_32_TO_31_WEIGHT
        #endif
    #endif
#else
    #define TIME_MANAGEMENT_REMAINING_TIME_OFFSET 300 // ms / move
    #define TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE 2000 // ms
#endif
// #define TIME_MANAGEMENT_REMAINING_MOVES_OFFSET 15 // 15 * 2 = 30 moves
#define TIME_MANAGEMENT_N_MOVES_COE_30_OR_MORE 1.2 // 1.4
#define TIME_MANAGEMENT_N_MOVES_COE_40_OR_MORE_ADDITIONAL 0.1 // 0.5 // additional search
#define TIME_MANAGEMENT_N_MOVES_COE_30_OR_MORE_NOTIME 1.2
#define TIME_MANAGEMENT_ADDITIONAL_TIME_COE_BASE 1.8
#define TIME_MANAGEMENT_ADDITIONAL_TIME_COE_ADD 1.8
//#define TIME_MANAGEMENT_N_MOVES_COE_ADDITIONAL_TIME 0.97

Search_result ai(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log);

#if IS_GGS_TOURNAMENT
inline double time_management_ggs_shortage_scale(uint64_t remaining_time_msec, double remaining_moves) {
    remaining_moves = std::max(1.0, remaining_moves);
    const double soft_line = TIME_MANAGEMENT_GGS_TARGET_SAFE_REMAINING_MSEC + TIME_MANAGEMENT_GGS_SHORTAGE_SOFT_MSEC_PER_MOVE * remaining_moves;
    const double hard_line = TIME_MANAGEMENT_GGS_TARGET_SAFE_REMAINING_MSEC + TIME_MANAGEMENT_GGS_SHORTAGE_HARD_MSEC_PER_MOVE * remaining_moves;
    if ((double)remaining_time_msec >= soft_line) {
        return 1.0;
    }
    if ((double)remaining_time_msec <= hard_line) {
        return TIME_MANAGEMENT_GGS_SHORTAGE_MIN_SCALE;
    }
    const double t = ((double)remaining_time_msec - hard_line) / (soft_line - hard_line);
    return TIME_MANAGEMENT_GGS_SHORTAGE_MIN_SCALE + (1.0 - TIME_MANAGEMENT_GGS_SHORTAGE_MIN_SCALE) * t;
}

inline uint64_t time_management_ggs_cap_time_limit(uint64_t time_limit, uint64_t remaining_time_msec, double remaining_moves) {
    remaining_moves = std::max(1.0, remaining_moves);
    const double reserve = TIME_MANAGEMENT_GGS_TARGET_SAFE_REMAINING_MSEC + TIME_MANAGEMENT_GGS_MAX_RESERVE_MSEC_PER_MOVE * remaining_moves;
    // Keep the cap continuous when the clock crosses the reserve line.  The
    // previous branch changed from 25% of the clock to almost zero immediately
    // above the line, which could turn a multi-second midgame allocation into
    // a few milliseconds merely because one more millisecond was available.
    const double low_time_cap = (double)remaining_time_msec * TIME_MANAGEMENT_GGS_LOW_TIME_MAX_USE_COE;
    const double surplus_cap = std::max(
        0.0,
        ((double)remaining_time_msec - reserve) * TIME_MANAGEMENT_GGS_MAX_SURPLUS_USE_COE
    );
    const double max_use_time = std::max(low_time_cap, surplus_cap);
    return std::max<uint64_t>(1ULL, std::min<uint64_t>(time_limit, (uint64_t)std::max(1.0, max_use_time)));
}

enum class Time_management_ggs_phase {
    opening,        // 47 empties or more: the first two own moves of s8r14
    midgame,        // 46-37
    early_endgame,  // 36-35: the one long selective-endgame search
    pre_complete,   // 34-29: the moves just before the complete search
    late            // 28 or less: covered by the late reserve
};

inline Time_management_ggs_phase time_management_ggs_phase(int n_empties) {
    if (n_empties > TIME_MANAGEMENT_GGS_PLAN_MIDGAME_MAX_N_EMPTY) {
        return Time_management_ggs_phase::opening;
    }
    if (n_empties >= TIME_MANAGEMENT_GGS_PLAN_MIDGAME_MIN_N_EMPTY) {
        return Time_management_ggs_phase::midgame;
    }
    if (n_empties >= TIME_MANAGEMENT_GGS_PLAN_EARLY_ENDGAME_MIN_N_EMPTY) {
        return Time_management_ggs_phase::early_endgame;
    }
    if (n_empties >= TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_MIN_N_EMPTY) {
        return Time_management_ggs_phase::pre_complete;
    }
    return Time_management_ggs_phase::late;
}

// initial_n_empties: empty squares of the game's start position (50 for GGS s8r14; FlipSight legs pass theirs).
inline double time_management_ggs_plan_weight(int n_empties, int initial_n_empties = TIME_MANAGEMENT_INITIAL_N_EMPTIES) {
#if IS_GGS_3MIN && defined(EGAROUCID_GGS3_W35)
    static_assert(EGAROUCID_GGS3_W35 > 0, "35-empty weight must be positive");
    if (n_empties == 35) return EGAROUCID_GGS3_W35;
#endif
#if EGAROUCID_GGS_SHIFT_44_41_TIME
    if (n_empties >= 41 && n_empties <= 44) {
        return TIME_MANAGEMENT_GGS_PLAN_44_TO_41_WEIGHT;
    }
    if (n_empties >= 35 && n_empties <= 36) {
        return TIME_MANAGEMENT_GGS_PLAN_SHIFTED_36_TO_35_WEIGHT;
    }
#endif
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    // Nominal ms per own turn, including the opening supplement. Both
    // parities sum to 167 s from the first turn through 29/30 empties.
    if (n_empties >= 49 && n_empties <= 50) return 50000.0;
    if (n_empties >= 47 && n_empties <= 48) return 37000.0;
    if (n_empties >= 45 && n_empties <= 46) return 27000.0;
    if (n_empties >= 43 && n_empties <= 44) return 16500.0;
    if (n_empties >= 41 && n_empties <= 42) return 12500.0;
    if (n_empties >= 39 && n_empties <= 40) return 9500.0;
    if (n_empties >= 37 && n_empties <= 38) return 6500.0;
    if (n_empties >= 29 && n_empties <= 36) {
        constexpr double tail[] = {250, 400, 550, 1100, 1400, 5000, 5800, 1500};
        return tail[n_empties - 29];
    }
#endif
    switch (time_management_ggs_phase(n_empties)) {
        case Time_management_ggs_phase::opening:
            return initial_n_empties > 0 && n_empties >= initial_n_empties - 1 ?
                TIME_MANAGEMENT_GGS_PLAN_FIRST_MOVE_WEIGHT :
                TIME_MANAGEMENT_GGS_PLAN_OPENING_WEIGHT;
        case Time_management_ggs_phase::midgame:
            return TIME_MANAGEMENT_GGS_PLAN_MIDGAME_WEIGHT;
        case Time_management_ggs_phase::early_endgame:
            return TIME_MANAGEMENT_GGS_PLAN_EARLY_ENDGAME_WEIGHT;
        case Time_management_ggs_phase::pre_complete:
            if (n_empties <= 30) {
                return TIME_MANAGEMENT_GGS_PLAN_30_TO_29_WEIGHT;
            }
            return n_empties <= 32 ? TIME_MANAGEMENT_GGS_PLAN_32_TO_31_WEIGHT :
                TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_WEIGHT;
        case Time_management_ggs_phase::late:
            break;
    }
    return 0.0;
}

struct Time_management_ggs_plan {
    Time_management_ggs_phase phase;
    uint64_t share_msec; // 0 when the clock is below the planned reserves
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    int clock10s_v3_empties = 0;
    uint64_t clock10s_v3_clock = 0;
    uint64_t clock10s_v3_cap = 0;
    uint64_t surplus_probe_msec = 0;
#endif

    Time_management_ggs_plan()
        : phase(Time_management_ggs_phase::late), share_msec(0ULL) {}
};

// The share of this move in the time left after the late reserve and the
// per-move GGS overhead of the planned moves. Own moves are assumed to come
// every two empties; a pass only shifts the plan until the next move.
inline Time_management_ggs_plan time_management_ggs_make_plan(int n_empties, uint64_t remaining_time_msec,
        int initial_n_empties = TIME_MANAGEMENT_INITIAL_N_EMPTIES, bool contest_book = false) {
    Time_management_ggs_plan plan;
    plan.phase = time_management_ggs_phase(n_empties);
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    plan.clock10s_v3_empties = n_empties;
    plan.clock10s_v3_clock = remaining_time_msec;
    // Use the same cap for the allocation and the anchored deadline, even
    // in the late phase where there are no more nominal move weights.
    plan.clock10s_v3_cap = time_management_ggs3_clock10s_v3_hard_cap(n_empties, remaining_time_msec, contest_book);
#endif
    if (!TIME_MANAGEMENT_GGS_PLAN_ENABLED || plan.phase == Time_management_ggs_phase::late) {
        return plan;
    }
    double total_weight = 0.0;
    int n_planned_moves = 0;
    for (int e = n_empties; e >= TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_MIN_N_EMPTY; e -= 2) {
        total_weight += time_management_ggs_plan_weight(e, initial_n_empties);
        ++n_planned_moves;
    }
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    if (n_empties <= 50 && total_weight > 0.0) {
        const double available = std::max(0.0, double(remaining_time_msec) - 8750.0 -
            TIME_MANAGEMENT_GGS_PLAN_MOVE_OVERHEAD_MSEC * n_planned_moves);
        const double nominal = time_management_ggs_plan_weight(n_empties, initial_n_empties);
        const double carry = std::max(0.0, available - total_weight);
        const uint64_t cap = plan.clock10s_v3_cap;
        // Scale back when behind schedule. From the first exact turn onward
        // the anchored reserve controls the budget, including pair proofs.
        plan.share_msec = n_empties <= 35 ? cap : std::min<uint64_t>(cap,
            std::max<uint64_t>(std::min<uint64_t>(cap, 250ULL), uint64_t(nominal * std::min(1.0, available / total_weight) + carry)));
#if EGAROUCID_BOOK_EXIT_SURPLUS_CAP
        // A late book exit leaves several turns of unused time. Recompute the
        // excess from the live clock each turn, including after a pass or an
        // early finish. Keep ordinary carry up to one probe budget unchanged.
        if (contest_book && n_empties >= 36 && n_empties <= 46 && carry > GGS3_BOOK_EXIT_PROBE_CAP_MSEC) {
            // Include the first exact turn (34 or 35). Smooth 36 too, so
            // the deferred time cannot all spill into one selective search.
            const int turns = (n_empties - 34) / 2 + 1;
            const uint64_t extra = std::max(GGS3_BOOK_EXIT_PROBE_CAP_MSEC, uint64_t(carry) / turns);
            plan.share_msec = std::min(plan.share_msec, uint64_t(nominal) + extra);
        }
#endif
        if (n_empties >= 37 && n_empties <= 46 && plan.share_msec >= nominal + 1000.0) {
            plan.surplus_probe_msec = plan.share_msec - uint64_t(nominal);
#if EGAROUCID_BOOK_EXIT_SURPLUS_CAP
            // Both stages share a single deadline. Keep the rest of this
            // turn's allocation available for the main search.
            if (contest_book) {
                plan.surplus_probe_msec = std::min(plan.surplus_probe_msec, GGS3_BOOK_EXIT_PROBE_CAP_MSEC);
            }
#endif
        }
        return plan;
    }
#endif
    const double distributable =
        (double)remaining_time_msec -
        TIME_MANAGEMENT_GGS_PLAN_LATE_RESERVE_MSEC -
        TIME_MANAGEMENT_GGS_PLAN_MOVE_OVERHEAD_MSEC * n_planned_moves;
    if (distributable <= 0.0 || total_weight <= 0.0) {
        return plan;
    }
    plan.share_msec = (uint64_t)(distributable * time_management_ggs_plan_weight(n_empties, initial_n_empties) / total_weight);
    return plan;
}

inline const char *time_management_ggs_phase_name(Time_management_ggs_phase phase) {
    switch (phase) {
        case Time_management_ggs_phase::opening: return "opening";
        case Time_management_ggs_phase::midgame: return "midgame";
        case Time_management_ggs_phase::early_endgame: return "early-endgame";
        case Time_management_ggs_phase::pre_complete: return "pre-complete";
        case Time_management_ggs_phase::late: return "late";
    }
    return "unknown";
}

// The opening keeps its own allocation below the share so that the ambiguity
// boost still decides how much of the share a position gets. Later planned
// phases search for the whole share.
inline uint64_t time_management_ggs_apply_plan(const Time_management_ggs_plan &plan, uint64_t time_limit, bool show_log) {
    if (plan.share_msec == 0ULL || plan.phase == Time_management_ggs_phase::late) {
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
        return time_management_ggs3_clock10s_v3_allocation(plan.clock10s_v3_empties, plan.clock10s_v3_clock, time_limit, plan.clock10s_v3_cap);
#else
        return time_limit;
#endif
    }
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    if (plan.clock10s_v3_empties <= 50) {
        if (show_log) std::cerr << "ggs plan " << time_management_ggs_phase_name(plan.phase)
            << " share " << plan.share_msec << " surplus_probe " << plan.surplus_probe_msec << std::endl;
        return plan.share_msec;
    }
#endif
    const uint64_t planned = plan.phase == Time_management_ggs_phase::opening ?
        std::min(time_limit, plan.share_msec) :
        std::max(time_limit, plan.share_msec);
    if (show_log) {
        std::cerr << "ggs plan " << time_management_ggs_phase_name(plan.phase)
                  << " share " << plan.share_msec
                  << " tl " << time_limit << " -> " << planned << std::endl;
    }
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    return time_management_ggs3_clock10s_v3_allocation(plan.clock10s_v3_empties, plan.clock10s_v3_clock, planned, plan.clock10s_v3_cap);
#else
    return planned;
#endif
}

// Upper bound of the whole move (probe and boosts included) that keeps the
// planned time of the later phases; 0 means no bound.
inline uint64_t time_management_ggs_plan_move_cap(const Time_management_ggs_plan &plan, uint64_t planned_time_limit) {
    if (plan.share_msec == 0ULL || plan.phase == Time_management_ggs_phase::late) {
        return 0ULL;
    }
    return std::max(planned_time_limit, plan.share_msec);
}

inline uint64_t time_management_ggs_ramped_endgame_force_time(
    uint64_t selected_time,
    uint64_t remaining_time_msec,
    double ramp_start_remaining_msec,
    double full_remaining_msec,
    double leave_msec,
    double max_force_time_msec
) {
    const double remaining = (double)remaining_time_msec;
    if (
        remaining <= ramp_start_remaining_msec ||
        remaining <= leave_msec ||
        full_remaining_msec <= ramp_start_remaining_msec
    ) {
        return selected_time;
    }
    const double ramp = std::clamp(
        (remaining - ramp_start_remaining_msec) /
            (full_remaining_msec - ramp_start_remaining_msec),
        0.0,
        1.0
    );
    const double available = remaining - leave_msec;
    const uint64_t ramped_force = (uint64_t)std::max(
        0.0,
        std::min(max_force_time_msec, available * ramp)
    );
    return std::max(selected_time, ramped_force);
}
#endif

// initial_n_empties: empty squares of the game's start position; the first own moves (at this count and one less)
// get the first-move shares in IS_GGS_TOURNAMENT builds. 50 = GGS s8r14; FlipSight passes each leg's start.
uint64_t calc_time_limit_ply(const Board board, uint64_t remaining_time_msec, bool show_log,
        int initial_n_empties = TIME_MANAGEMENT_INITIAL_N_EMPTIES, bool contest_book = false) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    if (pop_count_ull(board.get_legal()) <= 1) return 0;
#endif
    int n_empties = HW2 - board.n_discs();
    double remaining_moves = (double)(n_empties + 1) / 2.0;
    uint64_t remaining_time_msec_margin = remaining_time_msec;
    if (remaining_time_msec > TIME_MANAGEMENT_REMAINING_TIME_OFFSET * remaining_moves + TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE) {
        remaining_time_msec_margin -= TIME_MANAGEMENT_REMAINING_TIME_OFFSET * remaining_moves + TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE;
#if IS_GGS_TOURNAMENT
        // At or below the offset the whole clock is the margin, so subtracting
        // the full offset just above it made the margin collapse: at 28 empties
        // 4 s left gave a 0.27 s search but 5 s left gave 0.012 s. Keep the
        // margin at the offset until the subtraction catches up, so the limit
        // never shrinks when more time is left.
        remaining_time_msec_margin = std::max<uint64_t>(
            remaining_time_msec_margin,
            (uint64_t)(TIME_MANAGEMENT_REMAINING_TIME_OFFSET * remaining_moves + TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE)
        );
#endif
    } else {
        if (show_log) {
            std::cerr << "don't have enough time! remaining " << remaining_time_msec_margin << std::endl;
        }
    }

#if IS_GGS_TOURNAMENT
    const double ggs_time_scale = time_management_ggs_shortage_scale(remaining_time_msec, remaining_moves);
    const Time_management_ggs_plan ggs_plan = time_management_ggs_make_plan(n_empties, remaining_time_msec, initial_n_empties, contest_book);
#else
    (void)initial_n_empties;
#endif

#if IS_GGS_TOURNAMENT
    // First own moves around the start position (GGS s8r14: 50 empties; FlipSight: the leg's start). The second
    // player otherwise gets only a normal midgame slice for their first response.
    if (initial_n_empties > 0 && n_empties == initial_n_empties) {
        if (show_log) {
            std::cerr << "first move time limit" << std::endl;
        }
        return time_management_ggs_apply_plan(
            ggs_plan,
            time_management_ggs_cap_time_limit(remaining_time_msec_margin * TIME_MANAGEMENT_GGS_FIRST_MOVE_COE * ggs_time_scale, remaining_time_msec, remaining_moves),
            show_log
        );
    }
    if (initial_n_empties > 0 && n_empties == initial_n_empties - 1) {
        if (show_log) {
            std::cerr << "first reply move time limit" << std::endl;
        }
        return time_management_ggs_apply_plan(
            ggs_plan,
            time_management_ggs_cap_time_limit(remaining_time_msec_margin * TIME_MANAGEMENT_GGS_FIRST_REPLY_MOVE_COE * ggs_time_scale, remaining_time_msec, remaining_moves),
            show_log
        );
    }
#endif

    // try complete search
    // Nodes(depth) = a * exp(b * depth)
    constexpr double complete_const_a = 0.60; //2.1747;
    constexpr double complete_const_b = 0.75;
    constexpr double complete_nps = 7.0e8;
#if IS_GGS_TOURNAMENT
    double complete_depth_time = (double)remaining_time_msec_margin * TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_TIME_COE * ggs_time_scale;
    double complete_use_time = (double)remaining_time_msec_margin * TIME_MANAGEMENT_GGS_COMPLETE_USE_TIME_COE * ggs_time_scale;
    if (n_empties >= 32) {
        complete_depth_time = std::min(complete_depth_time, TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_CAP_32_OR_MORE);
        complete_use_time = std::min(complete_use_time, TIME_MANAGEMENT_GGS_COMPLETE_USE_CAP_32_OR_MORE);
    } else if (n_empties >= 30) {
        complete_depth_time = std::min(complete_depth_time, TIME_MANAGEMENT_GGS_COMPLETE_DEPTH_CAP_30_OR_MORE);
        complete_use_time = std::min(complete_use_time, TIME_MANAGEMENT_GGS_COMPLETE_USE_CAP_30_OR_MORE);
    }
#else
    double complete_use_time = (double)remaining_time_msec_margin * 0.9;
    double complete_depth_time = complete_use_time;
#endif
    double complete_search_depth = log(complete_depth_time / 1000.0 * complete_nps / complete_const_a) / complete_const_b;

    // try endgame search
    // Nodes(depth) = a * exp(b * depth)
    constexpr double endgame_const_a = 0.05; //1.8654;
    constexpr double endgame_const_b = 0.62;
    constexpr double endgame_nps = 3.5e8;
#if IS_GGS_TOURNAMENT
    double endgame_depth_time = (double)remaining_time_msec_margin * TIME_MANAGEMENT_GGS_ENDGAME_DEPTH_TIME_COE * ggs_time_scale;
    double endgame_use_time = (double)remaining_time_msec_margin * TIME_MANAGEMENT_GGS_ENDGAME_USE_TIME_COE * ggs_time_scale;
#else
    double endgame_use_time = (double)remaining_time_msec_margin * 0.15;
    double endgame_depth_time = endgame_use_time;
#endif
    double endgame_search_depth = log(endgame_depth_time / 1000.0 * endgame_nps / endgame_const_a) / endgame_const_b;

    if (show_log) {
        std::cerr << "complete search depth " << complete_search_depth << " endgame search depth " << endgame_search_depth << " n_empties " << n_empties << std::endl;
    }

    // midgame search time
#if IS_GGS_TOURNAMENT
    double phase_time_coe = TIME_MANAGEMENT_GGS_PHASE_TIME_COE_LATE;
    if (n_empties >= 45) {
        phase_time_coe = TIME_MANAGEMENT_GGS_PHASE_TIME_COE_45_OR_MORE;
    } else if (n_empties >= 34) {
        phase_time_coe = TIME_MANAGEMENT_GGS_PHASE_TIME_COE_34_OR_MORE;
    } else if (n_empties >= 22) {
        phase_time_coe = TIME_MANAGEMENT_GGS_PHASE_TIME_COE_22_OR_MORE;
    }
    double remaining_moves_proc = std::max(3.0, remaining_moves + TIME_MANAGEMENT_GGS_REMAINING_MOVES_EXTRA);
    uint64_t midgame_use_time = std::max<uint64_t>(1ULL, (uint64_t)(phase_time_coe * remaining_time_msec_margin / remaining_moves_proc * ggs_time_scale));
#else
    double remaining_moves_proc = 0;
    if (remaining_time_msec_margin < remaining_time_msec) {
        if (remaining_moves >= 30 / 2) { // 30 or more
            remaining_moves_proc += (remaining_moves - (30 / 2)) * TIME_MANAGEMENT_N_MOVES_COE_30_OR_MORE;
        }
        if (remaining_moves >= 40 / 2) { // 40 or more
            remaining_moves_proc += (remaining_moves - (40 / 2)) * TIME_MANAGEMENT_N_MOVES_COE_40_OR_MORE_ADDITIONAL;
        }
    } else {
        remaining_moves_proc += (remaining_moves - (26 / 2)) * TIME_MANAGEMENT_N_MOVES_COE_30_OR_MORE_NOTIME;
    }
    remaining_moves_proc = std::max(2.0, remaining_moves_proc); // at least 2 moves
    uint64_t midgame_use_time = std::max<uint64_t>(1ULL, (uint64_t)(remaining_time_msec_margin / remaining_moves_proc));
#endif

    uint64_t selected_time;
    if (n_empties <= complete_search_depth) {
        if (show_log) {
            std::cerr << "try complete search tl max(" << complete_use_time << ", " << midgame_use_time << ")" << std::endl;
        }
        selected_time = std::max((uint64_t)complete_use_time, midgame_use_time);
    } else if (n_empties <= endgame_search_depth) {
        if (show_log) {
            std::cerr << "try endgame search tl max(" << endgame_use_time << ", " << midgame_use_time << ")" << std::endl;
        }
        selected_time = std::max((uint64_t)endgame_use_time, midgame_use_time);
    } else {
        selected_time = midgame_use_time;
    }
#if IS_GGS_TOURNAMENT
    // The phase plan sizes the 36-29 moves itself, so the endgame ramps are
    // only used without it.
    uint64_t endgame_forced_time = 0ULL;
    if (
        !TIME_MANAGEMENT_GGS_PLAN_ENABLED &&
        TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MIN_N_EMPTY <= n_empties &&
        n_empties <= TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MAX_N_EMPTY &&
        n_empties <= endgame_search_depth &&
        (double)remaining_time_msec > TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_RAMP_START_REMAINING
    ) {
        endgame_forced_time = time_management_ggs_ramped_endgame_force_time(
            selected_time,
            remaining_time_msec,
            TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_RAMP_START_REMAINING,
            TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_FULL_REMAINING,
            TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_LEAVE_MSEC,
            TIME_MANAGEMENT_GGS_EARLY_ENDGAME_FORCE_MAX_TIME
        );
        if (endgame_forced_time > selected_time) {
            if (show_log) {
                std::cerr << "ggs early endgame ramp tl " << selected_time << " -> " << endgame_forced_time
                          << " remaining " << remaining_time_msec << std::endl;
            }
            selected_time = endgame_forced_time;
        } else {
            endgame_forced_time = 0ULL;
        }
    }
    if (
        !TIME_MANAGEMENT_GGS_PLAN_ENABLED &&
        TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MIN_N_EMPTY <= n_empties &&
        n_empties <= TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MAX_N_EMPTY &&
        n_empties <= endgame_search_depth &&
        (double)remaining_time_msec > TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_RAMP_START_REMAINING
    ) {
        endgame_forced_time = time_management_ggs_ramped_endgame_force_time(
            selected_time,
            remaining_time_msec,
            TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_RAMP_START_REMAINING,
            TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_FULL_REMAINING,
            TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_LEAVE_MSEC,
            TIME_MANAGEMENT_GGS_LATE_ENDGAME_FORCE_MAX_TIME
        );
        if (endgame_forced_time > selected_time) {
            if (show_log) {
                std::cerr << "ggs late endgame ramp tl " << selected_time << " -> " << endgame_forced_time
                          << " remaining " << remaining_time_msec << std::endl;
            }
            selected_time = endgame_forced_time;
        } else {
            endgame_forced_time = 0ULL;
        }
    }
    const uint64_t capped_time = time_management_ggs_cap_time_limit(selected_time, remaining_time_msec, remaining_moves);
    if (endgame_forced_time > capped_time) {
        if (show_log) {
            std::cerr << "ggs endgame force bypass cap " << capped_time << " -> " << endgame_forced_time << std::endl;
        }
        return endgame_forced_time;
    }
    if (show_log && (ggs_time_scale < 0.999 || capped_time < selected_time)) {
        std::cerr << "ggs time adjust scale " << ggs_time_scale << " capped " << capped_time << " from " << selected_time << std::endl;
    }
    return time_management_ggs_apply_plan(ggs_plan, capped_time, show_log);
#else
    return selected_time;
#endif
}

uint64_t calc_time_limit_ply_MCTS(const Board board, uint64_t remaining_time_msec, bool show_log) {
    int n_empties = HW2 - board.n_discs();
    double remaining_moves = (double)(n_empties + 1) / 2.0;
    uint64_t remaining_time_msec_margin = remaining_time_msec;
    if (remaining_time_msec > TIME_MANAGEMENT_REMAINING_TIME_OFFSET * remaining_moves + TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE) {
        remaining_time_msec_margin -= TIME_MANAGEMENT_REMAINING_TIME_OFFSET * remaining_moves + TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE;
    } else {
        if (show_log) {
            std::cerr << "don't have enough time! remaining " << remaining_time_msec_margin << std::endl;
        }
    }

// #if IS_GGS_TOURNAMENT
//     // first move
//     if (n_empties == TIME_MANAGEMENT_INITIAL_N_EMPTIES || n_empties == TIME_MANAGEMENT_INITIAL_N_EMPTIES - 1) {
//         if (show_log) {
//             std::cerr << "first move time limit" << std::endl;
//         }
//         return remaining_time_msec_margin * 0.4;
//     }
// #endif

    // try complete search
    // Nodes(depth) = a * exp(b * depth)
    constexpr double complete_const_a = 0.60; //2.1747;
    constexpr double complete_const_b = 0.75;
    constexpr double complete_nps = 7.0e8;
    double complete_use_time = (double)remaining_time_msec_margin * 0.9;
    double complete_search_depth = log(complete_use_time / 1000.0 * complete_nps / complete_const_a) / complete_const_b;

    // try endgame search
    // Nodes(depth) = a * exp(b * depth)
    constexpr double endgame_const_a = 0.05; //1.8654;
    constexpr double endgame_const_b = 0.62;
    constexpr double endgame_nps = 3.5e8;
    double endgame_use_time = (double)remaining_time_msec_margin * 0.15;
    double endgame_search_depth = log(endgame_use_time / 1000.0 * endgame_nps / endgame_const_a) / endgame_const_b;

    if (show_log) {
        std::cerr << "complete search depth " << complete_search_depth << " endgame search depth " << endgame_search_depth << " n_empties " << n_empties << std::endl;
    }

    // midgame search time
    double remaining_moves_proc = 0;
    if (remaining_moves > 30 / 2) {
        remaining_moves_proc += remaining_moves - 30 / 2;
    }
    remaining_moves_proc = std::max(2.0, remaining_moves_proc); // at least 2 moves
    double coe = 1.0;
    if (n_empties >= 35) {
        coe += 1.5 * (double)(n_empties - 35) / (60.0 - 35.0);
    }
    std::cerr << "n_empties " << n_empties << " coe " << coe << std::endl;
    uint64_t midgame_use_time = std::max<uint64_t>(1ULL, (uint64_t)(coe * remaining_time_msec_margin / remaining_moves_proc));

    if (n_empties <= complete_search_depth) {
        if (show_log) {
            std::cerr << "try complete search tl max(" << complete_use_time << ", " << midgame_use_time << ")" << std::endl;
        }
        return std::max((uint64_t)complete_use_time, midgame_use_time);
    }
    if (n_empties <= endgame_search_depth) {
        if (show_log) {
            std::cerr << "try endgame search tl max(" << endgame_use_time << ", " << midgame_use_time << ")" << std::endl;
        }
        return std::max((uint64_t)endgame_use_time, midgame_use_time);
    }
    return midgame_use_time;
}

uint64_t request_more_time(Board board, uint64_t remaining_time_msec, uint64_t time_limit, bool show_log) {
    int n_empties = HW2 - board.n_discs();
    double remaining_moves = (double)(n_empties + 1) / 2.0;
    uint64_t remaining_time_msec_margin = remaining_time_msec;
    if (remaining_time_msec > TIME_MANAGEMENT_REMAINING_TIME_OFFSET * remaining_moves + TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE) {
        remaining_time_msec_margin -= TIME_MANAGEMENT_REMAINING_TIME_OFFSET * remaining_moves + TIME_MANAGEMENT_REMAINING_TIME_OFFSET_BASE;
    } else {
        remaining_time_msec_margin = 1;
    }
    if (show_log) {
        std::cerr << "requesting more time remaining " << remaining_time_msec << " remaining_margin " << remaining_time_msec_margin << " tl before " << time_limit << std::endl;
    }
    if (remaining_time_msec_margin > time_limit && remaining_time_msec_margin > 40000ULL) {
        // int remaining_moves_proc = std::max(2, (int)round((remaining_moves - TIME_MANAGEMENT_REMAINING_MOVES_OFFSET) * TIME_MANAGEMENT_N_MOVES_COE_ADDITIONAL_TIME)); // at least 2 moves
        int remaining_moves_proc = 0;
        if (remaining_moves >= 30 / 2) { // 30 or more
            remaining_moves_proc += std::round((remaining_moves - (30 / 2)) * TIME_MANAGEMENT_N_MOVES_COE_30_OR_MORE);
        }
        if (remaining_moves >= 40 / 2) { // 40 or more
            remaining_moves_proc += std::round((remaining_moves - (40 / 2)) * TIME_MANAGEMENT_N_MOVES_COE_40_OR_MORE_ADDITIONAL);
        }
        remaining_moves_proc = std::max(2, remaining_moves_proc); // at least 2 moves
        double coe = TIME_MANAGEMENT_ADDITIONAL_TIME_COE_BASE;
        if (remaining_moves >= 40 / 2) { // 40 or more
            coe += TIME_MANAGEMENT_ADDITIONAL_TIME_COE_ADD * (double)(remaining_moves - (40.0 / 2.0)) / (60.0 / 2.0 - 40.0 / 2.0);
        }
        if (show_log) {
            std::cerr << "time request coe " << coe << std::endl;
        }
        uint64_t additional_time = (remaining_time_msec_margin - time_limit) / remaining_moves_proc * coe;
        additional_time = std::min(additional_time, remaining_time_msec_margin / 2);
        if (show_log) {
            std::cerr << "additional time " << additional_time << std::endl;
        }
        time_limit += additional_time;
    }
    if (show_log) {
        std::cerr << "more time requested: new time limit " << time_limit << std::endl;
    }
    return time_limit;
}


void selfplay(Board board, int level) {
    Search_result result;
    Flip flip;
    while (board.check_pass()) {
        result = ai(board, level, true, 0, false, false);
        calc_flip(&flip, &board, result.policy);
        board.move_board(&flip);
    }
}


void time_management_selfplay(Board board, bool show_log, uint64_t use_legal, uint64_t time_limit) {
    uint64_t start_time = tim();
    if (show_log) {
        std::cerr << "self play time " << time_limit << " ms" << std::endl;
    }
    std::vector<Flip> move_list(pop_count_ull(use_legal));
    int idx = 0;
    for (uint_fast8_t cell = first_bit(&use_legal); use_legal; cell = next_bit(&use_legal)) {
        calc_flip(&move_list[idx], &board, cell);
        ++idx;
    }
    int select_idx = 0;
    uint64_t count = 0;
    while (tim() - start_time < time_limit) {
        board.move_board(&move_list[select_idx]);
            selfplay(board, 11);
        board.undo_board(&move_list[select_idx]);
        ++count;
        ++select_idx;
        select_idx %= move_list.size();
    }
    if (show_log) {
        std::cerr << "self play count " << count << std::endl;
    }
}
