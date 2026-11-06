// Observational searches own their Search and cannot register into the live TT.
#pragma once
#include "setting.hpp"
#if EGAROUCID_PV_MO_SHALLOW || defined(EGAROUCID_PV_STATS)
inline thread_local bool pv_auxiliary_active = false;
struct Pv_auxiliary_scope {
    const bool previous = pv_auxiliary_active;
    Pv_auxiliary_scope() { pv_auxiliary_active = true; }
    ~Pv_auxiliary_scope() { pv_auxiliary_active = previous; }
};
#endif
#ifdef EGAROUCID_PV_STATS
inline thread_local bool pv_diagnostic_active = false;
struct Pv_diagnostic_scope {
    const bool previous = pv_diagnostic_active;
    Pv_diagnostic_scope() { pv_diagnostic_active = true; }
    ~Pv_diagnostic_scope() { pv_diagnostic_active = previous; }
};
#define PV_DIAGNOSTIC_READ_ONLY() if (pv_diagnostic_active) return
#else
#define PV_DIAGNOSTIC_READ_ONLY()
#endif
