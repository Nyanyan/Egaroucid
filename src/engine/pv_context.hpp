// Observational searches own their Search and cannot register into the live TT.
#pragma once
#include "setting.hpp"
#ifdef EGAROUCID_PV_FEATURES
struct Pv_last4_trace {
    struct Child { int pos, value, relation; uint64_t nodes; } children[4];
    int count = 0;
    void add(int pos, int value, uint64_t nodes, int alpha, int beta) {
        if (count < 4) children[count++] = {pos,value,value <= alpha ? -1 : value >= beta ? 1 : 0,nodes};
    }
};
#define PV_LAST4_PARAM , Pv_last4_trace *pv_last4_trace = nullptr
#define PV_LAST4_START() const uint64_t pv_last4_start = search->n_nodes; const int pv_last4_beta = beta
#define PV_LAST4_CHILD(p,v) if (pv_last4_trace && pol == 1) pv_last4_trace->add(p,-(v),search->n_nodes-pv_last4_start,-pv_last4_beta,-alpha)
#else
#define PV_LAST4_PARAM
#define PV_LAST4_START()
#define PV_LAST4_CHILD(p,v)
#endif
#if EGAROUCID_PV_MO_SHALLOW || defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
inline thread_local bool pv_auxiliary_active = false;
struct Pv_auxiliary_scope {
    const bool previous = pv_auxiliary_active;
    Pv_auxiliary_scope() { pv_auxiliary_active = true; }
    ~Pv_auxiliary_scope() { pv_auxiliary_active = previous; }
};
#endif
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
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
