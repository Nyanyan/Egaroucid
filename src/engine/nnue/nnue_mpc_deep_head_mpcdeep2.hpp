// Generated 2026-11-08 by reports/20261106_4_mpcdeep_calibrate.py.
// Labels as of 2026-11-08 18:00: 4,398 of the 4,400 boards (2 boards with 38 empties were still running). Default since 2026-11-09 (setting.hpp).
// Training rows by group: {"mid_static": 0, "mid_shallow": 0, "end_static": 4200, "end_shallow": 4200}
// Calibration rows D>=31: 1800; validation rows D>=31: 386; test boards excluded.
#pragma once
namespace nnue_mpc_deep {
constexpr double MU[5] = {1.3002896308898926, -2.640692949295044, 0.1505521684885025, 0.009428403340280056, 0.4656469523906708};
constexpr double LOG_SIGMA[7] = {0.6160024404525757, 0.1615583449602127, -1.1772384643554688, -0.24582412838935852, 0.44662994146347046, -0.00834276620298624, 0.03211917355656624};
constexpr double S_MAX = 16.0;
constexpr double GAP_MAX = 24.0;
constexpr double Z[N_SELECTIVITY_LEVEL] = {1.2641585905224426, 1.6431732154507293, 1.9188826667358505, 2.195795947740198, 2.3346599864940565, 2.73360714826861, 2.73360714826861 * (3.8906 / 3.2905), 9.99};
}
static_assert(nnue_mpc_net::UHEAD_HASH == 17145870872551116568ULL, "Deep MPC uncertainty head mismatch");
