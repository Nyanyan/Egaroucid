// Generated for the r3 candidate; all deep MPC coefficients are newly fitted.
// Fixed baseline exact/p999 reference scores; candidate static/shallow values and u.
#pragma once
namespace nnue_mpc_deep {
constexpr double MU[5] = {1.2736718654632568, -2.7072861194610596, 0.13110007345676422, 0.026068247854709625, 0.4631035625934601};
constexpr double LOG_SIGMA[7] = {0.4699365198612213, 0.060080286115407944, -1.2796528339385986, -0.42580968141555786, 0.6733589172363281, -0.03113512694835663, 0.05514124408364296};
constexpr double S_MAX = 16.0;
constexpr double GAP_MAX = 24.0;
constexpr double Z[N_SELECTIVITY_LEVEL] = {1.2640799798270175, 1.7030169464136715, 1.9623109186242638, 2.2616769339176344, 2.3234127653668457, 2.4104854407773275, 2.4104854408 * (3.8906 / 3.2905), 9.99};
}
static_assert(nnue_mpc_net::UHEAD_HASH == 6599657628356450967ULL, "Deep MPC uncertainty head mismatch");
