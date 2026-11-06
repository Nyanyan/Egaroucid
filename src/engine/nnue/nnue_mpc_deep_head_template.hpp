// Interface example only: PLACEHOLDER VALUES, NOT A TRAINED MODEL.
// Select explicitly with EGAROUCID_NNUE_MPC_DEEP_HEADER; never included by default.
#pragma once
namespace nnue_mpc_deep {
constexpr double MU[5] = {0, 0, 0, 0, 0};
constexpr double LOG_SIGMA[7] = {1, 0, 0, 0, 0, 0, 0};
constexpr double S_MAX = 16;
constexpr double GAP_MAX = 24;
// MPC levels 74, 88, 93, 98, 99, 99.9, 100 (last entry unused).
constexpr double Z[7] = {1.13, 1.55, 1.81, 2.32, 2.57, 3.29, 9.99};
}
