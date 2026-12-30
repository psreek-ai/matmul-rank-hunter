#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// ============================================================================
// Matmul Rank Hunter — 4-Core C++17 OpenMP Fast Matrix Multiplication Engine
//
// Convention for <m, n, p> matrix multiplication C = A * B:
//   A is m x n (flattened row-major: a = i * n + j, N_A = m * n)
//   B is n x p (flattened row-major: b = j * p + k, N_B = n * p)
//   C is m x p (flattened row-major: c = i * p + k, N_C = m * p)
//
// A rank-R bilinear scheme {(u_r, v_r, w_r)}_{r=0}^{R-1} satisfies:
//   sum_{r=0}^{R-1} u_{r,a} * v_{r,b} * w_{r,c} = T_{a,b,c}
// where T_{i*n+j, j*p+k, i*p+k} = 1 and 0 elsewhere.
//
// Evaluation:
//   M_r = (sum_a u_{r,a} A_a) * (sum_b v_{r,b} B_b)
//   C_c = sum_r w_{r,c} M_r
// ============================================================================

struct MatmulDims {
    int m, n, p;
    int na() const { return m * n; }
    int nb() const { return n * p; }
    int nc() const { return m * p; }
    int schoolbook_rank() const { return m * n * p; }
    std::string label() const {
        return "<" + std::to_string(m) + "," + std::to_string(n) + "," + std::to_string(p) + ">";
    }
};

// Build dense target tensor T[a * nb * nc + b * nc + c]
static std::vector<int> build_target_tensor(const MatmulDims& d) {
    int na = d.na(), nb = d.nb(), nc = d.nc();
    std::vector<int> T(na * nb * nc, 0);
    for (int i = 0; i < d.m; ++i) {
        for (int j = 0; j < d.n; ++j) {
            for (int k = 0; k < d.p; ++k) {
                int a = i * d.n + j;
                int b = j * d.p + k;
                int c = i * d.p + k;
                T[(a * nb + b) * nc + c] = 1;
            }
        }
    }
    return T;
}

// ============================================================================
// Exact Integer Scheme over Z (characteristic 0)
// ============================================================================
struct ZTerm {
    std::array<int8_t, 9> u{};
    std::array<int8_t, 9> v{};
    std::array<int8_t, 9> w{};
};

struct ZScheme {
    MatmulDims dims;
    std::vector<ZTerm> terms;

    int rank() const { return static_cast<int>(terms.size()); }

    static ZScheme schoolbook(const MatmulDims& d) {
        ZScheme s;
        s.dims = d;
        for (int i = 0; i < d.m; ++i) {
            for (int j = 0; j < d.n; ++j) {
                for (int k = 0; k < d.p; ++k) {
                    ZTerm t{};
                    t.u[i * d.n + j] = 1;
                    t.v[j * d.p + k] = 1;
                    t.w[i * d.p + k] = 1;
                    s.terms.push_back(t);
                }
            }
        }
        return s;
    }

    int max_abs_coeff() const {
        int mx = 0;
        for (const auto& t : terms) {
            for (int i = 0; i < dims.na(); ++i) mx = std::max(mx, std::abs((int)t.u[i]));
            for (int i = 0; i < dims.nb(); ++i) mx = std::max(mx, std::abs((int)t.v[i]));
            for (int i = 0; i < dims.nc(); ++i) mx = std::max(mx, std::abs((int)t.w[i]));
        }
        return mx;
    }

    int total_nnz() const {
        int cnt = 0;
        for (const auto& t : terms) {
            for (int i = 0; i < dims.na(); ++i) cnt += (t.u[i] != 0);
            for (int i = 0; i < dims.nb(); ++i) cnt += (t.v[i] != 0);
            for (int i = 0; i < dims.nc(); ++i) cnt += (t.w[i] != 0);
        }
        return cnt;
    }

    int naive_additions() const {
        int adds = 0;
        int na = dims.na(), nb = dims.nb(), nc = dims.nc();
        for (const auto& t : terms) {
            int nu = 0, nv = 0;
            for (int i = 0; i < na; ++i) nu += (t.u[i] != 0);
            for (int i = 0; i < nb; ++i) nv += (t.v[i] != 0);
            if (nu > 1) adds += (nu - 1);
            if (nv > 1) adds += (nv - 1);
        }
        for (int c = 0; c < nc; ++c) {
            int nw = 0;
            for (const auto& t : terms) nw += (t.w[c] != 0);
            if (nw > 1) adds += (nw - 1);
        }
        return adds;
    }
};

static bool vec_is_zero(const std::array<int8_t, 9>& a, int len) {
    for (int i = 0; i < len; ++i) if (a[i] != 0) return false;
    return true;
}

// Returns +1 if a == b, -1 if a == -b, 0 otherwise
static int vec_rel(const std::array<int8_t, 9>& a, const std::array<int8_t, 9>& b, int len) {
    bool eq = true, neg = true;
    for (int i = 0; i < len; ++i) {
        if (a[i] != b[i]) eq = false;
        if (a[i] != -b[i]) neg = false;
        if (!eq && !neg) return 0;
    }
    if (eq) return 1;
    if (neg) return -1;
    return 0;
}

static void canonicalize_term(ZTerm& t, const MatmulDims& d) {
    for (int i = 0; i < d.na(); ++i) {
        if (t.u[i] != 0) {
            if (t.u[i] < 0) {
                for (int j = 0; j < d.na(); ++j) t.u[j] = -t.u[j];
                for (int j = 0; j < d.nc(); ++j) t.w[j] = -t.w[j];
            }
            break;
        }
    }
    for (int i = 0; i < d.nb(); ++i) {
        if (t.v[i] != 0) {
            if (t.v[i] < 0) {
                for (int j = 0; j < d.nb(); ++j) t.v[j] = -t.v[j];
                for (int j = 0; j < d.nc(); ++j) t.w[j] = -t.w[j];
            }
            break;
        }
    }
}

// Exact tensor verification over Z: returns number of matching entries and total entries
static std::pair<int, int> verify_z_tensor(const ZScheme& s) {
    int na = s.dims.na(), nb = s.dims.nb(), nc = s.dims.nc();
    auto T = build_target_tensor(s.dims);
    int total = na * nb * nc;
    int ok = 0;
    for (int a = 0; a < na; ++a) {
        for (int b = 0; b < nb; ++b) {
            for (int c = 0; c < nc; ++c) {
                int64_t val = 0;
                for (const auto& t : s.terms) {
                    val += static_cast<int64_t>(t.u[a]) * t.v[b] * t.w[c];
                }
                if (val == T[(a * nb + b) * nc + c]) ++ok;
            }
        }
    }
    return {ok, total};
}

// Exact random integer matrix multiplication test over Z
static int verify_z_random_matmuls(const ZScheme& s, int num_tests = 1000, uint64_t seed = 2026) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> dist(-1000, 1000);
    int m = s.dims.m, n = s.dims.n, p = s.dims.p;
    int na = s.dims.na(), nb = s.dims.nb(), nc = s.dims.nc();
    int errors = 0;
    std::vector<int64_t> A(na), B(nb), C_ref(nc), C_scheme(nc);
    for (int test = 0; test < num_tests; ++test) {
        for (int i = 0; i < na; ++i) A[i] = dist(rng);
        for (int i = 0; i < nb; ++i) B[i] = dist(rng);
        std::fill(C_ref.begin(), C_ref.end(), 0);
        std::fill(C_scheme.begin(), C_scheme.end(), 0);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < p; ++k)
                    C_ref[i * p + k] += A[i * n + j] * B[j * p + k];
        for (const auto& t : s.terms) {
            int64_t lhs = 0, rhs = 0;
            for (int a = 0; a < na; ++a) lhs += t.u[a] * A[a];
            for (int b = 0; b < nb; ++b) rhs += t.v[b] * B[b];
            int64_t prod = lhs * rhs;
            for (int c = 0; c < nc; ++c) C_scheme[c] += t.w[c] * prod;
        }
        for (int c = 0; c < nc; ++c) {
            if (C_ref[c] != C_scheme[c]) {
                ++errors;
                break;
            }
        }
    }
    return errors;
}

// ============================================================================
// Greedy Common Subexpression Elimination (CSE) + Exact Verification
// ============================================================================
struct CSEResult {
    int naive_adds = 0;
    int cse_adds = 0;
    int u_naive = 0, v_naive = 0, w_naive = 0;
    int u_cse = 0, v_cse = 0, w_cse = 0;
    bool verified = false;
};

struct LinearSLP {
    int num_inputs = 0;
    int num_outputs = 0;
    // Each intermediate variable k >= num_inputs is: var[i] + sign * var[j]
    struct Step { int i, j, sign; };
    std::vector<Step> steps;
    // Final reduced matrix over (num_inputs + steps.size()) variables
    std::vector<std::vector<int>> mat;

    int total_additions() const {
        int adds = static_cast<int>(steps.size());
        for (const auto& row : mat) {
            int nnz = 0;
            for (int x : row) nnz += (x != 0);
            if (nnz > 1) adds += (nnz - 1);
        }
        return adds;
    }

    std::vector<int64_t> eval(const std::vector<int64_t>& in) const {
        std::vector<int64_t> vars(num_inputs + steps.size(), 0);
        for (int i = 0; i < num_inputs; ++i) vars[i] = in[i];
        for (size_t s = 0; s < steps.size(); ++s) {
            vars[num_inputs + s] = vars[steps[s].i] + steps[s].sign * vars[steps[s].j];
        }
        std::vector<int64_t> out(num_outputs, 0);
        for (int r = 0; r < num_outputs; ++r) {
            int64_t acc = 0;
            for (size_t c = 0; c < vars.size(); ++c) {
                if (mat[r][c] != 0) acc += mat[r][c] * vars[c];
            }
            out[r] = acc;
        }
        return out;
    }
};

static LinearSLP greedy_cse(const std::vector<std::vector<int>>& orig_mat) {
    LinearSLP slp;
    slp.num_outputs = static_cast<int>(orig_mat.size());
    slp.num_inputs = orig_mat.empty() ? 0 : static_cast<int>(orig_mat[0].size());
    slp.mat = orig_mat;

    while (true) {
        int num_vars = static_cast<int>(slp.mat[0].size());
        int best_count = 1;
        int best_i = -1, best_j = -1, best_sign = 0;

        for (int i = 0; i < num_vars; ++i) {
            for (int j = i + 1; j < num_vars; ++j) {
                int cnt_pos = 0, cnt_neg = 0;
                for (int r = 0; r < slp.num_outputs; ++r) {
                    int a = slp.mat[r][i];
                    int b = slp.mat[r][j];
                    if (a == 0 || b == 0) continue;
                    if ((a == 1 && b == 1) || (a == -1 && b == -1)) ++cnt_pos;
                    else if ((a == 1 && b == -1) || (a == -1 && b == 1)) ++cnt_neg;
                }
                if (cnt_pos > best_count) {
                    best_count = cnt_pos;
                    best_i = i; best_j = j; best_sign = 1;
                }
                if (cnt_neg > best_count) {
                    best_count = cnt_neg;
                    best_i = i; best_j = j; best_sign = -1;
                }
            }
        }

        if (best_count < 2) break;

        slp.steps.push_back({best_i, best_j, best_sign});
        for (int r = 0; r < slp.num_outputs; ++r) {
            int a = slp.mat[r][best_i];
            int b = slp.mat[r][best_j];
            if (a != 0 && b == best_sign * a && std::abs(a) == 1) {
                slp.mat[r].push_back(a);
                slp.mat[r][best_i] = 0;
                slp.mat[r][best_j] = 0;
            } else {
                slp.mat[r].push_back(0);
            }
        }
    }
    return slp;
}

static CSEResult run_cse_and_verify(const ZScheme& s) {
    int R = s.rank();
    int na = s.dims.na(), nb = s.dims.nb(), nc = s.dims.nc();
    std::vector<std::vector<int>> U(R, std::vector<int>(na, 0));
    std::vector<std::vector<int>> V(R, std::vector<int>(nb, 0));
    std::vector<std::vector<int>> WT(nc, std::vector<int>(R, 0));

    for (int r = 0; r < R; ++r) {
        for (int a = 0; a < na; ++a) U[r][a] = s.terms[r].u[a];
        for (int b = 0; b < nb; ++b) V[r][b] = s.terms[r].v[b];
        for (int c = 0; c < nc; ++c) WT[c][r] = s.terms[r].w[c];
    }

    auto count_naive = [](const std::vector<std::vector<int>>& M) {
        int adds = 0;
        for (const auto& row : M) {
            int nnz = 0;
            for (int x : row) nnz += (x != 0);
            if (nnz > 1) adds += (nnz - 1);
        }
        return adds;
    };

    CSEResult res;
    res.u_naive = count_naive(U);
    res.v_naive = count_naive(V);
    res.w_naive = count_naive(WT);
    res.naive_adds = res.u_naive + res.v_naive + res.w_naive;

    LinearSLP slp_u = greedy_cse(U);
    LinearSLP slp_v = greedy_cse(V);
    LinearSLP slp_w = greedy_cse(WT);

    res.u_cse = slp_u.total_additions();
    res.v_cse = slp_v.total_additions();
    res.w_cse = slp_w.total_additions();
    res.cse_adds = res.u_cse + res.v_cse + res.w_cse;

    // Verify CSE SLP against exact schoolbook matmul on 200 random integer matrices
    std::mt19937_64 rng(77777);
    std::uniform_int_distribution<int64_t> dist(-500, 500);
    res.verified = true;
    for (int t = 0; t < 200; ++t) {
        std::vector<int64_t> A(na), B(nb);
        for (int i = 0; i < na; ++i) A[i] = dist(rng);
        for (int i = 0; i < nb; ++i) B[i] = dist(rng);
        auto Au = slp_u.eval(A);
        auto Bv = slp_v.eval(B);
        std::vector<int64_t> M(R);
        for (int r = 0; r < R; ++r) M[r] = Au[r] * Bv[r];
        auto C_cse = slp_w.eval(M);
        for (int i = 0; i < s.dims.m; ++i) {
            for (int k = 0; k < s.dims.p; ++k) {
                int64_t ref = 0;
                for (int j = 0; j < s.dims.n; ++j) ref += A[i * s.dims.n + j] * B[j * s.dims.p + k];
                if (C_cse[i * s.dims.p + k] != ref) {
                    res.verified = false;
                    return res;
                }
            }
        }
    }
    return res;
}

// ============================================================================
// Engine 1: Blind Continuous-to-Exact Discovery of Strassen <2,2,2; 7>
// Uses Proximal Alternating Least Squares (ALS) with Ternary Penalty
//   min 0.5 ||T - sum u_r x v_r x w_r||_F^2 + (mu/2) ||X - snap(X)||_F^2
// ============================================================================
struct Engine1Result {
    bool found = false;
    ZScheme scheme;
    int winning_restart = -1;
    int total_restarts_run = 0;
    int iterations = 0;
    double initial_loss = 0.0;
    double final_continuous_loss = 0.0;
    double elapsed_ms = 0.0;
    int exact_entries_matched = 0;
    int total_entries = 64;
    int random_matmul_errors = 0;
    std::vector<std::pair<int, double>> loss_trace;
};

static bool solve_7x7(double A[7][7], double B[7][4], double X[7][4]) {
    double M[7][11];
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) M[i][j] = A[i][j];
        for (int j = 0; j < 4; ++j) M[i][7 + j] = B[i][j];
    }
    for (int col = 0; col < 7; ++col) {
        int piv = col;
        double mx = std::abs(M[col][col]);
        for (int r = col + 1; r < 7; ++r) {
            if (std::abs(M[r][col]) > mx) {
                mx = std::abs(M[r][col]);
                piv = r;
            }
        }
        if (mx < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 11; ++c) std::swap(M[col][c], M[piv][c]);
        }
        double inv = 1.0 / M[col][col];
        for (int c = col; c < 11; ++c) M[col][c] *= inv;
        for (int r = 0; r < 7; ++r) {
            if (r == col) continue;
            double f = M[r][col];
            for (int c = col; c < 11; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 4; ++j)
            X[i][j] = M[i][7 + j];
    return true;
}

static inline double snap_ternary(double x) {
    if (x > 0.5) return 1.0;
    if (x < -0.5) return -1.0;
    return 0.0;
}

static Engine1Result run_engine1_strassen_blind_als(int max_restarts = 2000) {
    auto t0 = std::chrono::steady_clock::now();
    MatmulDims dims{2, 2, 2};
    auto T = build_target_tensor(dims);

    std::atomic<bool> found{false};
    std::atomic<int> restarts_done{0};
    std::mutex mtx;
    Engine1Result best;
    best.scheme.dims = dims;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int restart = 0; restart < max_restarts; ++restart) {
        if (found.load(std::memory_order_relaxed)) continue;
        restarts_done.fetch_add(1, std::memory_order_relaxed);

        std::mt19937_64 rng(100003ULL + static_cast<uint64_t>(restart) * 999983ULL);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);

        double U[7][4], V[7][4], W[7][4];
        for (int r = 0; r < 7; ++r)
            for (int i = 0; i < 4; ++i) {
                U[r][i] = dist(rng);
                V[r][i] = dist(rng);
                W[r][i] = dist(rng);
            }

        auto calc_loss = [&]() {
            double loss = 0.0;
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    for (int c = 0; c < 4; ++c) {
                        double val = 0.0;
                        for (int r = 0; r < 7; ++r) val += U[r][a] * V[r][b] * W[r][c];
                        double diff = val - T[(a * 4 + b) * 4 + c];
                        loss += diff * diff;
                    }
            return loss;
        };

        double init_loss = calc_loss();
        std::vector<std::pair<int, double>> trace;
        trace.push_back({0, init_loss});

        const int max_iters = 400;
        for (int iter = 1; iter <= max_iters; ++iter) {
            if (found.load(std::memory_order_relaxed)) break;

            // Smooth annealing of ternary proximity penalty mu
            double progress = static_cast<double>(iter) / max_iters;
            double mu = 0.02 + 0.65 * progress * progress;
            double ridge = 1e-6;

            // Update U: ( (V^T V) * (W^T W) + (mu + ridge) I ) U = M_u + mu * snap(U)
            {
                double G[7][7], RHS[7][4], X[7][4];
                for (int r = 0; r < 7; ++r) {
                    for (int s = 0; s < 7; ++s) {
                        double gv = 0, gw = 0;
                        for (int i = 0; i < 4; ++i) {
                            gv += V[r][i] * V[s][i];
                            gw += W[r][i] * W[s][i];
                        }
                        G[r][s] = gv * gw + (r == s ? (mu + ridge) : 0.0);
                    }
                    for (int a = 0; a < 4; ++a) {
                        double acc = mu * snap_ternary(U[r][a]);
                        for (int b = 0; b < 4; ++b)
                            for (int c = 0; c < 4; ++c)
                                if (T[(a * 4 + b) * 4 + c]) acc += V[r][b] * W[r][c];
                        RHS[r][a] = acc;
                    }
                }
                if (solve_7x7(G, RHS, X)) {
                    for (int r = 0; r < 7; ++r)
                        for (int a = 0; a < 4; ++a) U[r][a] = X[r][a];
                }
            }

            // Update V
            {
                double G[7][7], RHS[7][4], X[7][4];
                for (int r = 0; r < 7; ++r) {
                    for (int s = 0; s < 7; ++s) {
                        double gu = 0, gw = 0;
                        for (int i = 0; i < 4; ++i) {
                            gu += U[r][i] * U[s][i];
                            gw += W[r][i] * W[s][i];
                        }
                        G[r][s] = gu * gw + (r == s ? (mu + ridge) : 0.0);
                    }
                    for (int b = 0; b < 4; ++b) {
                        double acc = mu * snap_ternary(V[r][b]);
                        for (int a = 0; a < 4; ++a)
                            for (int c = 0; c < 4; ++c)
                                if (T[(a * 4 + b) * 4 + c]) acc += U[r][a] * W[r][c];
                        RHS[r][b] = acc;
                    }
                }
                if (solve_7x7(G, RHS, X)) {
                    for (int r = 0; r < 7; ++r)
                        for (int b = 0; b < 4; ++b) V[r][b] = X[r][b];
                }
            }

            // Update W
            {
                double G[7][7], RHS[7][4], X[7][4];
                for (int r = 0; r < 7; ++r) {
                    for (int s = 0; s < 7; ++s) {
                        double gu = 0, gv = 0;
                        for (int i = 0; i < 4; ++i) {
                            gu += U[r][i] * U[s][i];
                            gv += V[r][i] * V[s][i];
                        }
                        G[r][s] = gu * gv + (r == s ? (mu + ridge) : 0.0);
                    }
                    for (int c = 0; c < 4; ++c) {
                        double acc = mu * snap_ternary(W[r][c]);
                        for (int a = 0; a < 4; ++a)
                            for (int b = 0; b < 4; ++b)
                                if (T[(a * 4 + b) * 4 + c]) acc += U[r][a] * V[r][b];
                        RHS[r][c] = acc;
                    }
                }
                if (solve_7x7(G, RHS, X)) {
                    for (int r = 0; r < 7; ++r)
                        for (int c = 0; c < 4; ++c) W[r][c] = X[r][c];
                }
            }

            if (iter % 10 == 0 || iter <= 15) {
                double loss = calc_loss();
                trace.push_back({iter, loss});

                // Try exact ternary snap whenever continuous error is low
                if (loss < 0.05) {
                    ZScheme cand;
                    cand.dims = dims;
                    cand.terms.resize(7);
                    for (int r = 0; r < 7; ++r) {
                        for (int i = 0; i < 4; ++i) {
                            cand.terms[r].u[i] = static_cast<int8_t>(snap_ternary(U[r][i]));
                            cand.terms[r].v[i] = static_cast<int8_t>(snap_ternary(V[r][i]));
                            cand.terms[r].w[i] = static_cast<int8_t>(snap_ternary(W[r][i]));
                        }
                        canonicalize_term(cand.terms[r], dims);
                    }
                    auto [ok, tot] = verify_z_tensor(cand);
                    if (ok == tot) {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (!found.load()) {
                            found.store(true);
                            best.found = true;
                            best.scheme = cand;
                            best.winning_restart = restart;
                            best.iterations = iter;
                            best.initial_loss = init_loss;
                            best.final_continuous_loss = loss;
                            best.exact_entries_matched = ok;
                            best.total_entries = tot;
                            best.loss_trace = trace;
                        }
                        break;
                    }
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    best.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    best.total_restarts_run = restarts_done.load();
    if (best.found) {
        best.random_matmul_errors = verify_z_random_matmuls(best.scheme, 1000, 12345);
    }
    return best;
}

// ============================================================================
// Engine 2A: Ultra-Fast Bitpacked Flip-Graph Random Walk over F_2
// ============================================================================
struct F2Term {
    uint16_t u, v, w;
};

struct F2Scheme {
    MatmulDims dims;
    std::vector<F2Term> terms;

    int rank() const { return static_cast<int>(terms.size()); }

    static F2Scheme schoolbook(const MatmulDims& d) {
        F2Scheme s;
        s.dims = d;
        for (int i = 0; i < d.m; ++i)
            for (int j = 0; j < d.n; ++j)
                for (int k = 0; k < d.p; ++k)
                    s.terms.push_back({
                        static_cast<uint16_t>(1u << (i * d.n + j)),
                        static_cast<uint16_t>(1u << (j * d.p + k)),
                        static_cast<uint16_t>(1u << (i * d.p + k))
                    });
        return s;
    }
};

static std::pair<int, int> verify_f2_tensor(const F2Scheme& s) {
    int na = s.dims.na(), nb = s.dims.nb(), nc = s.dims.nc();
    auto T = build_target_tensor(s.dims);
    int total = na * nb * nc, ok = 0;
    for (int a = 0; a < na; ++a)
        for (int b = 0; b < nb; ++b)
            for (int c = 0; c < nc; ++c) {
                int parity = 0;
                for (const auto& t : s.terms) {
                    if (((t.u >> a) & 1) && ((t.v >> b) & 1) && ((t.w >> c) & 1)) parity ^= 1;
                }
                if (parity == (T[(a * nb + b) * nc + c] & 1)) ++ok;
            }
    return {ok, total};
}

static bool reduce_f2(F2Scheme& s) {
    bool reduced = false;
    bool changed = true;
    while (changed) {
        changed = false;
        // Remove zero terms
        for (size_t i = 0; i < s.terms.size(); ) {
            if (s.terms[i].u == 0 || s.terms[i].v == 0 || s.terms[i].w == 0) {
                s.terms[i] = s.terms.back();
                s.terms.pop_back();
                changed = true;
                reduced = true;
            } else {
                ++i;
            }
        }
        // Merge 2-factor collisions
        size_t n = s.terms.size();
        for (size_t i = 0; i < n && !changed; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                if (s.terms[i].u == s.terms[j].u && s.terms[i].v == s.terms[j].v) {
                    s.terms[i].w ^= s.terms[j].w;
                    s.terms[j] = s.terms.back();
                    s.terms.pop_back();
                    changed = true;
                    reduced = true;
                    break;
                }
                if (s.terms[i].u == s.terms[j].u && s.terms[i].w == s.terms[j].w) {
                    s.terms[i].v ^= s.terms[j].v;
                    s.terms[j] = s.terms.back();
                    s.terms.pop_back();
                    changed = true;
                    reduced = true;
                    break;
                }
                if (s.terms[i].v == s.terms[j].v && s.terms[i].w == s.terms[j].w) {
                    s.terms[i].u ^= s.terms[j].u;
                    s.terms[j] = s.terms.back();
                    s.terms.pop_back();
                    changed = true;
                    reduced = true;
                    break;
                }
            }
        }
    }
    return reduced;
}

struct FlipEvent {
    uint64_t flip_step;
    int new_rank;
};

struct F2WalkResult {
    F2Scheme best_scheme;
    int start_rank = 0;
    int best_rank = 0;
    uint64_t total_flips = 0;
    double elapsed_ms = 0.0;
    std::vector<FlipEvent> trajectory;
};

static F2WalkResult run_f2_flip_graph(const MatmulDims& dims, int target_rank,
                                      uint64_t max_total_flips, uint64_t seed_base) {
    auto t0 = std::chrono::steady_clock::now();
    F2Scheme start = F2Scheme::schoolbook(dims);
    int start_r = start.rank();

    std::mutex pool_mtx;
    int global_best_rank = start_r;
    F2Scheme global_best = start;
    std::vector<F2Scheme> best_pool{start};
    std::vector<FlipEvent> trajectory;
    trajectory.push_back({0, start_r});

    std::atomic<uint64_t> total_flips{0};
    std::atomic<bool> reached_target{false};

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(seed_base + static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL);
        struct Cand { int i, j, mode, opt; };
        std::vector<Cand> cands;
        cands.reserve(256);

        F2Scheme cur = start;
        int cur_walk_steps = 0;
        const int walk_limit = 2000;
        uint64_t local_flips = 0;

        while (!reached_target.load(std::memory_order_relaxed)) {
            if ((local_flips & 255) == 0) {
                uint64_t g = total_flips.fetch_add(local_flips, std::memory_order_relaxed) + local_flips;
                local_flips = 0;
                if (g >= max_total_flips) break;
            }

            if (cur_walk_steps >= walk_limit) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = best_pool[rng() % best_pool.size()];
                cur_walk_steps = 0;
            }

            cands.clear();
            int R = cur.rank();
            for (int i = 0; i < R; ++i) {
                for (int j = i + 1; j < R; ++j) {
                    if (cur.terms[i].u == cur.terms[j].u) {
                        cands.push_back({i, j, 0, 0});
                        cands.push_back({i, j, 0, 1});
                    }
                    if (cur.terms[i].v == cur.terms[j].v) {
                        cands.push_back({i, j, 1, 0});
                        cands.push_back({i, j, 1, 1});
                    }
                    if (cur.terms[i].w == cur.terms[j].w) {
                        cands.push_back({i, j, 2, 0});
                        cands.push_back({i, j, 2, 1});
                    }
                }
            }

            if (cands.empty()) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = best_pool[rng() % best_pool.size()];
                cur_walk_steps = 0;
                continue;
            }

            // Pick a random valid flip
            const auto& c = cands[rng() % cands.size()];
            int i = c.i, j = c.j;
            if (c.mode == 0) {
                if (c.opt == 0) { cur.terms[i].w ^= cur.terms[j].w; cur.terms[j].v ^= cur.terms[i].v; }
                else            { cur.terms[i].v ^= cur.terms[j].v; cur.terms[j].w ^= cur.terms[i].w; }
            } else if (c.mode == 1) {
                if (c.opt == 0) { cur.terms[i].u ^= cur.terms[j].u; cur.terms[j].w ^= cur.terms[i].w; }
                else            { cur.terms[i].w ^= cur.terms[j].w; cur.terms[j].u ^= cur.terms[i].u; }
            } else {
                if (c.opt == 0) { cur.terms[i].u ^= cur.terms[j].u; cur.terms[j].v ^= cur.terms[i].v; }
                else            { cur.terms[i].v ^= cur.terms[j].v; cur.terms[j].u ^= cur.terms[i].u; }
            }

            ++local_flips;
            ++cur_walk_steps;

            if (reduce_f2(cur)) {
                int rnow = cur.rank();
                std::lock_guard<std::mutex> lk(pool_mtx);
                uint64_t gflips = total_flips.fetch_add(local_flips, std::memory_order_relaxed) + local_flips;
                local_flips = 0;
                if (rnow < global_best_rank) {
                    global_best_rank = rnow;
                    global_best = cur;
                    best_pool.clear();
                    best_pool.push_back(cur);
                    trajectory.push_back({gflips, rnow});
                    cur_walk_steps = 0;
                    if (rnow <= target_rank) {
                        reached_target.store(true, std::memory_order_relaxed);
                    }
                } else if (rnow == global_best_rank && best_pool.size() < 64) {
                    best_pool.push_back(cur);
                    cur_walk_steps = 0;
                }
            }
        }
        if (local_flips > 0) total_flips.fetch_add(local_flips, std::memory_order_relaxed);
    }

    auto t1 = std::chrono::steady_clock::now();
    F2WalkResult res;
    res.best_scheme = global_best;
    res.start_rank = start_r;
    res.best_rank = global_best_rank;
    res.total_flips = total_flips.load();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.trajectory = trajectory;
    return res;
}

// ============================================================================
// Engine 2B: Exact Characteristic-0 Signed Ternary Flip-Graph over Z
// ============================================================================
static bool add_bounded(const std::array<int8_t, 9>& a, const std::array<int8_t, 9>& b,
                        int coeff_b, int len, int bound, std::array<int8_t, 9>& out) {
    for (int i = 0; i < len; ++i) {
        int v = static_cast<int>(a[i]) + coeff_b * static_cast<int>(b[i]);
        if (v < -bound || v > bound) return false;
        out[i] = static_cast<int8_t>(v);
    }
    return true;
}

static bool reduce_z(ZScheme& s, int bound) {
    bool reduced = false;
    bool changed = true;
    int na = s.dims.na(), nb = s.dims.nb(), nc = s.dims.nc();
    while (changed) {
        changed = false;
        // Remove zero terms
        for (size_t i = 0; i < s.terms.size(); ) {
            if (vec_is_zero(s.terms[i].u, na) || vec_is_zero(s.terms[i].v, nb) || vec_is_zero(s.terms[i].w, nc)) {
                s.terms[i] = s.terms.back();
                s.terms.pop_back();
                changed = true;
                reduced = true;
            } else {
                canonicalize_term(s.terms[i], s.dims);
                ++i;
            }
        }
        // Merge 2-factor collisions (up to sign!)
        size_t n = s.terms.size();
        for (size_t i = 0; i < n && !changed; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                int ru = vec_rel(s.terms[i].u, s.terms[j].u, na);
                int rv = vec_rel(s.terms[i].v, s.terms[j].v, nb);
                int rw = vec_rel(s.terms[i].w, s.terms[j].w, nc);

                std::array<int8_t, 9> merged{};
                if (ru != 0 && rv != 0) {
                    if (add_bounded(s.terms[i].w, s.terms[j].w, ru * rv, nc, bound, merged)) {
                        s.terms[i].w = merged;
                        s.terms[j] = s.terms.back();
                        s.terms.pop_back();
                        changed = true;
                        reduced = true;
                        break;
                    }
                } else if (ru != 0 && rw != 0) {
                    if (add_bounded(s.terms[i].v, s.terms[j].v, ru * rw, nb, bound, merged)) {
                        s.terms[i].v = merged;
                        s.terms[j] = s.terms.back();
                        s.terms.pop_back();
                        changed = true;
                        reduced = true;
                        break;
                    }
                } else if (rv != 0 && rw != 0) {
                    if (add_bounded(s.terms[i].u, s.terms[j].u, rv * rw, na, bound, merged)) {
                        s.terms[i].u = merged;
                        s.terms[j] = s.terms.back();
                        s.terms.pop_back();
                        changed = true;
                        reduced = true;
                        break;
                    }
                }
            }
        }
    }
    return reduced;
}

struct ZWalkResult {
    ZScheme best_scheme;
    int start_rank = 0;
    int best_rank = 0;
    uint64_t total_flips = 0;
    double elapsed_ms = 0.0;
    std::vector<FlipEvent> trajectory;
};

struct ZFlipCand {
    int i, j;
    int mode;    // 0: u matches, 1: v matches, 2: w matches
    int choice;  // 0 or 1
    int s;       // +1 or -1 relation
    int c;       // +1 or -1 flip sign
    std::array<int8_t, 9> vec_a;
    std::array<int8_t, 9> vec_b;
    bool causes_zero;
};

static void collect_z_flips(const ZScheme& cur, int bound, std::vector<ZFlipCand>& out) {
    out.clear();
    int R = cur.rank();
    int na = cur.dims.na(), nb = cur.dims.nb(), nc = cur.dims.nc();
    std::array<int8_t, 9> va{}, vb{};

    for (int i = 0; i < R; ++i) {
        for (int j = i + 1; j < R; ++j) {
            int ru = vec_rel(cur.terms[i].u, cur.terms[j].u, na);
            if (ru != 0) {
                for (int c : {-1, 1}) {
                    // Choice 0: v1' = v1 + c*s*v2, w2' = w2 - c*w1
                    if (add_bounded(cur.terms[i].v, cur.terms[j].v, c * ru, nb, bound, va) &&
                        add_bounded(cur.terms[j].w, cur.terms[i].w, -c, nc, bound, vb)) {
                        bool z = vec_is_zero(va, nb) || vec_is_zero(vb, nc);
                        out.push_back({i, j, 0, 0, ru, c, va, vb, z});
                    }
                    // Choice 1: w1' = w1 + c*s*w2, v2' = v2 - c*v1
                    if (add_bounded(cur.terms[i].w, cur.terms[j].w, c * ru, nc, bound, va) &&
                        add_bounded(cur.terms[j].v, cur.terms[i].v, -c, nb, bound, vb)) {
                        bool z = vec_is_zero(va, nc) || vec_is_zero(vb, nb);
                        out.push_back({i, j, 0, 1, ru, c, va, vb, z});
                    }
                }
            }
            int rv = vec_rel(cur.terms[i].v, cur.terms[j].v, nb);
            if (rv != 0) {
                for (int c : {-1, 1}) {
                    // Choice 0: u1' = u1 + c*s*u2, w2' = w2 - c*w1
                    if (add_bounded(cur.terms[i].u, cur.terms[j].u, c * rv, na, bound, va) &&
                        add_bounded(cur.terms[j].w, cur.terms[i].w, -c, nc, bound, vb)) {
                        bool z = vec_is_zero(va, na) || vec_is_zero(vb, nc);
                        out.push_back({i, j, 1, 0, rv, c, va, vb, z});
                    }
                    // Choice 1: w1' = w1 + c*s*w2, u2' = u2 - c*u1
                    if (add_bounded(cur.terms[i].w, cur.terms[j].w, c * rv, nc, bound, va) &&
                        add_bounded(cur.terms[j].u, cur.terms[i].u, -c, na, bound, vb)) {
                        bool z = vec_is_zero(va, nc) || vec_is_zero(vb, na);
                        out.push_back({i, j, 1, 1, rv, c, va, vb, z});
                    }
                }
            }
            int rw = vec_rel(cur.terms[i].w, cur.terms[j].w, nc);
            if (rw != 0) {
                for (int c : {-1, 1}) {
                    // Choice 0: u1' = u1 + c*s*u2, v2' = v2 - c*v1
                    if (add_bounded(cur.terms[i].u, cur.terms[j].u, c * rw, na, bound, va) &&
                        add_bounded(cur.terms[j].v, cur.terms[i].v, -c, nb, bound, vb)) {
                        bool z = vec_is_zero(va, na) || vec_is_zero(vb, nb);
                        out.push_back({i, j, 2, 0, rw, c, va, vb, z});
                    }
                    // Choice 1: v1' = v1 + c*s*v2, u2' = u2 - c*u1
                    if (add_bounded(cur.terms[i].v, cur.terms[j].v, c * rw, nb, bound, va) &&
                        add_bounded(cur.terms[j].u, cur.terms[i].u, -c, na, bound, vb)) {
                        bool z = vec_is_zero(va, nb) || vec_is_zero(vb, na);
                        out.push_back({i, j, 2, 1, rw, c, va, vb, z});
                    }
                }
            }
        }
    }
}

static void apply_z_flip(ZScheme& cur, const ZFlipCand& f) {
    if (f.mode == 0) {
        if (f.choice == 0) { cur.terms[f.i].v = f.vec_a; cur.terms[f.j].w = f.vec_b; }
        else               { cur.terms[f.i].w = f.vec_a; cur.terms[f.j].v = f.vec_b; }
    } else if (f.mode == 1) {
        if (f.choice == 0) { cur.terms[f.i].u = f.vec_a; cur.terms[f.j].w = f.vec_b; }
        else               { cur.terms[f.i].w = f.vec_a; cur.terms[f.j].u = f.vec_b; }
    } else {
        if (f.choice == 0) { cur.terms[f.i].u = f.vec_a; cur.terms[f.j].v = f.vec_b; }
        else               { cur.terms[f.i].v = f.vec_a; cur.terms[f.j].u = f.vec_b; }
    }
    canonicalize_term(cur.terms[f.i], cur.dims);
    canonicalize_term(cur.terms[f.j], cur.dims);
}

static ZWalkResult run_z_flip_graph(const MatmulDims& dims, int target_rank, int bound,
                                    uint64_t max_total_flips, uint64_t seed_base,
                                    const ZScheme* init_scheme = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    ZScheme start = init_scheme ? *init_scheme : ZScheme::schoolbook(dims);
    int start_r = start.rank();

    std::mutex pool_mtx;
    int global_best_rank = start_r;
    ZScheme global_best = start;
    std::vector<ZScheme> best_pool{start};
    std::vector<FlipEvent> trajectory;
    trajectory.push_back({0, start_r});

    std::atomic<uint64_t> total_flips{0};
    std::atomic<bool> reached_target{false};

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(seed_base + static_cast<uint64_t>(tid) * 0xBF58476D1CE4E5B9ULL);
        std::vector<ZFlipCand> cands;
        cands.reserve(256);

        ZScheme cur = start;
        int cur_walk_steps = 0;
        const int walk_limit = 3000;
        uint64_t local_flips = 0;

        while (!reached_target.load(std::memory_order_relaxed)) {
            if ((local_flips & 127) == 0) {
                uint64_t g = total_flips.fetch_add(local_flips, std::memory_order_relaxed) + local_flips;
                local_flips = 0;
                if (g >= max_total_flips) break;
            }

            if (cur_walk_steps >= walk_limit) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = best_pool[rng() % best_pool.size()];
                cur_walk_steps = 0;
            }

            collect_z_flips(cur, bound, cands);
            if (cands.empty()) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = best_pool[rng() % best_pool.size()];
                cur_walk_steps = 0;
                continue;
            }

            // Prefer any flip that immediately zeroes a vector (guaranteed reduction!)
            int chosen = -1;
            for (size_t k = 0; k < cands.size(); ++k) {
                if (cands[k].causes_zero) { chosen = static_cast<int>(k); break; }
            }
            if (chosen < 0) chosen = static_cast<int>(rng() % cands.size());

            apply_z_flip(cur, cands[chosen]);
            ++local_flips;
            ++cur_walk_steps;

            if (reduce_z(cur, bound)) {
                int rnow = cur.rank();
                std::lock_guard<std::mutex> lk(pool_mtx);
                uint64_t gflips = total_flips.fetch_add(local_flips, std::memory_order_relaxed) + local_flips;
                local_flips = 0;
                if (rnow < global_best_rank) {
                    global_best_rank = rnow;
                    global_best = cur;
                    best_pool.clear();
                    best_pool.push_back(cur);
                    trajectory.push_back({gflips, rnow});
                    cur_walk_steps = 0;
                    if (rnow <= target_rank) {
                        reached_target.store(true, std::memory_order_relaxed);
                    }
                } else if (rnow == global_best_rank && best_pool.size() < 96) {
                    best_pool.push_back(cur);
                    cur_walk_steps = 0;
                }
            }
        }
        if (local_flips > 0) total_flips.fetch_add(local_flips, std::memory_order_relaxed);
    }

    auto t1 = std::chrono::steady_clock::now();
    ZWalkResult res;
    res.best_scheme = global_best;
    res.start_rank = start_r;
    res.best_rank = global_best_rank;
    res.total_flips = total_flips.load();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.trajectory = trajectory;
    return res;
}

// Optimize addition count (sparsity-biased Flip-Graph walk at fixed rank R=23)
static ZScheme optimize_z_additions(const ZScheme& init, int bound, uint64_t max_flips) {
    std::mutex best_mtx;
    ZScheme global_best = init;
    int best_cse = run_cse_and_verify(init).cse_adds;
    int best_naive = init.naive_additions();

    std::atomic<uint64_t> flips_done{0};

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(900001ULL + static_cast<uint64_t>(tid) * 1000003ULL);
        std::vector<ZFlipCand> cands;
        cands.reserve(256);

        ZScheme cur = init;
        int cur_naive = cur.naive_additions();
        int stale = 0;

        while (flips_done.load(std::memory_order_relaxed) < max_flips) {
            if (stale > 400) {
                std::lock_guard<std::mutex> lk(best_mtx);
                cur = global_best;
                cur_naive = cur.naive_additions();
                stale = 0;
            }
            collect_z_flips(cur, bound, cands);
            if (cands.empty()) { stale = 1000; continue; }

            // Bias toward flips that reduce or preserve nnz (simulated annealing style)
            int chosen = static_cast<int>(rng() % cands.size());
            if ((rng() % 100) < 75) {
                // Sample up to 8 candidates and pick the sparsest
                int best_idx = chosen;
                int best_delta = 999999;
                int samples = std::min<int>(static_cast<int>(cands.size()), 12);
                for (int s = 0; s < samples; ++s) {
                    int idx = static_cast<int>(rng() % cands.size());
                    const auto& f = cands[idx];
                    int na = cur.dims.na(), nb = cur.dims.nb(), nc = cur.dims.nc();
                    auto nnz = [](const std::array<int8_t, 9>& a, int len) {
                        int c = 0; for (int k = 0; k < len; ++k) c += (a[k] != 0); return c;
                    };
                    int old_n = 0, new_n = 0;
                    if (f.mode == 0) {
                        if (f.choice == 0) {
                            old_n = nnz(cur.terms[f.i].v, nb) + nnz(cur.terms[f.j].w, nc);
                            new_n = nnz(f.vec_a, nb) + nnz(f.vec_b, nc);
                        } else {
                            old_n = nnz(cur.terms[f.i].w, nc) + nnz(cur.terms[f.j].v, nb);
                            new_n = nnz(f.vec_a, nc) + nnz(f.vec_b, nb);
                        }
                    } else if (f.mode == 1) {
                        if (f.choice == 0) {
                            old_n = nnz(cur.terms[f.i].u, na) + nnz(cur.terms[f.j].w, nc);
                            new_n = nnz(f.vec_a, na) + nnz(f.vec_b, nc);
                        } else {
                            old_n = nnz(cur.terms[f.i].w, nc) + nnz(cur.terms[f.j].u, na);
                            new_n = nnz(f.vec_a, nc) + nnz(f.vec_b, na);
                        }
                    } else {
                        if (f.choice == 0) {
                            old_n = nnz(cur.terms[f.i].u, na) + nnz(cur.terms[f.j].v, nb);
                            new_n = nnz(f.vec_a, na) + nnz(f.vec_b, nb);
                        } else {
                            old_n = nnz(cur.terms[f.i].v, nb) + nnz(cur.terms[f.j].u, na);
                            new_n = nnz(f.vec_a, nb) + nnz(f.vec_b, na);
                        }
                    }
                    if (new_n - old_n < best_delta) {
                        best_delta = new_n - old_n;
                        best_idx = idx;
                    }
                }
                chosen = best_idx;
            }

            apply_z_flip(cur, cands[chosen]);
            reduce_z(cur, bound);
            flips_done.fetch_add(1, std::memory_order_relaxed);
            ++stale;

            int nnow = cur.naive_additions();
            if (cur.rank() < global_best.rank() || nnow <= best_naive + 2) {
                if (cur.rank() < global_best.rank() || nnow < cur_naive) {
                    cur_naive = nnow;
                    auto cse = run_cse_and_verify(cur);
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (cur.rank() < global_best.rank() ||
                        (cur.rank() == global_best.rank() &&
                         (cse.cse_adds < best_cse || (cse.cse_adds == best_cse && nnow < best_naive)))) {
                        global_best = cur;
                        best_cse = cse.cse_adds;
                        best_naive = nnow;
                        stale = 0;
                    }
                }
            }
        }
    }
    return global_best;
}

// ============================================================================
// JSON Serialization Helpers
// ============================================================================
static void write_z_scheme_json(std::ostream& os, const ZScheme& s, const std::string& indent) {
    os << "{\n";
    os << indent << "  \"dims\": [" << s.dims.m << ", " << s.dims.n << ", " << s.dims.p << "],\n";
    os << indent << "  \"rank\": " << s.rank() << ",\n";
    os << indent << "  \"max_abs_coeff\": " << s.max_abs_coeff() << ",\n";
    os << indent << "  \"total_nnz\": " << s.total_nnz() << ",\n";
    os << indent << "  \"naive_additions\": " << s.naive_additions() << ",\n";
    os << indent << "  \"terms\": [\n";
    for (size_t r = 0; r < s.terms.size(); ++r) {
        const auto& t = s.terms[r];
        os << indent << "    {\"u\": [";
        for (int i = 0; i < s.dims.na(); ++i) os << (i ? "," : "") << (int)t.u[i];
        os << "], \"v\": [";
        for (int i = 0; i < s.dims.nb(); ++i) os << (i ? "," : "") << (int)t.v[i];
        os << "], \"w\": [";
        for (int i = 0; i < s.dims.nc(); ++i) os << (i ? "," : "") << (int)t.w[i];
        os << "]}" << (r + 1 < s.terms.size() ? "," : "") << "\n";
    }
    os << indent << "  ]\n";
    os << indent << "}";
}

static void write_trajectory_json(std::ostream& os, const std::vector<FlipEvent>& traj) {
    os << "[";
    for (size_t i = 0; i < traj.size(); ++i) {
        if (i) os << ", ";
        os << "{\"flip\": " << traj[i].flip_step << ", \"rank\": " << traj[i].new_rank << "}";
    }
    os << "]";
}

int main() {
    int threads = omp_get_max_threads();
    std::cout << "=================================================================\n";
    std::cout << "  MATMUL RANK HUNTER — 4-Core C++17 OpenMP Tensor Discovery Engine\n";
    std::cout << "  OpenMP Threads: " << threads << "\n";
    std::cout << "=================================================================\n\n";

    // ------------------------------------------------------------------------
    // ENGINE 1: Blind Continuous-to-Exact Discovery of Strassen <2,2,2; 7>
    // ------------------------------------------------------------------------
    std::cout << "[Engine 1] Blind Continuous-to-Exact Proximal ALS for Strassen <2,2,2; 7>...\n";
    auto e1 = run_engine1_strassen_blind_als(4000);
    if (!e1.found) {
        std::cerr << "ERROR: Engine 1 failed to discover Strassen rank-7!\n";
        return 1;
    }
    auto e1_cse = run_cse_and_verify(e1.scheme);
    std::cout << "  SUCCESS! Discovered exact ternary Strassen <2,2,2; 7> over Z!\n"
              << "  Winning restart: #" << e1.winning_restart << " (total restarts: " << e1.total_restarts_run << ")\n"
              << "  Iterations: " << e1.iterations << " | Elapsed: " << std::fixed << std::setprecision(2) << e1.elapsed_ms << " ms\n"
              << "  Initial random loss: " << std::setprecision(4) << e1.initial_loss
              << " -> Pre-snap continuous loss: " << std::scientific << e1.final_continuous_loss << std::fixed << "\n"
              << "  Exact tensor verification: " << e1.exact_entries_matched << "/" << e1.total_entries << " entries (0 error)\n"
              << "  Random 2x2 int matmuls: 1000/1000 matched (" << e1.random_matmul_errors << " errors)\n"
              << "  Additions: " << e1_cse.naive_adds << " naive -> " << e1_cse.cse_adds << " after CSE (verified=" << e1_cse.verified << ")\n\n";

    // ------------------------------------------------------------------------
    // ENGINE 2A: Flip-Graph over Z for <2,2,2> (8 -> 7)
    // ------------------------------------------------------------------------
    std::cout << "[Engine 2] Ternary Z Flip-Graph on <2,2,2> (8 -> 7)...\n";
    auto z222 = run_z_flip_graph({2, 2, 2}, 7, 1, 500000, 22201);
    auto [z222_ok, z222_tot] = verify_z_tensor(z222.best_scheme);
    int z222_err = verify_z_random_matmuls(z222.best_scheme, 1000, 222);
    auto z222_cse = run_cse_and_verify(z222.best_scheme);
    std::cout << "  Rank: " << z222.start_rank << " -> " << z222.best_rank
              << " in " << z222.total_flips << " flips (" << std::setprecision(2) << z222.elapsed_ms << " ms)\n"
              << "  Exact tensor: " << z222_ok << "/" << z222_tot << " | 1000 matmuls errors: " << z222_err
              << " | Adds: " << z222_cse.naive_adds << " -> " << z222_cse.cse_adds << " CSE\n\n";

    // ------------------------------------------------------------------------
    // ENGINE 2B: Flip-Graph over Z for <2,3,3> (18 -> 15)
    // ------------------------------------------------------------------------
    std::cout << "[Engine 2] Ternary Z Flip-Graph on <2,3,3> (18 -> 15)...\n";
    auto z233 = run_z_flip_graph({2, 3, 3}, 15, 1, 2000000, 23301);
    auto [z233_ok, z233_tot] = verify_z_tensor(z233.best_scheme);
    int z233_err = verify_z_random_matmuls(z233.best_scheme, 1000, 233);
    auto z233_cse = run_cse_and_verify(z233.best_scheme);
    std::cout << "  Rank: " << z233.start_rank << " -> " << z233.best_rank
              << " in " << z233.total_flips << " flips (" << std::setprecision(2) << z233.elapsed_ms << " ms)\n"
              << "  Trajectory: ";
    for (size_t i = 0; i < z233.trajectory.size(); ++i)
        std::cout << (i ? " -> " : "") << z233.trajectory[i].new_rank << " (@" << z233.trajectory[i].flip_step << ")";
    std::cout << "\n  Exact tensor: " << z233_ok << "/" << z233_tot << " | 1000 matmuls errors: " << z233_err
              << " | Adds: " << z233_cse.naive_adds << " -> " << z233_cse.cse_adds << " CSE\n\n";

    // ------------------------------------------------------------------------
    // ENGINE 2C: Flip-Graph over F_2 for <3,3,3> (27 -> 23)
    // ------------------------------------------------------------------------
    std::cout << "[Engine 2] Bitpacked F_2 Flip-Graph on <3,3,3> (27 -> 23)...\n";
    auto f2_333 = run_f2_flip_graph({3, 3, 3}, 23, 5000000, 33301);
    auto [f2_ok, f2_tot] = verify_f2_tensor(f2_333.best_scheme);
    std::cout << "  Rank: " << f2_333.start_rank << " -> " << f2_333.best_rank
              << " in " << f2_333.total_flips << " flips (" << std::setprecision(2) << f2_333.elapsed_ms << " ms)\n"
              << "  Trajectory: ";
    for (size_t i = 0; i < f2_333.trajectory.size(); ++i)
        std::cout << (i ? " -> " : "") << f2_333.trajectory[i].new_rank << " (@" << f2_333.trajectory[i].flip_step << ")";
    std::cout << "\n  Exact F_2 tensor: " << f2_ok << "/" << f2_tot << "\n\n";

    // ------------------------------------------------------------------------
    // ENGINE 2D: Exact Characteristic-0 Ternary Z Flip-Graph on <3,3,3> (27 -> 23)
    // ------------------------------------------------------------------------
    std::cout << "[Engine 2] Exact Characteristic-0 Ternary Z Flip-Graph on <3,3,3> (27 -> 23)...\n";
    auto z333 = run_z_flip_graph({3, 3, 3}, 23, 1, 8000000, 33399);
    auto [z333_ok, z333_tot] = verify_z_tensor(z333.best_scheme);
    int z333_err = verify_z_random_matmuls(z333.best_scheme, 1000, 333);
    auto z333_raw_cse = run_cse_and_verify(z333.best_scheme);
    std::cout << "  Rank: " << z333.start_rank << " -> " << z333.best_rank
              << " in " << z333.total_flips << " flips (" << std::setprecision(2) << z333.elapsed_ms << " ms)\n"
              << "  Trajectory: ";
    for (size_t i = 0; i < z333.trajectory.size(); ++i)
        std::cout << (i ? " -> " : "") << z333.trajectory[i].new_rank << " (@" << z333.trajectory[i].flip_step << ")";
    std::cout << "\n  Exact Z tensor: " << z333_ok << "/" << z333_tot << " | 1000 matmuls errors: " << z333_err
              << " | Max |coeff|: " << z333.best_scheme.max_abs_coeff()
              << " | Initial Adds: " << z333_raw_cse.naive_adds << " -> " << z333_raw_cse.cse_adds << " CSE\n\n";

    // ------------------------------------------------------------------------
    // ENGINE 2E: Sparsity / Addition-Count Optimization on Rank-23 Z Scheme
    // ------------------------------------------------------------------------
    std::cout << "[Engine 2] Optimizing Rank-23 Z scheme additions (sparsity-biased Flip-Graph + CSE)...\n";
    auto t_opt0 = std::chrono::steady_clock::now();
    ZScheme z333_opt = optimize_z_additions(z333.best_scheme, 1, 300000);
    auto t_opt1 = std::chrono::steady_clock::now();
    double opt_ms = std::chrono::duration<double, std::milli>(t_opt1 - t_opt0).count();
    auto [opt_ok, opt_tot] = verify_z_tensor(z333_opt);
    int opt_err = verify_z_random_matmuls(z333_opt, 1000, 9999);
    auto opt_cse = run_cse_and_verify(z333_opt);
    std::cout << "  Optimized Rank-" << z333_opt.rank() << " Z scheme in " << std::setprecision(2) << opt_ms << " ms:\n"
              << "  Exact Z tensor: " << opt_ok << "/" << opt_tot << " | 1000 matmuls errors: " << opt_err << "\n"
              << "  Max |coeff|: " << z333_opt.max_abs_coeff() << " | Total nnz: " << z333_opt.total_nnz() << "\n"
              << "  Additions: " << opt_cse.naive_adds << " naive ("
              << opt_cse.u_naive << " U + " << opt_cse.v_naive << " V + " << opt_cse.w_naive << " W)"
              << " -> " << opt_cse.cse_adds << " after CSE ("
              << opt_cse.u_cse << " U + " << opt_cse.v_cse << " V + " << opt_cse.w_cse << " W)"
              << " [SLP verified=" << (opt_cse.verified ? "PASS" : "FAIL") << "]\n\n";

    // ------------------------------------------------------------------------
    // ENGINE 2F: Frontier Probe — Rank-22 Hunt over F_2 and Z (Honest Report)
    // ------------------------------------------------------------------------
    std::cout << "[Frontier Probe] Hunting for Rank-22 <3,3,3> over F_2 (10,000,000 flips) & Z (1,000,000 flips)...\n";
    auto probe_f2 = run_f2_flip_graph({3, 3, 3}, 22, 10000000, 222201);
    std::cout << "  F_2 Rank-22 probe: best rank = " << probe_f2.best_rank
              << " after " << probe_f2.total_flips << " flips (" << std::setprecision(2) << probe_f2.elapsed_ms << " ms)\n";
    auto probe_z = run_z_flip_graph({3, 3, 3}, 22, 1, 1000000, 222202, &z333_opt);
    std::cout << "  Z   Rank-22 probe: best rank = " << probe_z.best_rank
              << " after " << probe_z.total_flips << " flips (" << std::setprecision(2) << probe_z.elapsed_ms << " ms)\n\n";

    // ------------------------------------------------------------------------
    // Export matmul_results.json
    // ------------------------------------------------------------------------
    std::ofstream jf("matmul_results.json");
    jf << "{\n";
    jf << "  \"meta\": {\n";
    jf << "    \"engine\": \"matmul-rank-hunter\",\n";
    jf << "    \"openmp_threads\": " << threads << ",\n";
    jf << "    \"frontier_context_2026\": \"Rank-23 for <3,3,3> over Z/F_2 is the best known upper bound; rank-22 remains open; 2026 addition-count record for rank-23 is 55.\"\n";
    jf << "  },\n";

    jf << "  \"engine1_blind_als_strassen\": {\n";
    jf << "    \"found\": " << (e1.found ? "true" : "false") << ",\n";
    jf << "    \"winning_restart\": " << e1.winning_restart << ",\n";
    jf << "    \"total_restarts_run\": " << e1.total_restarts_run << ",\n";
    jf << "    \"iterations\": " << e1.iterations << ",\n";
    jf << "    \"elapsed_ms\": " << std::fixed << std::setprecision(3) << e1.elapsed_ms << ",\n";
    jf << "    \"initial_loss\": " << std::setprecision(6) << e1.initial_loss << ",\n";
    jf << "    \"final_continuous_loss\": " << std::scientific << e1.final_continuous_loss << std::fixed << ",\n";
    jf << "    \"tensor_entries_verified\": \"" << e1.exact_entries_matched << "/" << e1.total_entries << "\",\n";
    jf << "    \"random_1000_matmul_errors\": " << e1.random_matmul_errors << ",\n";
    jf << "    \"naive_additions\": " << e1_cse.naive_adds << ",\n";
    jf << "    \"cse_additions\": " << e1_cse.cse_adds << ",\n";
    jf << "    \"cse_verified\": " << (e1_cse.verified ? "true" : "false") << ",\n";
    jf << "    \"loss_trace\": [";
    for (size_t i = 0; i < e1.loss_trace.size(); ++i) {
        if (i) jf << ", ";
        jf << "{\"iter\": " << e1.loss_trace[i].first << ", \"loss\": " << std::scientific << e1.loss_trace[i].second << std::fixed << "}";
    }
    jf << "],\n";
    jf << "    \"scheme\": ";
    write_z_scheme_json(jf, e1.scheme, "    ");
    jf << "\n  },\n";

    jf << "  \"flip_graph_z_2x2x2\": {\n";
    jf << "    \"start_rank\": " << z222.start_rank << ",\n";
    jf << "    \"best_rank\": " << z222.best_rank << ",\n";
    jf << "    \"total_flips\": " << z222.total_flips << ",\n";
    jf << "    \"elapsed_ms\": " << std::setprecision(3) << z222.elapsed_ms << ",\n";
    jf << "    \"tensor_entries_verified\": \"" << z222_ok << "/" << z222_tot << "\",\n";
    jf << "    \"random_1000_matmul_errors\": " << z222_err << ",\n";
    jf << "    \"naive_additions\": " << z222_cse.naive_adds << ",\n";
    jf << "    \"cse_additions\": " << z222_cse.cse_adds << ",\n";
    jf << "    \"trajectory\": "; write_trajectory_json(jf, z222.trajectory); jf << ",\n";
    jf << "    \"scheme\": "; write_z_scheme_json(jf, z222.best_scheme, "    ");
    jf << "\n  },\n";

    jf << "  \"flip_graph_z_2x3x3\": {\n";
    jf << "    \"start_rank\": " << z233.start_rank << ",\n";
    jf << "    \"best_rank\": " << z233.best_rank << ",\n";
    jf << "    \"total_flips\": " << z233.total_flips << ",\n";
    jf << "    \"elapsed_ms\": " << std::setprecision(3) << z233.elapsed_ms << ",\n";
    jf << "    \"tensor_entries_verified\": \"" << z233_ok << "/" << z233_tot << "\",\n";
    jf << "    \"random_1000_matmul_errors\": " << z233_err << ",\n";
    jf << "    \"naive_additions\": " << z233_cse.naive_adds << ",\n";
    jf << "    \"cse_additions\": " << z233_cse.cse_adds << ",\n";
    jf << "    \"trajectory\": "; write_trajectory_json(jf, z233.trajectory); jf << ",\n";
    jf << "    \"scheme\": "; write_z_scheme_json(jf, z233.best_scheme, "    ");
    jf << "\n  },\n";

    jf << "  \"flip_graph_f2_3x3x3\": {\n";
    jf << "    \"start_rank\": " << f2_333.start_rank << ",\n";
    jf << "    \"best_rank\": " << f2_333.best_rank << ",\n";
    jf << "    \"total_flips\": " << f2_333.total_flips << ",\n";
    jf << "    \"elapsed_ms\": " << std::setprecision(3) << f2_333.elapsed_ms << ",\n";
    jf << "    \"tensor_entries_verified\": \"" << f2_ok << "/" << f2_tot << "\",\n";
    jf << "    \"trajectory\": "; write_trajectory_json(jf, f2_333.trajectory); jf << "\n";
    jf << "  },\n";

    jf << "  \"flip_graph_z_3x3x3\": {\n";
    jf << "    \"start_rank\": " << z333.start_rank << ",\n";
    jf << "    \"best_rank\": " << z333_opt.rank() << ",\n";
    jf << "    \"discovery_flips\": " << z333.total_flips << ",\n";
    jf << "    \"discovery_elapsed_ms\": " << std::setprecision(3) << z333.elapsed_ms << ",\n";
    jf << "    \"opt_elapsed_ms\": " << std::setprecision(3) << opt_ms << ",\n";
    jf << "    \"tensor_entries_verified\": \"" << opt_ok << "/" << opt_tot << "\",\n";
    jf << "    \"random_1000_matmul_errors\": " << opt_err << ",\n";
    jf << "    \"initial_rank23_naive_additions\": " << z333_raw_cse.naive_adds << ",\n";
    jf << "    \"initial_rank23_cse_additions\": " << z333_raw_cse.cse_adds << ",\n";
    jf << "    \"optimized_naive_additions\": " << opt_cse.naive_adds << ",\n";
    jf << "    \"optimized_cse_additions\": " << opt_cse.cse_adds << ",\n";
    jf << "    \"optimized_cse_breakdown\": {\"u\": " << opt_cse.u_cse << ", \"v\": " << opt_cse.v_cse << ", \"w\": " << opt_cse.w_cse << "},\n";
    jf << "    \"cse_verified\": " << (opt_cse.verified ? "true" : "false") << ",\n";
    jf << "    \"trajectory\": "; write_trajectory_json(jf, z333.trajectory); jf << ",\n";
    jf << "    \"scheme\": "; write_z_scheme_json(jf, z333_opt, "    ");
    jf << "\n  },\n";

    jf << "  \"rank22_frontier_probe\": {\n";
    jf << "    \"f2_flips_explored\": " << probe_f2.total_flips << ",\n";
    jf << "    \"f2_best_rank\": " << probe_f2.best_rank << ",\n";
    jf << "    \"f2_elapsed_ms\": " << std::setprecision(3) << probe_f2.elapsed_ms << ",\n";
    jf << "    \"z_flips_explored\": " << probe_z.total_flips << ",\n";
    jf << "    \"z_best_rank\": " << probe_z.best_rank << ",\n";
    jf << "    \"z_elapsed_ms\": " << std::setprecision(3) << probe_z.elapsed_ms << ",\n";
    jf << "    \"rank22_found\": " << ((probe_f2.best_rank <= 22 || probe_z.best_rank <= 22) ? "true" : "false") << "\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();

    std::cout << "Exported verified schemes & trajectories to matmul_results.json\n";
    return 0;
}
