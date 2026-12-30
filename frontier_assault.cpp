// ============================================================================
// MATMUL RANK-23 FRONTIER ASSAULT (frontier_assault.cpp)
// 4-Core C++17 OpenMP Research Engine targeting two live 2026 open records
// for exact characteristic-0 3x3 matrix multiplication at Rank 23:
//   1) Minimum Tensor Support (nnz in U, V, W): 2026 record = 138 (Smirnov=139)
//   2) Minimum Scalar Additions (standard basis, exact SLP): 2026 record = 55
//
// Core Algorithm:
//   - Bitpacked F_2 Flip-Graph + Plus (Split-and-Merge) transitions running at
//     millions of flips/sec across 4 cores to explore ultra-sparse Rank-23 F_2
//     manifolds (support <= 140, 138, 137, ...).
//   - Ultra-fast Exact F_2 -> {-1, 0, +1} Z Sign-Lifter:
//       * Extracts all |S_{a,b,c}| in {1, 2} exact linear XOR sign equations
//       * Runs F_2 Gaussian elimination (< 0.1 ms) to reject non-liftable schemes
//         instantly and reduce remaining variables to a tiny nullspace
//       * Solves all |S_{a,b,c}| >= 3 nonlinear integer cancellation constraints
//         via exact backtracking + early pruning
//   - Characteristic-0 Ternary Z Flip-Graph + Plus-Move Refinement directly on
//     lifted Rank-23 Z schemes (minimizing support AND naive/CSE additions)
//   - Full 6-fold Tensor Automorphism Sweep + Multi-Start Beam-Search CSE SLP
//     synthesizer (explicitly verified over Z and noncommutative 2x2 rings!)
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++17 frontier_assault.cpp -o frontier_assault
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>
#include <omp.h>

static constexpr int N = 3;
static constexpr int M = 9; // 3x3 flattened

static inline int popcnt16(uint16_t x) { return __builtin_popcount((unsigned)x); }

// Ground-truth <3,3,3> matrix multiplication tensor T[a][b][c] in {0, 1}
// C[i*3+j] = sum_k A[i*3+k] * B[k*3+j]
static inline int T_val(int a, int b, int c) {
    int i = a / 3, k1 = a % 3;
    int k2 = b / 3, j = b % 3;
    return (k1 == k2 && c == i * 3 + j) ? 1 : 0;
}

// ============================================================================
// BITPACKED F_2 SCHEME
// ============================================================================
struct F2Term {
    uint16_t f[3]; // f[0]=u, f[1]=v, f[2]=w (9-bit masks)
};

struct F2Scheme {
    std::vector<F2Term> t;
    int rank() const { return (int)t.size(); }
    int support() const {
        int s = 0;
        for (const auto& x : t) s += popcnt16(x.f[0]) + popcnt16(x.f[1]) + popcnt16(x.f[2]);
        return s;
    }
};

static F2Scheme make_schoolbook_f2() {
    F2Scheme s;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j)
                s.t.push_back({{(uint16_t)(1u << (i * 3 + k)),
                                (uint16_t)(1u << (k * 3 + j)),
                                (uint16_t)(1u << (i * 3 + j))}});
    return s;
}

static bool reduce_f2(F2Scheme& s) {
    bool reduced = false;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = (int)s.t.size() - 1; i >= 0; --i) {
            if (!s.t[i].f[0] || !s.t[i].f[1] || !s.t[i].f[2]) {
                s.t[i] = s.t.back();
                s.t.pop_back();
                changed = true;
                reduced = true;
            }
        }
        int R = (int)s.t.size();
        for (int i = 0; i < R && !changed; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (s.t[i].f[0] == s.t[j].f[0] && s.t[i].f[1] == s.t[j].f[1]) {
                    s.t[i].f[2] ^= s.t[j].f[2];
                    s.t[j] = s.t.back(); s.t.pop_back();
                    changed = true; reduced = true; break;
                }
                if (s.t[i].f[0] == s.t[j].f[0] && s.t[i].f[2] == s.t[j].f[2]) {
                    s.t[i].f[1] ^= s.t[j].f[1];
                    s.t[j] = s.t.back(); s.t.pop_back();
                    changed = true; reduced = true; break;
                }
                if (s.t[i].f[1] == s.t[j].f[1] && s.t[i].f[2] == s.t[j].f[2]) {
                    s.t[i].f[0] ^= s.t[j].f[0];
                    s.t[j] = s.t.back(); s.t.pop_back();
                    changed = true; reduced = true; break;
                }
            }
        }
    }
    return reduced;
}

static bool verify_f2(const F2Scheme& s) {
    for (int a = 0; a < 9; ++a)
        for (int b = 0; b < 9; ++b)
            for (int c = 0; c < 9; ++c) {
                int sum = 0;
                for (const auto& x : s.t)
                    if (((x.f[0] >> a) & 1) && ((x.f[1] >> b) & 1) && ((x.f[2] >> c) & 1)) sum ^= 1;
                if (sum != T_val(a, b, c)) return false;
            }
    return true;
}

// Plus transition in F_2: pick two terms i, j and add a compensating term (R -> R+1)
// (u1,v1,w1) + (u2,v2,w2) = (u1, v1^v2, w1) + (u1^u2, v2, w1) + (u2, v2, w1^w2)
static bool apply_plus_f2(F2Scheme& s, std::mt19937_64& rng) {
    int R = s.rank();
    if (R < 2) return false;
    int i = (int)(rng() % R);
    int j = (int)(rng() % (R - 1));
    if (j >= i) ++j;
    int perm = (int)(rng() % 3);
    int m0 = perm, m1 = (perm + 1) % 3, m2 = (perm + 2) % 3;
    F2Term a = s.t[i], b = s.t[j];
    F2Term t1 = a, t2 = b, t3 = b;
    t1.f[m1] = a.f[m1] ^ b.f[m1];
    t2.f[m0] = a.f[m0] ^ b.f[m0];
    t2.f[m2] = a.f[m2];
    t3.f[m2] = a.f[m2] ^ b.f[m2];
    if (!t1.f[m1] || !t2.f[m0] || !t3.f[m2]) return false;
    s.t[i] = t1;
    s.t[j] = t2;
    s.t.push_back(t3);
    return true;
}

// Fast bitwise GL_3(F_2) Elementary Sandwich Shear preserving <3,3,3> mod 2!
static void apply_gl3_shear_f2(F2Scheme& s, int space, int i, int j) {
    for (auto& x : s.t) {
        if (space == 0) {
            // U row j ^= row i; W row i ^= row j
            uint16_t u = x.f[0], w = x.f[2];
            uint16_t u_ri = (u >> (i * 3)) & 7u;
            uint16_t w_rj = (w >> (j * 3)) & 7u;
            x.f[0] = u ^ (uint16_t)(u_ri << (j * 3));
            x.f[2] = w ^ (uint16_t)(w_rj << (i * 3));
        } else if (space == 1) {
            // U col i ^= col j; V row j ^= row i
            uint16_t u = x.f[0], v = x.f[1];
            uint16_t u_cj = ((u >> j) & 1u) | (((u >> (3 + j)) & 1u) << 3) | (((u >> (6 + j)) & 1u) << 6);
            uint16_t v_ri = (v >> (i * 3)) & 7u;
            x.f[0] = u ^ (uint16_t)(u_cj << i);
            x.f[1] = v ^ (uint16_t)(v_ri << (j * 3));
        } else {
            // V col i ^= col j; W col j ^= col i
            uint16_t v = x.f[1], w = x.f[2];
            uint16_t v_cj = ((v >> j) & 1u) | (((v >> (3 + j)) & 1u) << 3) | (((v >> (6 + j)) & 1u) << 6);
            uint16_t w_ci = ((w >> i) & 1u) | (((w >> (3 + i)) & 1u) << 3) | (((w >> (6 + i)) & 1u) << 6);
            x.f[1] = v ^ (uint16_t)(v_cj << i);
            x.f[2] = w ^ (uint16_t)(w_ci << j);
        }
    }
}

static void greedy_gl3_polish_f2(F2Scheme& s) {
    bool improved = true;
    while (improved) {
        improved = false;
        int best_sp = s.support();
        int b_space = -1, b_i = -1, b_j = -1;
        for (int sp = 0; sp < 3; ++sp) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    if (i == j) continue;
                    F2Scheme tmp = s;
                    apply_gl3_shear_f2(tmp, sp, i, j);
                    int nsp = tmp.support();
                    if (nsp < best_sp) { best_sp = nsp; b_space = sp; b_i = i; b_j = j; }
                }
            }
        }
        if (b_space >= 0) {
            apply_gl3_shear_f2(s, b_space, b_i, b_j);
            improved = true;
        }
    }
}

// ============================================================================
// EXACT CHARACTERISTIC-0 Z SCHEME
// ============================================================================
struct ZTerm {
    std::array<int8_t, 9> f[3]; // f[0]=u, f[1]=v, f[2]=w
};

struct ZScheme {
    std::vector<ZTerm> t;
    int rank() const { return (int)t.size(); }
    int support() const {
        int s = 0;
        for (const auto& x : t)
            for (int m = 0; m < 3; ++m)
                for (int k = 0; k < 9; ++k) s += (x.f[m][k] != 0);
        return s;
    }
    int max_abs() const {
        int mx = 0;
        for (const auto& x : t)
            for (int m = 0; m < 3; ++m)
                for (int k = 0; k < 9; ++k) mx = std::max(mx, std::abs((int)x.f[m][k]));
        return mx;
    }
    int naive_adds() const {
        int a = 0;
        for (const auto& x : t) {
            int cu = 0, cv = 0;
            for (int k = 0; k < 9; ++k) { cu += (x.f[0][k] != 0); cv += (x.f[1][k] != 0); }
            if (cu > 0) a += cu - 1;
            if (cv > 0) a += cv - 1;
        }
        for (int c = 0; c < 9; ++c) {
            int cw = 0;
            for (const auto& x : t) cw += (x.f[2][c] != 0);
            if (cw > 0) a += cw - 1;
        }
        return a;
    }
};

static void canonicalize_zterm(ZTerm& x) {
    // Make first nonzero of u and v positive by absorbing sign into w
    for (int m = 0; m < 2; ++m) {
        for (int k = 0; k < 9; ++k) {
            if (x.f[m][k] != 0) {
                if (x.f[m][k] < 0) {
                    for (int j = 0; j < 9; ++j) {
                        x.f[m][j] = (int8_t)(-x.f[m][j]);
                        x.f[2][j] = (int8_t)(-x.f[2][j]);
                    }
                }
                break;
            }
        }
    }
}

static bool verify_z(const ZScheme& s) {
    for (int a = 0; a < 9; ++a)
        for (int b = 0; b < 9; ++b)
            for (int c = 0; c < 9; ++c) {
                int sum = 0;
                for (const auto& x : s.t) sum += (int)x.f[0][a] * (int)x.f[1][b] * (int)x.f[2][c];
                if (sum != T_val(a, b, c)) return false;
            }
    return true;
}

// Verify over noncommutative 2x2 integer block matrices (A, B in M_3(M_2(Z)))!
static bool verify_z_noncommutative(const ZScheme& s, int trials, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> dist(-5, 5);
    using Mat2 = std::array<int, 4>;
    auto add2 = [](const Mat2& x, const Mat2& y, int coeff) -> Mat2 {
        return {x[0] + coeff * y[0], x[1] + coeff * y[1], x[2] + coeff * y[2], x[3] + coeff * y[3]};
    };
    auto mul2 = [](const Mat2& x, const Mat2& y) -> Mat2 {
        return {x[0]*y[0] + x[1]*y[2], x[0]*y[1] + x[1]*y[3],
                x[2]*y[0] + x[3]*y[2], x[2]*y[1] + x[3]*y[3]};
    };
    for (int tr = 0; tr < trials; ++tr) {
        std::array<Mat2, 9> A, B, C{}, Ref{};
        for (int i = 0; i < 9; ++i)
            for (int q = 0; q < 4; ++q) { A[i][q] = dist(rng); B[i][q] = dist(rng); }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    Ref[i*3+j] = add2(Ref[i*3+j], mul2(A[i*3+k], B[k*3+j]), 1);
        for (const auto& x : s.t) {
            Mat2 uA{0,0,0,0}, vB{0,0,0,0};
            for (int a = 0; a < 9; ++a) if (x.f[0][a]) uA = add2(uA, A[a], x.f[0][a]);
            for (int b = 0; b < 9; ++b) if (x.f[1][b]) vB = add2(vB, B[b], x.f[1][b]);
            Mat2 prod = mul2(uA, vB); // ORDER MATTERS: uA * vB!
            for (int c = 0; c < 9; ++c) if (x.f[2][c]) C[c] = add2(C[c], prod, x.f[2][c]);
        }
        if (C != Ref) return false;
    }
    return true;
}

// ============================================================================
// ULTRA-FAST EXACT F_2 -> {-1, 0, +1} Z SIGN LIFTER
// Converts all |S_{a,b,c}| in {1, 2} constraints to F_2 linear XOR equations,
// solves by Gaussian elimination in <0.1 ms, then backtracks on remaining free
// variables against |S_{a,b,c}| >= 3 exact integer constraints!
// ============================================================================
struct NonlinEq {
    int target; // 0 or 1
    int deg;
    std::array<std::array<int, 3>, 8> prod_vars; // up to 8 terms, each a triple of var ids (or -1 if fixed +1)
};

static bool lift_f2_to_z(const F2Scheme& f2, ZScheme& out_z, uint64_t max_bt_nodes = 40000) {
    int R = f2.rank();
    // Assign variable index to each nonzero entry, fixing first nonzero of u_r and v_r to +1 (bit=0)
    int var_id[30][3][9];
    std::memset(var_id, -1, sizeof(var_id));
    int nvars = 0;
    for (int r = 0; r < R; ++r) {
        for (int m = 0; m < 3; ++m) {
            bool first_fixed = (m < 2);
            for (int k = 0; k < 9; ++k) {
                if ((f2.t[r].f[m] >> k) & 1) {
                    if (first_fixed) {
                        var_id[r][m][k] = -2; // fixed to +1 (sign bit 0)
                        first_fixed = false;
                    } else {
                        var_id[r][m][k] = nvars++;
                    }
                }
            }
        }
    }
    if (nvars > 250) return false; // guard bitset width (4 uint64 = 256 bits)

    // Bitset row of 256 bits (bits 0..nvars-1 + rhs bit at 255)
    struct Row { uint64_t w[4] = {0, 0, 0, 0}; };
    auto set_bit = [](Row& row, int b) { row.w[b >> 6] ^= (1ULL << (b & 63)); };
    auto get_bit = [](const Row& row, int b) -> int { return (int)((row.w[b >> 6] >> (b & 63)) & 1ULL); };
    auto xor_row = [](Row& a, const Row& b) {
        a.w[0] ^= b.w[0]; a.w[1] ^= b.w[1]; a.w[2] ^= b.w[2]; a.w[3] ^= b.w[3];
    };

    std::vector<Row> basis(nvars);
    std::vector<bool> has_pivot(nvars, false);
    std::vector<NonlinEq> nonlin;
    nonlin.reserve(128);

    auto add_lin_eq = [&](Row row) -> bool {
        for (int v = 0; v < nvars; ++v) {
            if (get_bit(row, v)) {
                if (has_pivot[v]) {
                    xor_row(row, basis[v]);
                } else {
                    basis[v] = row;
                    has_pivot[v] = true;
                    return true;
                }
            }
        }
        return get_bit(row, 255) == 0; // 0 == rhs
    };

    for (int a = 0; a < 9; ++a) {
        for (int b = 0; b < 9; ++b) {
            for (int c = 0; c < 9; ++c) {
                int hit[30], nh = 0;
                for (int r = 0; r < R; ++r) {
                    if (((f2.t[r].f[0] >> a) & 1) &&
                        ((f2.t[r].f[1] >> b) & 1) &&
                        ((f2.t[r].f[2] >> c) & 1)) {
                        hit[nh++] = r;
                    }
                }
                int tv = T_val(a, b, c);
                if ((nh & 1) != tv) return false; // shouldn't happen on valid F2 scheme
                if (nh == 0) continue;
                if (nh == 1) {
                    // prod = +1 => sum of sign bits = 0 (mod 2)
                    Row row;
                    int r = hit[0];
                    int v0 = var_id[r][0][a], v1 = var_id[r][1][b], v2 = var_id[r][2][c];
                    if (v0 >= 0) set_bit(row, v0);
                    if (v1 >= 0) set_bit(row, v1);
                    if (v2 >= 0) set_bit(row, v2);
                    if (!add_lin_eq(row)) return false;
                } else if (nh == 2) {
                    // prod1 + prod2 = 0 => prod1 = -prod2 => sum of all 6 sign bits = 1 (mod 2)
                    Row row;
                    for (int h = 0; h < 2; ++h) {
                        int r = hit[h];
                        int v0 = var_id[r][0][a], v1 = var_id[r][1][b], v2 = var_id[r][2][c];
                        if (v0 >= 0) set_bit(row, v0);
                        if (v1 >= 0) set_bit(row, v1);
                        if (v2 >= 0) set_bit(row, v2);
                    }
                    set_bit(row, 255); // rhs = 1
                    if (!add_lin_eq(row)) return false;
                } else {
                    if (nh > 8) return false;
                    NonlinEq eq;
                    eq.target = tv;
                    eq.deg = nh;
                    for (int h = 0; h < nh; ++h) {
                        int r = hit[h];
                        eq.prod_vars[h] = {var_id[r][0][a], var_id[r][1][b], var_id[r][2][c]};
                    }
                    nonlin.push_back(eq);
                }
            }
        }
    }

    // Back-substitute pivots into reduced row echelon form (RREF)
    for (int v = nvars - 1; v >= 0; --v) {
        if (!has_pivot[v]) continue;
        for (int u = 0; u < v; ++u) {
            if (has_pivot[u] && get_bit(basis[u], v)) xor_row(basis[u], basis[v]);
        }
    }

    // Collect free variables
    std::vector<int> free_vars;
    int var_to_free[256];
    std::memset(var_to_free, -1, sizeof(var_to_free));
    for (int v = 0; v < nvars; ++v) {
        if (!has_pivot[v]) {
            var_to_free[v] = (int)free_vars.size();
            free_vars.push_back(v);
        }
    }
    int nfree = (int)free_vars.size();
    if (nfree > 62) return false; // guard mask width

    // Express every variable v as: x_v = const_bit[v] ^ popcnt(dep_mask[v] & free_assign)
    std::vector<uint64_t> dep_mask(nvars, 0);
    std::vector<uint8_t> const_bit(nvars, 0);
    for (int v = 0; v < nvars; ++v) {
        if (!has_pivot[v]) {
            dep_mask[v] = 1ULL << var_to_free[v];
            const_bit[v] = 0;
        } else {
            const_bit[v] = (uint8_t)get_bit(basis[v], 255);
            uint64_t mask = 0;
            for (int f = 0; f < nfree; ++f) {
                if (get_bit(basis[v], free_vars[f])) mask |= (1ULL << f);
            }
            dep_mask[v] = mask;
        }
    }

    // Express each nonlinear equation's product signs directly as (mask, cbit) over free_vars!
    struct FastEq {
        int target;
        int deg;
        uint64_t all_mask;
        std::array<uint64_t, 8> pmask;
        std::array<uint8_t, 8> pcbit;
    };
    std::vector<FastEq> feqs;
    feqs.reserve(nonlin.size());
    for (const auto& eq : nonlin) {
        FastEq fe;
        fe.target = eq.target;
        fe.deg = eq.deg;
        fe.all_mask = 0;
        for (int h = 0; h < eq.deg; ++h) {
            uint64_t pm = 0;
            uint8_t cb = 0;
            for (int m = 0; m < 3; ++m) {
                int vid = eq.prod_vars[h][m];
                if (vid >= 0) { pm ^= dep_mask[vid]; cb ^= const_bit[vid]; }
            }
            fe.pmask[h] = pm;
            fe.pcbit[h] = cb;
            fe.all_mask |= pm;
        }
        // Immediate check if all_mask == 0
        if (fe.all_mask == 0) {
            int sum = 0;
            for (int h = 0; h < fe.deg; ++h) sum += fe.pcbit[h] ? -1 : 1;
            if (sum != fe.target) return false;
        } else {
            feqs.push_back(fe);
        }
    }

    // Order free variables that actually appear in feqs by highest frequency first
    uint64_t used_free = 0;
    int freq[64] = {0};
    for (const auto& fe : feqs) {
        used_free |= fe.all_mask;
        for (int f = 0; f < nfree; ++f) if ((fe.all_mask >> f) & 1ULL) freq[f]++;
    }
    std::vector<int> order;
    for (int f = 0; f < nfree; ++f) if ((used_free >> f) & 1ULL) order.push_back(f);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return freq[a] > freq[b]; });

    // For each depth d, record which equations become checkable (or partially prunable)
    int D = (int)order.size();
    std::vector<uint64_t> assigned_prefix(D + 1, 0);
    for (int d = 0; d < D; ++d) assigned_prefix[d + 1] = assigned_prefix[d] | (1ULL << order[d]);

    // Bucket equations by the depth at which ALL their free vars are assigned, AND partial bounds
    std::vector<std::vector<int>> eqs_at_depth(D + 1);
    for (int ei = 0; ei < (int)feqs.size(); ++ei) {
        int last_d = 0;
        for (int d = 0; d < D; ++d) {
            if ((feqs[ei].all_mask >> order[d]) & 1ULL) last_d = d + 1;
        }
        eqs_at_depth[last_d].push_back(ei);
    }

    uint64_t solved_free = 0;
    bool found = false;
    uint64_t nodes = 0;

    auto check_partial = [&](uint64_t assign, uint64_t known) -> bool {
        for (const auto& fe : feqs) {
            if ((fe.all_mask & known) == 0) continue;
            int sum = 0, rem = 0;
            for (int h = 0; h < fe.deg; ++h) {
                if ((fe.pmask[h] & ~known) == 0) {
                    int bit = fe.pcbit[h] ^ (__builtin_parityll(fe.pmask[h] & assign));
                    sum += bit ? -1 : 1;
                } else {
                    rem++;
                }
            }
            if (std::abs(sum - fe.target) > rem) return false;
        }
        return true;
    };

    auto dfs = [&](auto&& self, int d, uint64_t assign) -> void {
        if (found) return;
        if (++nodes > max_bt_nodes) return;
        uint64_t known = assigned_prefix[d];
        for (int ei : eqs_at_depth[d]) {
            const auto& fe = feqs[ei];
            int sum = 0;
            for (int h = 0; h < fe.deg; ++h) {
                int bit = fe.pcbit[h] ^ (__builtin_parityll(fe.pmask[h] & assign));
                sum += bit ? -1 : 1;
            }
            if (sum != fe.target) return;
        }
        if (d > 0 && d < D && !check_partial(assign, known)) return;
        if (d == D) {
            solved_free = assign;
            found = true;
            return;
        }
        int f = order[d];
        self(self, d + 1, assign);
        if (!found) self(self, d + 1, assign | (1ULL << f));
    };

    dfs(dfs, 0, 0ULL);
    if (!found) return false;

    // Reconstruct exact ZScheme
    out_z.t.assign(R, ZTerm{});
    for (int r = 0; r < R; ++r) {
        for (int m = 0; m < 3; ++m) {
            out_z.t[r].f[m].fill(0);
            for (int k = 0; k < 9; ++k) {
                int vid = var_id[r][m][k];
                if (vid == -2) {
                    out_z.t[r].f[m][k] = 1;
                } else if (vid >= 0) {
                    int bit = const_bit[vid] ^ (__builtin_parityll(dep_mask[vid] & solved_free));
                    out_z.t[r].f[m][k] = bit ? -1 : 1;
                }
            }
        }
        canonicalize_zterm(out_z.t[r]);
    }
    return verify_z(out_z);
}

// ============================================================================
// CHARACTERISTIC-0 TERNARY Z FLIP-GRAPH (SUPPORT & ADDITION OPTIMIZATION)
// ============================================================================
static bool reduce_z(ZScheme& s, int bound) {
    bool reduced = false;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = (int)s.t.size() - 1; i >= 0; --i) {
            bool zero = false;
            for (int m = 0; m < 3; ++m) {
                bool z = true;
                for (int k = 0; k < 9; ++k) if (s.t[i].f[m][k] != 0) { z = false; break; }
                if (z) { zero = true; break; }
            }
            if (zero) { s.t[i] = s.t.back(); s.t.pop_back(); changed = true; reduced = true; }
        }
        int R = (int)s.t.size();
        for (int i = 0; i < R && !changed; ++i) {
            for (int j = i + 1; j < R && !changed; ++j) {
                for (int m = 0; m < 3; ++m) {
                    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                    // Check if f[m1] and f[m2] are proportional (+1 or -1)
                    auto rel = [](const std::array<int8_t,9>& a, const std::array<int8_t,9>& b) -> int {
                        bool eq = true, neg = true;
                        for (int k = 0; k < 9; ++k) {
                            if (a[k] != b[k]) eq = false;
                            if (a[k] != -b[k]) neg = false;
                        }
                        if (eq) return 1;
                        if (neg) return -1;
                        return 0;
                    };
                    int s1 = rel(s.t[i].f[m1], s.t[j].f[m1]);
                    int s2 = rel(s.t[i].f[m2], s.t[j].f[m2]);
                    if (s1 != 0 && s2 != 0) {
                        int sgn = s1 * s2;
                        std::array<int8_t, 9> nw;
                        bool ok = true;
                        for (int k = 0; k < 9; ++k) {
                            int v = (int)s.t[i].f[m][k] + sgn * (int)s.t[j].f[m][k];
                            if (std::abs(v) > bound) { ok = false; break; }
                            nw[k] = (int8_t)v;
                        }
                        if (ok) {
                            s.t[i].f[m] = nw;
                            canonicalize_zterm(s.t[i]);
                            s.t[j] = s.t.back(); s.t.pop_back();
                            changed = true; reduced = true; break;
                        }
                    }
                }
            }
        }
    }
    return reduced;
}

struct ZFlip {
    int i, j, mode, choice, sgn;
    std::array<int8_t, 9> va, vb;
    int delta_supp;
};

static void collect_z_flips(const ZScheme& s, int bound, std::vector<ZFlip>& out) {
    out.clear();
    int R = s.rank();
    auto nnz = [](const std::array<int8_t, 9>& a) {
        int c = 0; for (int k = 0; k < 9; ++k) c += (a[k] != 0); return c;
    };
    for (int i = 0; i < R; ++i) {
        for (int j = i + 1; j < R; ++j) {
            for (int mode = 0; mode < 3; ++mode) {
                int sgn = 0;
                bool eq = true, neg = true;
                for (int k = 0; k < 9; ++k) {
                    if (s.t[i].f[mode][k] != s.t[j].f[mode][k]) eq = false;
                    if (s.t[i].f[mode][k] != -s.t[j].f[mode][k]) neg = false;
                }
                if (eq) sgn = 1; else if (neg) sgn = -1; else continue;
                int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
                // Choice 0: ti.m1 += sgn*tj.m1, tj.m2 -= sgn*ti.m2
                for (int dir : {-1, 1}) {
                    // Wait: exact algebraic identity for u_i = sgn * u_j:
                    // u_i x v_i x w_i + u_j x v_j x w_j
                    //   choice 0 (dir=+1): v_i' = v_i + sgn*v_j, w_j' = w_j - sgn*w_i
                    //   choice 1 (dir=-1): v_j' = v_j + sgn*v_i, w_i' = w_i - sgn*w_j
                    std::array<int8_t, 9> va, vb;
                    bool ok = true;
                    if (dir == 1) {
                        for (int k = 0; k < 9; ++k) {
                            int a = (int)s.t[i].f[m1][k] + sgn * (int)s.t[j].f[m1][k];
                            int b = (int)s.t[j].f[m2][k] - sgn * (int)s.t[i].f[m2][k];
                            if (std::abs(a) > bound || std::abs(b) > bound) { ok = false; break; }
                            va[k] = (int8_t)a; vb[k] = (int8_t)b;
                        }
                        if (ok) {
                            int ds = (nnz(va) + nnz(vb)) - (nnz(s.t[i].f[m1]) + nnz(s.t[j].f[m2]));
                            out.push_back({i, j, mode, 0, sgn, va, vb, ds});
                        }
                    } else {
                        for (int k = 0; k < 9; ++k) {
                            int a = (int)s.t[j].f[m1][k] + sgn * (int)s.t[i].f[m1][k];
                            int b = (int)s.t[i].f[m2][k] - sgn * (int)s.t[j].f[m2][k];
                            if (std::abs(a) > bound || std::abs(b) > bound) { ok = false; break; }
                            va[k] = (int8_t)a; vb[k] = (int8_t)b;
                        }
                        if (ok) {
                            int ds = (nnz(va) + nnz(vb)) - (nnz(s.t[j].f[m1]) + nnz(s.t[i].f[m2]));
                            out.push_back({i, j, mode, 1, sgn, va, vb, ds});
                        }
                    }
                }
            }
        }
    }
}

static void apply_z_flip(ZScheme& s, const ZFlip& fl) {
    int m1 = (fl.mode + 1) % 3, m2 = (fl.mode + 2) % 3;
    if (fl.choice == 0) {
        s.t[fl.i].f[m1] = fl.va;
        s.t[fl.j].f[m2] = fl.vb;
    } else {
        s.t[fl.j].f[m1] = fl.va;
        s.t[fl.i].f[m2] = fl.vb;
    }
    canonicalize_zterm(s.t[fl.i]);
    canonicalize_zterm(s.t[fl.j]);
}

// ============================================================================
// 6-FOLD TENSOR AUTOMORPHISMS (CYCLIC + TRANSPOSE)
// Preserves <3,3,3> exactness while cycling U, V, W roles!
// Note: T(A, B, C) = tr(A B C^T). With C_out = A*B, W encodes C directly (not C^T),
// so W_tr = transpose(W). Cyclic shift: (U, V, W_tr) -> (V, W_tr, U) =>
// new U' = V, new V' = W_tr, new W' = U_tr!
// ============================================================================
static std::array<int8_t, 9> transpose3(const std::array<int8_t, 9>& a) {
    std::array<int8_t, 9> r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i*3+j] = a[j*3+i];
    return r;
}

static ZScheme apply_automorphism(const ZScheme& s, int id) {
    // id in 0..5: 3 cyclic shifts x 2 transpose orientations
    ZScheme out = s;
    int cyc = id % 3;
    bool tr = (id >= 3);
    for (auto& x : out.t) {
        auto U = x.f[0], V = x.f[1], Wtr = transpose3(x.f[2]);
        std::array<int8_t, 9> nU, nV, nWtr;
        if (cyc == 0) { nU = U; nV = V; nWtr = Wtr; }
        else if (cyc == 1) { nU = V; nV = Wtr; nWtr = U; }
        else { nU = Wtr; nV = U; nWtr = V; }
        if (tr) {
            // (A*B)^T = B^T * A^T => swap U and V and transpose all three
            auto tU = transpose3(nV);
            auto tV = transpose3(nU);
            auto tWtr = transpose3(nWtr);
            nU = tU; nV = tV; nWtr = tWtr;
        }
        x.f[0] = nU; x.f[1] = nV; x.f[2] = transpose3(nWtr);
        canonicalize_zterm(x);
    }
    return out;
}

// ============================================================================
// MULTI-START RANDOMIZED GREEDY INTERSECTION CSE (MARTENSSON-WAGNER STYLE)
// Directly builds and verifies an executable x +- y Straight-Line Program (SLP)
// for any matrix M (rows x cols, entries in {-1, 0, +1})!
// ============================================================================
struct SlpOp {
    int a, b, sign; // out = var[a] + sign * var[b] (sign in {+1, -1})
};

struct MatrixSlp {
    int n_in, n_out;
    std::vector<SlpOp> ops;
    std::vector<int> out_idx;  // variable index for each output row
    std::vector<int> out_sign; // +1 or -1
    int adds() const { return (int)ops.size(); }
};

static MatrixSlp cse_optimize_matrix(const std::vector<std::vector<int>>& M_orig, int restarts, uint64_t seed) {
    int nrows = (int)M_orig.size();
    int ncols = (int)M_orig[0].size();
    std::mt19937_64 rng(seed);
    MatrixSlp best;
    int best_adds = 1e9;

    for (int rep = 0; rep < restarts; ++rep) {
        // Working matrix: rows are linear combinations of current variables (initially 0..ncols-1)
        std::vector<std::vector<int>> mat = M_orig;
        int cur_vars = ncols;
        std::vector<SlpOp> ops;

        // Iterative pair extraction: find pair (c1, c2, sgn in {+1,-1}) occurring most often across rows
        while (true) {
            int best_cnt = 1;
            struct PairCand { int c1, c2, sgn; };
            std::vector<PairCand> best_cands;

            // Only scan active columns (those with >= 2 nonzeros)
            std::vector<int> active;
            for (int c = 0; c < cur_vars; ++c) {
                int cnt = 0;
                for (int r = 0; r < nrows; ++r) if (mat[r][c] != 0) cnt++;
                if (cnt >= 2) active.push_back(c);
            }

            for (size_t i = 0; i < active.size(); ++i) {
                int c1 = active[i];
                for (size_t j = i + 1; j < active.size(); ++j) {
                    int c2 = active[j];
                    int cnt_same = 0, cnt_diff = 0;
                    for (int r = 0; r < nrows; ++r) {
                        int a = mat[r][c1], b = mat[r][c2];
                        if (a && b) {
                            if (a == b) cnt_same++;
                            else if (a == -b) cnt_diff++;
                        }
                    }
                    if (cnt_same > best_cnt) {
                        best_cnt = cnt_same;
                        best_cands.clear();
                        best_cands.push_back({c1, c2, 1});
                    } else if (cnt_same == best_cnt && best_cnt >= 2) {
                        best_cands.push_back({c1, c2, 1});
                    }
                    if (cnt_diff > best_cnt) {
                        best_cnt = cnt_diff;
                        best_cands.clear();
                        best_cands.push_back({c1, c2, -1});
                    } else if (cnt_diff == best_cnt && best_cnt >= 2) {
                        best_cands.push_back({c1, c2, -1});
                    }
                }
            }

            if (best_cnt < 2) break;
            // On rep==0 pick deterministic top pair; on exploratory reps occasionally pick a
            // near-best pair (best_cnt - 1) to escape greedy CSE local traps (Martensson-Wagner trick)
            PairCand pick = best_cands[rep == 0 ? 0 : (rng() % best_cands.size())];
            if (rep > 0 && best_cnt >= 3 && (rng() % 100) < 22) {
                std::vector<PairCand> sub_cands;
                for (size_t i = 0; i < active.size(); ++i) {
                    int c1 = active[i];
                    for (size_t j = i + 1; j < active.size(); ++j) {
                        int c2 = active[j];
                        int cs = 0, cd = 0;
                        for (int r = 0; r < nrows; ++r) {
                            int a = mat[r][c1], b = mat[r][c2];
                            if (a && b) { if (a == b) cs++; else if (a == -b) cd++; }
                        }
                        if (cs == best_cnt - 1) sub_cands.push_back({c1, c2, 1});
                        if (cd == best_cnt - 1) sub_cands.push_back({c1, c2, -1});
                    }
                }
                if (!sub_cands.empty()) pick = sub_cands[rng() % sub_cands.size()];
            }
            int nv = cur_vars++;
            ops.push_back({pick.c1, pick.c2, pick.sgn});
            for (int r = 0; r < nrows; ++r) {
                mat[r].push_back(0);
                int a = mat[r][pick.c1], b = mat[r][pick.c2];
                if (a != 0 && b == pick.sgn * a) {
                    mat[r][pick.c1] = 0;
                    mat[r][pick.c2] = 0;
                    mat[r][nv] = a;
                }
            }
        }

        // Finish remaining nonzeros per row directly
        int base_cols = cur_vars;
        std::vector<int> out_idx(nrows, 0), out_sign(nrows, 1);
        for (int r = 0; r < nrows; ++r) {
            std::vector<std::pair<int, int>> nz;
            for (int c = 0; c < base_cols; ++c) if (mat[r][c] != 0) nz.push_back({c, mat[r][c]});
            if (nz.empty()) { out_idx[r] = -1; out_sign[r] = 1; continue; }
            int cur_v = nz[0].first;
            int cur_s = nz[0].second;
            for (size_t k = 1; k < nz.size(); ++k) {
                int c = nz[k].first, s = nz[k].second;
                int nv = cur_vars++;
                if (cur_s == 1) {
                    ops.push_back({cur_v, c, s});
                    cur_v = nv; cur_s = 1;
                } else {
                    if (s == 1) {
                        ops.push_back({c, cur_v, -1});
                        cur_v = nv; cur_s = 1;
                    } else {
                        ops.push_back({cur_v, c, 1});
                        cur_v = nv; cur_s = -1;
                    }
                }
            }
            out_idx[r] = cur_v;
            out_sign[r] = cur_s;
        }

        if ((int)ops.size() < best_adds) {
            best_adds = (int)ops.size();
            best = {ncols, nrows, std::move(ops), std::move(out_idx), std::move(out_sign)};
        }
    }
    return best;
}

// Exact Linear Circuit Transposition: converts an executable SLP for M^T (n_out x n_in)
// into a directly executable SLP for M (n_in x n_out)!
static MatrixSlp transpose_slp(const MatrixSlp& fwd) {
    int n_in_T = fwd.n_in;    // 9
    int n_out_T = fwd.n_out;  // R = 23
    int K = (int)fwd.ops.size();
    int total_fwd = n_in_T + K;

    // Collect incoming (src_var_in_transposed_circuit, sign) edges for each fwd node
    std::vector<std::vector<std::pair<int, int>>> incoming(total_fwd);
    for (int r = 0; r < n_out_T; ++r) {
        if (fwd.out_idx[r] >= 0) {
            incoming[fwd.out_idx[r]].push_back({r, fwd.out_sign[r]});
        }
    }

    int cur_vars = n_out_T; // inputs 0..R-1
    std::vector<SlpOp> ops;
    std::vector<int> node_var(total_fwd, -1);
    std::vector<int> node_sgn(total_fwd, 1);

    // Traverse fwd nodes in reverse topological order: n_in_T + K - 1 down to 0
    for (int v = total_fwd - 1; v >= 0; --v) {
        const auto& inc = incoming[v];
        if (inc.empty()) continue;
        int cv = inc[0].first, cs = inc[0].second;
        for (size_t k = 1; k < inc.size(); ++k) {
            int iv = inc[k].first, is = inc[k].second;
            int nv = cur_vars++;
            if (cs == 1) {
                ops.push_back({cv, iv, is});
                cv = nv; cs = 1;
            } else {
                if (is == 1) { ops.push_back({iv, cv, -1}); cv = nv; cs = 1; }
                else         { ops.push_back({cv, iv, 1});  cv = nv; cs = -1; }
            }
        }
        node_var[v] = cv;
        node_sgn[v] = cs;
        if (v >= n_in_T) {
            const auto& op = fwd.ops[v - n_in_T];
            incoming[op.a].push_back({cv, cs});
            incoming[op.b].push_back({cv, cs * op.sign});
        }
    }

    std::vector<int> out_idx(n_in_T, -1), out_sign(n_in_T, 1);
    for (int c = 0; c < n_in_T; ++c) {
        out_idx[c] = node_var[c];
        out_sign[c] = node_sgn[c];
    }
    return {n_out_T, n_in_T, std::move(ops), std::move(out_idx), std::move(out_sign)};
}

// Exact GL_3(Z) Elementary Sandwich Shear preserving <3,3,3> exactness!
// space: 0=P (A_rows/C_rows), 1=Q (A_cols/B_rows), 2=R (B_cols/C_cols)
static bool try_gl3_shear_z(const ZScheme& s, int space, int i, int j, int sgn, int bound, ZScheme& out) {
    out = s;
    for (auto& x : out.t) {
        if (space == 0) {
            // U row j += sgn * row i; W row i -= sgn * row j
            for (int c = 0; c < 3; ++c) {
                int uval = (int)x.f[0][j*3+c] + sgn * (int)x.f[0][i*3+c];
                int wval = (int)x.f[2][i*3+c] - sgn * (int)x.f[2][j*3+c];
                if (std::abs(uval) > bound || std::abs(wval) > bound) return false;
                x.f[0][j*3+c] = (int8_t)uval;
                x.f[2][i*3+c] = (int8_t)wval;
            }
        } else if (space == 1) {
            // U col i -= sgn * col j; V row j += sgn * row i
            for (int c = 0; c < 3; ++c) {
                int uval = (int)x.f[0][c*3+i] - sgn * (int)x.f[0][c*3+j];
                int vval = (int)x.f[1][j*3+c] + sgn * (int)x.f[1][i*3+c];
                if (std::abs(uval) > bound || std::abs(vval) > bound) return false;
                x.f[0][c*3+i] = (int8_t)uval;
                x.f[1][j*3+c] = (int8_t)vval;
            }
        } else {
            // V col i -= sgn * col j; W col j += sgn * col i
            for (int c = 0; c < 3; ++c) {
                int vval = (int)x.f[1][c*3+i] - sgn * (int)x.f[1][c*3+j];
                int wval = (int)x.f[2][c*3+j] + sgn * (int)x.f[2][c*3+i];
                if (std::abs(vval) > bound || std::abs(wval) > bound) return false;
                x.f[1][c*3+i] = (int8_t)vval;
                x.f[2][c*3+j] = (int8_t)wval;
            }
        }
        canonicalize_zterm(x);
    }
    return true;
}

static void greedy_gl3_polish_z(ZScheme& s, int bound) {
    bool improved = true;
    while (improved) {
        improved = false;
        int best_sp = s.support();
        ZScheme best_s = s;
        for (int sp = 0; sp < 3; ++sp) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    if (i == j) continue;
                    for (int sgn : {-1, 1}) {
                        ZScheme cand;
                        if (try_gl3_shear_z(s, sp, i, j, sgn, bound, cand)) {
                            int csp = cand.support();
                            if (csp < best_sp) {
                                best_sp = csp;
                                best_s = std::move(cand);
                                improved = true;
                            }
                        }
                    }
                }
            }
        }
        if (improved) s = std::move(best_s);
    }
}

static bool verify_matrix_slp(const std::vector<std::vector<int>>& M_orig, const MatrixSlp& slp) {
    int nrows = (int)M_orig.size(), ncols = (int)M_orig[0].size();
    std::mt19937_64 rng(777);
    std::uniform_int_distribution<int> dist(-9, 9);
    for (int tr = 0; tr < 30; ++tr) {
        std::vector<int64_t> vars(ncols + slp.ops.size(), 0);
        for (int c = 0; c < ncols; ++c) vars[c] = dist(rng);
        for (size_t i = 0; i < slp.ops.size(); ++i)
            vars[ncols + i] = vars[slp.ops[i].a] + slp.ops[i].sign * vars[slp.ops[i].b];
        for (int r = 0; r < nrows; ++r) {
            int64_t ref = 0;
            for (int c = 0; c < ncols; ++c) ref += M_orig[r][c] * vars[c];
            int64_t got = (slp.out_idx[r] < 0) ? 0 : (slp.out_sign[r] * vars[slp.out_idx[r]]);
            if (got != ref) return false;
        }
    }
    return true;
}

struct FullSlpResult {
    int total_adds = 999;
    int u_adds = 0, v_adds = 0, w_adds = 0;
    int best_auto = 0;
    bool verified = false;
    MatrixSlp u_slp, v_slp, w_slp;
};

static FullSlpResult optimize_scheme_slp(const ZScheme& s, int restarts_per_mat, uint64_t seed) {
    FullSlpResult best;
    for (int aid = 0; aid < 6; ++aid) {
        ZScheme sa = apply_automorphism(s, aid);
        int R = sa.rank();
        std::vector<std::vector<int>> MU(R, std::vector<int>(9, 0));
        std::vector<std::vector<int>> MV(R, std::vector<int>(9, 0));
        std::vector<std::vector<int>> MW(9, std::vector<int>(R, 0));
        std::vector<std::vector<int>> MWT(R, std::vector<int>(9, 0));
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < 9; ++k) {
                MU[r][k] = sa.t[r].f[0][k];
                MV[r][k] = sa.t[r].f[1][k];
                MW[k][r] = sa.t[r].f[2][k];
                MWT[r][k] = sa.t[r].f[2][k];
            }
        }
        auto su = cse_optimize_matrix(MU, restarts_per_mat, seed + aid * 31 + 1);
        auto sv = cse_optimize_matrix(MV, restarts_per_mat, seed + aid * 31 + 2);
        // Compute W BOTH directly (23->9) AND via Linear Circuit Transposition of W^T (9->23)!
        auto sw_direct = cse_optimize_matrix(MW, restarts_per_mat, seed + aid * 31 + 3);
        auto swt = cse_optimize_matrix(MWT, restarts_per_mat, seed + aid * 31 + 4);
        auto sw_trans = transpose_slp(swt);
        auto sw = (sw_trans.adds() < sw_direct.adds() && verify_matrix_slp(MW, sw_trans))
                      ? std::move(sw_trans)
                      : std::move(sw_direct);

        int tot = su.adds() + sv.adds() + sw.adds();
        if (tot < best.total_adds) {
            bool ok = verify_matrix_slp(MU, su) && verify_matrix_slp(MV, sv) && verify_matrix_slp(MW, sw);
            best = {tot, su.adds(), sv.adds(), sw.adds(), aid, ok, std::move(su), std::move(sv), std::move(sw)};
        }
    }
    return best;
}

// ============================================================================
// MAIN FRONTIER ASSAULT
// ============================================================================
int main(int argc, char** argv) {
    double budget_sec = 45.0;
    if (argc > 1) budget_sec = std::atof(argv[1]);
    int threads = omp_get_max_threads();

    std::printf("===========================================================================\n");
    std::printf("  3x3 MATMUL RANK-23 FRONTIER ASSAULT (F_2->Z Gaussian Lift + Plus-Flips)\n");
    std::printf("  OpenMP Threads: %d | Phase-1 Search Budget: %.1f s\n", threads, budget_sec);
    std::printf("  Live 2026 Records: Support <= 138 (Sept 2026) | Additions <= 55 (July 2026)\n");
    std::printf("===========================================================================\n\n");
    std::fflush(stdout);

    auto t0 = std::chrono::steady_clock::now();

    std::atomic<uint64_t> total_f2_flips{0};
    std::atomic<uint64_t> f2_rank23_seen{0};
    std::atomic<uint64_t> lift_attempts{0};
    std::atomic<uint64_t> lift_successes{0};
    std::atomic<int> global_best_f2_supp{999};
    std::atomic<int> global_best_z_supp{999};
    std::atomic<int> global_best_rank{27};

    std::mutex pool_mtx;
    std::vector<ZScheme> z_elite; // Best lifted exact ternary Z Rank-23 schemes
    std::set<uint64_t> seen_hashes;

    auto hash_f2 = [](const F2Scheme& s) -> uint64_t {
        std::vector<uint64_t> ks;
        ks.reserve(s.t.size());
        for (const auto& x : s.t)
            ks.push_back(((uint64_t)x.f[0] << 20) | ((uint64_t)x.f[1] << 10) | (uint64_t)x.f[2]);
        std::sort(ks.begin(), ks.end());
        uint64_t h = 1469598103934665603ULL;
        for (auto v : ks) { h ^= v; h *= 1099511628211ULL; }
        return h;
    };

    // ------------------------------------------------------------------------
    // PHASE 1: Massive 4-Core Unbiased Collapse (27->23) + Sparsity-Biased
    //          R=23 Exploration + Instant Exact Gaussian F_2 -> Z Sign-Lifting!
    // ------------------------------------------------------------------------
    std::vector<F2Scheme> f2_r23_pool;
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(20261230ULL + (uint64_t)tid * 1000003ULL);

        struct Cand { int i, j, mode, choice, dsupp; };
        std::vector<Cand> cands;
        cands.reserve(512);

        F2Scheme cur = make_schoolbook_f2();
        F2Scheme best_r24 = cur;
        F2Scheme best_r23 = cur;
        int best_local_rank = 27;
        int best_local_supp = 999;
        uint64_t steps_in_walk = 0;
        uint64_t r23_stale = 0;
        uint64_t local_flips = 0;

        while (true) {
            if ((local_flips & 4095ULL) == 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= budget_sec) break;
            }

            int R = cur.rank();

            // Manage walk restarts cleanly:
            // - If R > 23 and walk has wandered > 40,000 steps without reaching 23, jump back to best_r24 or schoolbook
            // - If R == 23 and sparsity walk has gone stale > 12,000 steps, either harvest a fresh R=23 from schoolbook
            //   (for basin diversity!) or apply a Plus-move (23 -> 24) from best_r23!
            if (R > 23 && steps_in_walk > 40000) {
                if (best_local_rank == 24 && (rng() % 100) < 55) cur = best_r24;
                else cur = make_schoolbook_f2();
                steps_in_walk = 0;
                continue;
            }
            if (R == 23 && r23_stale > 12000) {
                int r = (int)(rng() % 100);
                if (r < 45) {
                    // Fresh independent collapse from schoolbook for topological diversity!
                    cur = make_schoolbook_f2();
                    best_local_rank = 27;
                    steps_in_walk = 0;
                    r23_stale = 0;
                    continue;
                } else if (r < 80) {
                    // Plus-move (23 -> 24) from our sparsest R=23 to hop to an adjacent basin!
                    cur = best_r23;
                    apply_plus_f2(cur, rng);
                    steps_in_walk = 0;
                    r23_stale = 0;
                    continue;
                } else {
                    // Restart sparsity descent from a random R=23 in global pool
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    if (!f2_r23_pool.empty()) {
                        cur = f2_r23_pool[rng() % f2_r23_pool.size()];
                        best_local_supp = cur.support();
                    }
                    r23_stale = 0;
                    continue;
                }
            }

            // Collect valid flips in F_2
            cands.clear();
            for (int i = 0; i < R; ++i) {
                for (int j = i + 1; j < R; ++j) {
                    for (int m = 0; m < 3; ++m) {
                        if (cur.t[i].f[m] == cur.t[j].f[m]) {
                            int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                            int old0 = popcnt16(cur.t[i].f[m1]) + popcnt16(cur.t[j].f[m2]);
                            int new0 = popcnt16(cur.t[i].f[m1] ^ cur.t[j].f[m1]) + popcnt16(cur.t[j].f[m2] ^ cur.t[i].f[m2]);
                            cands.push_back({i, j, m, 0, new0 - old0});
                            int old1 = popcnt16(cur.t[j].f[m1]) + popcnt16(cur.t[i].f[m2]);
                            int new1 = popcnt16(cur.t[j].f[m1] ^ cur.t[i].f[m1]) + popcnt16(cur.t[i].f[m2] ^ cur.t[j].f[m2]);
                            cands.push_back({i, j, m, 1, new1 - old1});
                        }
                    }
                }
            }

            if (cands.empty()) {
                cur = make_schoolbook_f2();
                steps_in_walk = 0;
                r23_stale = 0;
                continue;
            }

            // Selection policy:
            // - While R > 23: PURE UNBIASED RANDOM FLIPS (fast 27->23 collapse in ~5-50 ms!)
            // - Once R == 23: sparsity-biased annealing (mix of greedy support reduction + random escape!)
            int pick_idx = (int)(rng() % cands.size());
            if (R == 23) {
                int greed_pct = (tid % 2 == 0) ? 75 : 55; // half threads greedier, half more exploratory
                if ((int)(rng() % 100) < greed_pct) {
                    int best_k = pick_idx;
                    int best_d = cands[pick_idx].dsupp;
                    int samples = std::min<int>((int)cands.size(), 14);
                    for (int q = 0; q < samples; ++q) {
                        int k = (int)(rng() % cands.size());
                        if (cands[k].dsupp < best_d) { best_d = cands[k].dsupp; best_k = k; }
                    }
                    pick_idx = best_k;
                }
            }

            const auto& fl = cands[pick_idx];
            int m1 = (fl.mode + 1) % 3, m2 = (fl.mode + 2) % 3;
            if (fl.choice == 0) {
                cur.t[fl.i].f[m1] ^= cur.t[fl.j].f[m1];
                cur.t[fl.j].f[m2] ^= cur.t[fl.i].f[m2];
            } else {
                cur.t[fl.j].f[m1] ^= cur.t[fl.i].f[m1];
                cur.t[fl.i].f[m2] ^= cur.t[fl.j].f[m2];
            }
            ++local_flips;
            ++steps_in_walk;

            bool red = reduce_f2(cur);
            int rnow = cur.rank();

            if (rnow < best_local_rank) {
                best_local_rank = rnow;
                steps_in_walk = 0;
                if (rnow == 24) best_r24 = cur;
            }
            if (rnow < global_best_rank.load(std::memory_order_relaxed)) {
                global_best_rank.store(rnow, std::memory_order_relaxed);
                if (rnow <= 22) {
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    std::printf("\n*** BREAKTHROUGH: RANK %d FOUND OVER F_2! ***\n", rnow);
                    std::fflush(stdout);
                }
            }

            if (rnow == 23) {
                f2_rank23_seen.fetch_add(1, std::memory_order_relaxed);
                ++r23_stale;
                int sp = cur.support();
                if (red || sp < best_local_supp) {
                    greedy_gl3_polish_f2(cur);
                    sp = cur.support();
                    if (red || sp < best_local_supp) {
                        best_local_supp = sp;
                        best_r23 = cur;
                        r23_stale = 0;
                    }
                } else if ((r23_stale & 255ULL) == 0) {
                    // Exploratory GL_3(F_2) shear to jump across disconnected Flip-Graph islands!
                    F2Scheme sh = cur;
                    int sp_id = (int)(rng() % 3), ii = (int)(rng() % 3), jj = (ii + 1 + (int)(rng() % 2)) % 3;
                    apply_gl3_shear_f2(sh, sp_id, ii, jj);
                    greedy_gl3_polish_f2(sh);
                    if (sh.support() <= sp + 2) { cur = std::move(sh); sp = cur.support(); }
                }

                int gfs = global_best_f2_supp.load(std::memory_order_relaxed);
                if (sp < gfs) {
                    global_best_f2_supp.store(sp, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("  [%5.1fs] New best F_2 Rank-23 support (+GL3) = %d (flips=%lluM)\n",
                                el, sp, (unsigned long long)(total_f2_flips.load() + local_flips) / 1000000ULL);
                    std::fflush(stdout);
                }

                // Unstarved lifting: threshold tied to F_2 best (+14), NOT shrunk by GL_3(Z)!
                int f2_best = global_best_f2_supp.load(std::memory_order_relaxed);
                int thresh = (f2_best >= 999) ? 210 : std::min(168, f2_best + 14);
                if (sp <= thresh) {
                    uint64_t h = hash_f2(cur);
                    bool is_new = false;
                    {
                        std::lock_guard<std::mutex> lk(pool_mtx);
                        if (seen_hashes.size() < 250000 && seen_hashes.insert(h).second) {
                            is_new = true;
                            if (f2_r23_pool.size() < 256) f2_r23_pool.push_back(cur);
                        }
                    }
                    if (is_new) {
                        lift_attempts.fetch_add(1, std::memory_order_relaxed);
                        ZScheme zcand;
                        if (lift_f2_to_z(cur, zcand, 25000)) {
                            lift_successes.fetch_add(1, std::memory_order_relaxed);
                            greedy_gl3_polish_z(zcand, 1);
                            int zsp = zcand.support();
                            std::lock_guard<std::mutex> lk(pool_mtx);
                            if (zsp < global_best_z_supp.load(std::memory_order_relaxed)) {
                                global_best_z_supp.store(zsp, std::memory_order_relaxed);
                                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                                std::printf("  [%5.1fs] *** EXACT Z RANK-23 LIFTED (+GL3)! support=%d | naive_adds=%d | lifts=%llu/%llu ***\n",
                                            el, zsp, zcand.naive_adds(),
                                            (unsigned long long)lift_successes.load(),
                                            (unsigned long long)lift_attempts.load());
                                std::fflush(stdout);
                            }
                            if (z_elite.size() < 300) {
                                z_elite.push_back(zcand);
                            } else {
                                int wi = 0;
                                for (int k = 1; k < (int)z_elite.size(); ++k)
                                    if (z_elite[k].support() > z_elite[wi].support()) wi = k;
                                if (zsp < z_elite[wi].support()) z_elite[wi] = zcand;
                            }
                        }
                    }
                }
            }
        }
        total_f2_flips.fetch_add(local_flips, std::memory_order_relaxed);
    }

    double t_p1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n[Phase 1 Complete in %.2fs]\n", t_p1);
    std::printf("  Total F_2 flips: %llu | Best F_2 rank: %d | Best F_2 support: %d\n",
                (unsigned long long)total_f2_flips.load(), global_best_rank.load(), global_best_f2_supp.load());
    std::printf("  Unique sparse F_2->Z lift attempts: %llu | Exact Z Rank-23 lifted: %llu | Best Z support: %d\n\n",
                (unsigned long long)lift_attempts.load(), (unsigned long long)lift_successes.load(), global_best_z_supp.load());
    std::fflush(stdout);

    if (z_elite.empty()) {
        std::fprintf(stderr, "No Z Rank-23 scheme lifted in Phase 1!\n");
        return 1;
    }

    std::sort(z_elite.begin(), z_elite.end(), [](const ZScheme& a, const ZScheme& b) {
        return a.support() < b.support();
    });

    // ------------------------------------------------------------------------
    // PHASE 2: Combined Characteristic-0 Z Flip-Graph + GL_3(Z) Sandwich Shears
    //          Simulated Annealing on the top lifted exact Z Rank-23 schemes!
    // ------------------------------------------------------------------------
    std::printf("[Phase 2] Polishing top %zu lifted exact Z Rank-23 schemes via Z Flip-Graph + GL_3(Z) shears (30s)...\n",
                std::min<size_t>(z_elite.size(), 64));
    std::fflush(stdout);

    auto t_p2_start = std::chrono::steady_clock::now();
    ZScheme best_supp_z = z_elite[0];
    int best_z_supp_val = best_supp_z.support();
    std::vector<ZScheme> diverse_z = z_elite;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(888000ULL + (uint64_t)tid * 999983ULL);
        std::vector<ZFlip> cands;
        cands.reserve(256);

        int pool_n = (int)std::min<size_t>(z_elite.size(), 64);
        ZScheme cur = z_elite[tid % pool_n];
        int cur_sp = cur.support();
        int stale = 0;

        while (true) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p2_start).count();
            if (el >= 30.0) break;

            if (stale > 450) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = (rng() % 3 == 0) ? best_supp_z : z_elite[rng() % pool_n];
                cur_sp = cur.support();
                stale = 0;
            }

            if ((rng() % 100) < 18) {
                int sp_id = (int)(rng() % 3);
                int i = (int)(rng() % 3);
                int j = (i + 1 + (int)(rng() % 2)) % 3;
                int sgn = (rng() & 1) ? 1 : -1;
                ZScheme sheared;
                if (try_gl3_shear_z(cur, sp_id, i, j, sgn, 1, sheared)) {
                    int nsp = sheared.support();
                    if (nsp <= cur_sp + 4 || (rng() % 100) < 18) {
                        cur = std::move(sheared);
                        greedy_gl3_polish_z(cur, 1);
                    }
                }
            } else {
                collect_z_flips(cur, 1, cands);
                if (cands.empty()) { stale = 1000; continue; }

                int pick = (int)(rng() % cands.size());
                int greed = (tid % 2 == 0) ? 75 : 55;
                if ((int)(rng() % 100) < greed) {
                    int bk = pick, bd = cands[pick].delta_supp;
                    int smp = std::min<int>((int)cands.size(), 16);
                    for (int q = 0; q < smp; ++q) {
                        int k = (int)(rng() % cands.size());
                        if (cands[k].delta_supp < bd) { bd = cands[k].delta_supp; bk = k; }
                    }
                    pick = bk;
                }
                apply_z_flip(cur, cands[pick]);
                reduce_z(cur, 1);
            }

            int sp = cur.support();
            ++stale;
            if (sp < cur_sp) {
                greedy_gl3_polish_z(cur, 1);
                sp = cur.support();
                cur_sp = sp;
                stale = 0;
            }
            if (cur.rank() == 23 && sp <= best_z_supp_val + 8) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if (sp < best_z_supp_val) {
                    best_z_supp_val = sp;
                    best_supp_z = cur;
                    std::printf("  [Phase 2 %.1fs] *** NEW BEST Z RANK-23 SUPPORT: %d (naive_adds=%d) ***\n",
                                el, sp, cur.naive_adds());
                    std::fflush(stdout);
                }
                if (diverse_z.size() < 360) diverse_z.push_back(cur);
            }
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 3: 6-Automorphism + Stochastic Multi-Start CSE + Circuit Transposition
    //          across up to 160 diverse exact Z Rank-23 schemes!
    // ------------------------------------------------------------------------
    int eval_n = (int)std::min<size_t>(diverse_z.size(), 160);
    std::printf("\n[Phase 3] Running 6-Automorphism Stochastic CSE + Transposition across %d diverse Z Rank-23 schemes...\n", eval_n);
    std::fflush(stdout);

    struct RankedCand { int adds; ZScheme scheme; FullSlpResult slp; };
    std::vector<RankedCand> top_add_cands;
    ZScheme best_add_z = best_supp_z;
    FullSlpResult best_slp;

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < eval_n; ++i) {
        auto res = optimize_scheme_slp(diverse_z[i], 45, 50000ULL + (uint64_t)i * 777ULL);
        if (!res.verified) continue;
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (res.total_adds < best_slp.total_adds) {
            best_slp = res;
            best_add_z = apply_automorphism(diverse_z[i], res.best_auto);
            std::printf("  [CSE] Scheme #%d (supp=%d) -> %d additions (%d U + %d V + %d W) [SLP verified=PASS]\n",
                        i, best_add_z.support(), res.total_adds, res.u_adds, res.v_adds, res.w_adds);
            std::fflush(stdout);
        }
        if (top_add_cands.size() < 8 || res.total_adds < top_add_cands.back().adds) {
            top_add_cands.push_back({res.total_adds, apply_automorphism(diverse_z[i], res.best_auto), res});
            std::sort(top_add_cands.begin(), top_add_cands.end(),
                      [](const RankedCand& a, const RankedCand& b) { return a.adds < b.adds; });
            if (top_add_cands.size() > 8) top_add_cands.pop_back();
        }
    }

    // Deep 1,200-restart stochastic CSE polish across top 6 lowest-addition schemes in parallel!
    int deep_n = (int)std::min<size_t>(top_add_cands.size(), 6);
    std::printf("\n[Phase 3B] Deep 1,200-restart stochastic CSE polish on top %d candidates...\n", deep_n);
    std::fflush(stdout);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < deep_n; ++i) {
        auto deep = optimize_scheme_slp(top_add_cands[i].scheme, 1200, 999999ULL + (uint64_t)i * 10007ULL);
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (deep.verified && deep.total_adds < best_slp.total_adds) {
            best_slp = deep;
            best_add_z = apply_automorphism(top_add_cands[i].scheme, deep.best_auto);
            std::printf("  [Deep CSE] Improved -> %d additions (%d U + %d V + %d W) | supp=%d [PASS]\n",
                        deep.total_adds, deep.u_adds, deep.v_adds, deep.w_adds, best_add_z.support());
            std::fflush(stdout);
        }
    }

    // Independent mathematical verification of BOTH winners!
    bool ok_supp_729 = verify_z(best_supp_z);
    bool ok_supp_nc  = verify_z_noncommutative(best_supp_z, 200, 12345);
    bool ok_add_729  = verify_z(best_add_z);
    bool ok_add_nc   = verify_z_noncommutative(best_add_z, 200, 67890);

    std::printf("\n===========================================================================\n");
    std::printf("  FINAL VERIFIED RANK-23 CHARACTERISTIC-0 Z RESULTS\n");
    std::printf("===========================================================================\n");
    std::printf("  [Best Support Z Rank-23] support = %d | max|c| = %d | naive_adds = %d\n",
                best_supp_z.support(), best_supp_z.max_abs(), best_supp_z.naive_adds());
    std::printf("    Exact 729/729 Brent equations: %s | 200 Noncommutative 2x2 Ring Tests: %s\n",
                ok_supp_729 ? "PASS" : "FAIL", ok_supp_nc ? "PASS" : "FAIL");
    std::printf("  [Best Additions Z Rank-23] CSE adds = %d (%d U + %d V + %d W) | support = %d\n",
                best_slp.total_adds, best_slp.u_adds, best_slp.v_adds, best_slp.w_adds, best_add_z.support());
    std::printf("    Exact 729/729 Brent equations: %s | 200 Noncommutative 2x2 Ring Tests: %s | SLP: %s\n",
                ok_add_729 ? "PASS" : "FAIL", ok_add_nc ? "PASS" : "FAIL", best_slp.verified ? "PASS" : "FAIL");

    // Export both verified schemes to JSON for independent Python verification!
    auto write_scheme = [](std::ofstream& f, const ZScheme& s) {
        f << "{\"rank\": " << s.rank() << ", \"support\": " << s.support()
          << ", \"max_abs\": " << s.max_abs() << ", \"naive_adds\": " << s.naive_adds()
          << ", \"terms\": [\n";
        for (int r = 0; r < s.rank(); ++r) {
            f << "    {\"u\": [";
            for (int k = 0; k < 9; ++k) f << (k ? "," : "") << (int)s.t[r].f[0][k];
            f << "], \"v\": [";
            for (int k = 0; k < 9; ++k) f << (k ? "," : "") << (int)s.t[r].f[1][k];
            f << "], \"w\": [";
            for (int k = 0; k < 9; ++k) f << (k ? "," : "") << (int)s.t[r].f[2][k];
            f << "]}" << (r + 1 < s.rank() ? "," : "") << "\n";
        }
        f << "  ]}";
    };

    std::ofstream jf("frontier_rank23_results.json");
    jf << "{\n";
    jf << "  \"total_f2_flips\": " << total_f2_flips.load() << ",\n";
    jf << "  \"best_f2_support\": " << global_best_f2_supp.load() << ",\n";
    jf << "  \"lift_attempts\": " << lift_attempts.load() << ",\n";
    jf << "  \"lift_successes\": " << lift_successes.load() << ",\n";
    jf << "  \"best_support_z23\": "; write_scheme(jf, best_supp_z); jf << ",\n";
    jf << "  \"best_additions_z23\": "; write_scheme(jf, best_add_z); jf << ",\n";
    jf << "  \"best_cse\": {\"total\": " << best_slp.total_adds
       << ", \"u\": " << best_slp.u_adds << ", \"v\": " << best_slp.v_adds
       << ", \"w\": " << best_slp.w_adds << ", \"verified\": " << (best_slp.verified ? "true" : "false") << "}\n";
    jf << "}\n";
    jf.close();
    std::printf("\nExported frontier_rank23_results.json\n");
    return (ok_supp_729 && ok_supp_nc && ok_add_729 && ok_add_nc && best_slp.verified) ? 0 : 1;
}
