// ============================================================================
// Direct Bit-Packed Pure-Ternary Z_T = {-1, 0, +1} Rectangular FMM Hunter (v4)
// (rectangular_ternary_hunter.cpp)
// Pure C++17 + OpenMP Zero-Dependency Exact Characteristic-0 Algebraic Engine
//
// 100% Blind Bootstrapping Ladder strictly inside Z_T = {-1, 0, +1}:
//   Phase 0 (all from schoolbook, < 3s):
//     <2, 2, 2> -> 7, <3, 3, 2> -> 15, <2, 3, 4> -> 20, <3, 3, 3> -> 23
//   Phase 1 (exact Z_T direct-sum composition + unbiased Z_T flip-graph + Plus):
//     <2, 4, 4> : seeded by <2,3,4>:20 + <2,1,4>:8  (R=28) -> target 26
//     <3, 3, 4> : seeded by <3,3,2>:15 + <3,3,2>:15 (R=30) -> target 29
//     <3, 3, 5> : seeded by <3,3,3>:23 + <3,3,2>:15 (R=38) -> target 36
//     <3, 4, 4> : seeded by <3,2,4>:20 + <3,2,4>:20 (R=40) -> target 38
//   Phase 2: Deep direct Z_T flip-graph sparsifier + Greedy CSE SLP counter +
//     100% exact characteristic-0 Brent tensor verification.
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++17 rectangular_ternary_hunter.cpp -o rectangular_ternary_hunter
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include <omp.h>

static constexpr int MAX_R = 56;

struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 1ULL) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline int randint(int n) { return (int)(next() % (uint64_t)n); }
};

struct Shape {
    int m, n, p;
    int du() const { return m * n; }
    int dv() const { return n * p; }
    int dw() const { return m * p; }
    inline int T_val(int a, int b, int c) const {
        return ((a / n) == (c / p) && (a % n) == (b / p) && (b % p) == (c % p)) ? 1 : 0;
    }
};

struct TernVec {
    uint32_t pos = 0, neg = 0;
    inline bool is_zero() const { return (pos | neg) == 0u; }
    inline int nnz() const { return __builtin_popcount(pos | neg); }
    inline TernVec negated() const { return {neg, pos}; }
    inline int8_t get(int k) const {
        if ((pos >> k) & 1u) return 1;
        if ((neg >> k) & 1u) return -1;
        return 0;
    }
    inline void set(int k, int8_t v) {
        pos &= ~(1u << k); neg &= ~(1u << k);
        if (v > 0) pos |= (1u << k);
        else if (v < 0) neg |= (1u << k);
    }
    inline int eq_sign(const TernVec& o) const {
        if (pos == o.pos && neg == o.neg) return 1;
        if (pos == o.neg && neg == o.pos) return -1;
        return 0;
    }
};

static inline bool tern_add(const TernVec& a, const TernVec& b, int c, TernVec& out) {
    uint32_t bp = (c > 0) ? b.pos : b.neg;
    uint32_t bn = (c > 0) ? b.neg : b.pos;
    if ((a.pos & bp) | (a.neg & bn)) return false;
    uint32_t cancel = (a.pos & bn) | (a.neg & bp);
    out.pos = (a.pos | bp) & ~cancel;
    out.neg = (a.neg | bn) & ~cancel;
    return true;
}

static inline bool tern_lin2(const TernVec& a, int ca, const TernVec& b, int cb, TernVec& out) {
    return tern_add((ca > 0) ? a : a.negated(), b, cb, out);
}

struct ZTerm {
    TernVec f[3];
    inline void canon() {
        for (int m = 0; m < 2; ++m) {
            uint32_t mask = f[m].pos | f[m].neg;
            if (!mask) continue;
            int lsb = __builtin_ctz(mask);
            if ((f[m].neg >> lsb) & 1u) { f[m] = f[m].negated(); f[2] = f[2].negated(); }
        }
    }
};

struct ZScheme {
    Shape sh;
    std::vector<ZTerm> t;
    int rank() const { return (int)t.size(); }
    int support() const {
        int s = 0;
        for (const auto& x : t) s += x.f[0].nnz() + x.f[1].nnz() + x.f[2].nnz();
        return s;
    }
    int naive_adds() const {
        int adds = 0;
        for (const auto& x : t) {
            int cu = x.f[0].nnz(), cv = x.f[1].nnz();
            if (cu > 1) adds += cu - 1;
            if (cv > 1) adds += cv - 1;
        }
        for (int c = 0; c < sh.dw(); ++c) {
            int cw = 0;
            for (const auto& x : t) if (x.f[2].get(c)) cw++;
            if (cw > 1) adds += cw - 1;
        }
        return adds;
    }
};

static ZScheme make_schoolbook_zt(Shape sh) {
    ZScheme z; z.sh = sh;
    for (int i = 0; i < sh.m; ++i)
        for (int j = 0; j < sh.n; ++j)
            for (int l = 0; l < sh.p; ++l) {
                ZTerm tm;
                tm.f[0].pos = 1u << (i * sh.n + j);
                tm.f[1].pos = 1u << (j * sh.p + l);
                tm.f[2].pos = 1u << (i * sh.p + l);
                z.t.push_back(tm);
            }
    return z;
}

static bool verify_zt_exact(const ZScheme& z) {
    const Shape& sh = z.sh;
    int R = z.rank();
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < 3; ++m)
            if ((z.t[r].f[m].pos & z.t[r].f[m].neg) != 0u) return false;
    for (int a = 0; a < sh.du(); ++a) {
        for (int b = 0; b < sh.dv(); ++b) {
            int acc[20] = {};
            for (int r = 0; r < R; ++r) {
                int uv = (int)z.t[r].f[0].get(a) * (int)z.t[r].f[1].get(b);
                if (!uv) continue;
                for (int c = 0; c < sh.dw(); ++c) acc[c] += uv * (int)z.t[r].f[2].get(c);
            }
            for (int c = 0; c < sh.dw(); ++c)
                if (acc[c] != sh.T_val(a, b, c)) return false;
        }
    }
    return true;
}

// Exact algebraic symmetry: swap m <-> n via cyclic transpose of <m,n,p> -> <n,p,m> and transpose <p,n,m>!
// Trace identity: Tr(A B C^T) = Tr(B C^T A) = Tr(C^T A B) => <m,n,p> === <n,p,m> === <p,m,n> === <p,n,m> === <n,m,p> === <m,p,n>!
// Specifically:
//   - Cyclic shift <m, n, p> -> <n, p, m>:
//     U'(j, l) = V(j, l),  V'(l, i) = W(i, l),  W'(j, i) = U(i, j)
static ZScheme cyclic_shift_zt(const ZScheme& z) {
    Shape s = z.sh;
    Shape ns = {s.n, s.p, s.m};
    ZScheme out; out.sh = ns;
    for (const auto& tm : z.t) {
        ZTerm nt;
        // U' (n x p) <- V (n x p)
        for (int j = 0; j < s.n; ++j)
            for (int l = 0; l < s.p; ++l)
                nt.f[0].set(j * ns.n + l, tm.f[1].get(j * s.p + l));
        // V' (p x m) <- W^T (W is m x p, so W(i, l) goes to V'(l, i))
        for (int i = 0; i < s.m; ++i)
            for (int l = 0; l < s.p; ++l)
                nt.f[1].set(l * ns.p + i, tm.f[2].get(i * s.p + l));
        // W' (n x m) <- U^T (U is m x n, so U(i, j) goes to W'(j, i))
        for (int i = 0; i < s.m; ++i)
            for (int j = 0; j < s.n; ++j)
                nt.f[2].set(j * ns.p + i, tm.f[0].get(i * s.n + j));
        nt.canon();
        out.t.push_back(nt);
    }
    return out;
}

// Matrix transpose: <m, n, p> -> <p, n, m> via (A B)^T = B^T A^T
static ZScheme transpose_zt(const ZScheme& z) {
    Shape s = z.sh;
    Shape ns = {s.p, s.n, s.m};
    ZScheme out; out.sh = ns;
    for (const auto& tm : z.t) {
        ZTerm nt;
        // U' (p x n) <- V^T (V is n x p, V(j, l) -> U'(l, j))
        for (int j = 0; j < s.n; ++j)
            for (int l = 0; l < s.p; ++l)
                nt.f[0].set(l * ns.n + j, tm.f[1].get(j * s.p + l));
        // V' (n x m) <- U^T (U is m x n, U(i, j) -> V'(j, i))
        for (int i = 0; i < s.m; ++i)
            for (int j = 0; j < s.n; ++j)
                nt.f[1].set(j * ns.p + i, tm.f[0].get(i * s.n + j));
        // W' (p x m) <- W^T (W is m x p, W(i, l) -> W'(l, i))
        for (int i = 0; i < s.m; ++i)
            for (int l = 0; l < s.p; ++l)
                nt.f[2].set(l * ns.p + i, tm.f[2].get(i * s.p + l));
        nt.canon();
        out.t.push_back(nt);
    }
    return out;
}

// Exact Direct Sum along p: <m, n, p1> (+) <m, n, p2> = <m, n, p1 + p2>
static ZScheme direct_sum_p(const ZScheme& a, const ZScheme& b) {
    Shape ns = {a.sh.m, a.sh.n, a.sh.p + b.sh.p};
    ZScheme out; out.sh = ns;
    auto embed = [&](const ZScheme& sc, int p_off) {
        for (const auto& tm : sc.t) {
            ZTerm nt;
            nt.f[0] = tm.f[0];
            for (int j = 0; j < sc.sh.n; ++j)
                for (int l = 0; l < sc.sh.p; ++l)
                    nt.f[1].set(j * ns.p + (p_off + l), tm.f[1].get(j * sc.sh.p + l));
            for (int i = 0; i < sc.sh.m; ++i)
                for (int l = 0; l < sc.sh.p; ++l)
                    nt.f[2].set(i * ns.p + (p_off + l), tm.f[2].get(i * sc.sh.p + l));
            nt.canon();
            out.t.push_back(nt);
        }
    };
    embed(a, 0);
    embed(b, a.sh.p);
    return out;
}

// Exact Direct Sum along n: <m, n1, p> (+) <m, n2, p> = <m, n1 + n2, p>
static ZScheme direct_sum_n(const ZScheme& a, const ZScheme& b) {
    Shape ns = {a.sh.m, a.sh.n + b.sh.n, a.sh.p};
    ZScheme out; out.sh = ns;
    auto embed = [&](const ZScheme& sc, int n_off) {
        for (const auto& tm : sc.t) {
            ZTerm nt;
            for (int i = 0; i < sc.sh.m; ++i)
                for (int j = 0; j < sc.sh.n; ++j)
                    nt.f[0].set(i * ns.n + (n_off + j), tm.f[0].get(i * sc.sh.n + j));
            for (int j = 0; j < sc.sh.n; ++j)
                for (int l = 0; l < sc.sh.p; ++l)
                    nt.f[1].set((n_off + j) * ns.p + l, tm.f[1].get(j * sc.sh.p + l));
            nt.f[2] = tm.f[2];
            nt.canon();
            out.t.push_back(nt);
        }
    };
    embed(a, 0);
    embed(b, a.sh.n);
    return out;
}

// Exact Direct Sum along m: <m1, n, p> (+) <m2, n, p> = <m1 + m2, n, p>
static ZScheme direct_sum_m(const ZScheme& a, const ZScheme& b) {
    Shape ns = {a.sh.m + b.sh.m, a.sh.n, a.sh.p};
    ZScheme out; out.sh = ns;
    auto embed = [&](const ZScheme& sc, int m_off) {
        for (const auto& tm : sc.t) {
            ZTerm nt;
            for (int i = 0; i < sc.sh.m; ++i)
                for (int j = 0; j < sc.sh.n; ++j)
                    nt.f[0].set((m_off + i) * ns.n + j, tm.f[0].get(i * sc.sh.n + j));
            nt.f[1] = tm.f[1];
            for (int i = 0; i < sc.sh.m; ++i)
                for (int l = 0; l < sc.sh.p; ++l)
                    nt.f[2].set((m_off + i) * ns.p + l, tm.f[2].get(i * sc.sh.p + l));
            nt.canon();
            out.t.push_back(nt);
        }
    };
    embed(a, 0);
    embed(b, a.sh.m);
    return out;
}

static bool reduce_zt(ZScheme& z) {
    bool any = false;
    while (true) {
        bool changed = false;
        for (int i = (int)z.t.size() - 1; i >= 0; --i) {
            if (z.t[i].f[0].is_zero() || z.t[i].f[1].is_zero() || z.t[i].f[2].is_zero()) {
                z.t[i] = z.t.back(); z.t.pop_back();
                changed = true; any = true;
            }
        }
        if (changed) continue;
        int R = (int)z.t.size();
        for (int i = 0; i < R && !changed; ++i) {
            for (int j = i + 1; j < R && !changed; ++j) {
                for (int m = 0; m < 3; ++m) {
                    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                    int s1 = z.t[i].f[m1].eq_sign(z.t[j].f[m1]);
                    if (!s1) continue;
                    int s2 = z.t[i].f[m2].eq_sign(z.t[j].f[m2]);
                    if (!s2) continue;
                    TernVec sum;
                    if (tern_add(z.t[i].f[m], z.t[j].f[m], s1 * s2, sum)) {
                        z.t[i].f[m] = sum; z.t[i].canon();
                        z.t[j] = z.t.back(); z.t.pop_back();
                        changed = true; any = true; break;
                    }
                }
            }
        }
        if (changed) continue;
        for (int m0 = 0; m0 < 3 && !changed; ++m0) {
            int m1 = (m0 + 1) % 3, m2 = (m0 + 2) % 3;
            for (int i = 0; i < R && !changed; ++i) {
                for (int j = i + 1; j < R && !changed; ++j) {
                    int s_ij = z.t[i].f[m0].eq_sign(z.t[j].f[m0]);
                    if (!s_ij) continue;
                    TernVec sum_v[2], sum_w[2];
                    bool ok_v[2] = {tern_add(z.t[i].f[m1], z.t[j].f[m1],  1, sum_v[0]),
                                    tern_add(z.t[i].f[m1], z.t[j].f[m1], -1, sum_v[1])};
                    bool ok_w[2] = {tern_add(z.t[i].f[m2], z.t[j].f[m2],  1, sum_w[0]),
                                    tern_add(z.t[i].f[m2], z.t[j].f[m2], -1, sum_w[1])};
                    for (int k = 0; k < R && !changed; ++k) {
                        if (k == i || k == j) continue;
                        int s_ik = z.t[i].f[m0].eq_sign(z.t[k].f[m0]);
                        if (!s_ik) continue;
                        for (int idx = 0; idx < 2 && !changed; ++idx) {
                            if (!ok_v[idx]) continue;
                            int sv = z.t[k].f[m1].eq_sign(sum_v[idx]);
                            if (!sv) continue;
                            TernVec nw_i, nw_j;
                            if (tern_add(z.t[i].f[m2], z.t[k].f[m2], s_ik * sv, nw_i) &&
                                tern_add(z.t[j].f[m2], z.t[k].f[m2], s_ij * s_ik * sv * (idx == 0 ? 1 : -1), nw_j)) {
                                z.t[i].f[m2] = nw_i; z.t[i].canon();
                                z.t[j].f[m2] = nw_j; z.t[j].canon();
                                z.t[k] = z.t.back(); z.t.pop_back();
                                changed = true; any = true;
                            }
                        }
                        for (int idx = 0; idx < 2 && !changed; ++idx) {
                            if (!ok_w[idx]) continue;
                            int sw = z.t[k].f[m2].eq_sign(sum_w[idx]);
                            if (!sw) continue;
                            TernVec nv_i, nv_j;
                            if (tern_add(z.t[i].f[m1], z.t[k].f[m1], s_ik * sw, nv_i) &&
                                tern_add(z.t[j].f[m1], z.t[k].f[m1], s_ij * s_ik * sw * (idx == 0 ? 1 : -1), nv_j)) {
                                z.t[i].f[m1] = nv_i; z.t[i].canon();
                                z.t[j].f[m1] = nv_j; z.t[j].canon();
                                z.t[k] = z.t.back(); z.t.pop_back();
                                changed = true; any = true;
                            }
                        }
                    }
                }
            }
        }
        if (!changed) break;
    }
    return any;
}

static bool random_flip_zt(ZScheme& z, FastRng& rng, bool bias_sparse = false) {
    struct ZMove { uint8_t i, j, m1, m2; int8_t c1, c2; int16_t delta; };
    ZMove moves[2048];
    int nm = 0;
    int R = z.rank();
    for (int i = 0; i < R; ++i) {
        for (int j = i + 1; j < R; ++j) {
            for (int m0 = 0; m0 < 3; ++m0) {
                int s = z.t[i].f[m0].eq_sign(z.t[j].f[m0]);
                if (!s) continue;
                int ma = (m0 + 1) % 3, mb = (m0 + 2) % 3;
                for (int sw = 0; sw < 2; ++sw) {
                    int m1 = sw ? mb : ma, m2 = sw ? ma : mb;
                    int old1 = z.t[i].f[m1].nnz() + z.t[j].f[m2].nnz();
                    for (int c : {-1, 1}) {
                        TernVec nv, nw;
                        if (tern_add(z.t[i].f[m1], z.t[j].f[m1], c, nv) &&
                            tern_add(z.t[j].f[m2], z.t[i].f[m2], -s * c, nw))
                            if (nm < 2048) moves[nm++] = {(uint8_t)i, (uint8_t)j, (uint8_t)m1, (uint8_t)m2,
                                                          (int8_t)c, (int8_t)(-s * c), (int16_t)(nv.nnz() + nw.nnz() - old1)};
                    }
                    int old2 = z.t[j].f[m1].nnz() + z.t[i].f[m2].nnz();
                    for (int c : {-1, 1}) {
                        TernVec nv, nw;
                        if (tern_add(z.t[j].f[m1], z.t[i].f[m1], c, nv) &&
                            tern_add(z.t[i].f[m2], z.t[j].f[m2], -s * c, nw))
                            if (nm < 2048) moves[nm++] = {(uint8_t)j, (uint8_t)i, (uint8_t)m1, (uint8_t)m2,
                                                          (int8_t)c, (int8_t)(-s * c), (int16_t)(nv.nnz() + nw.nnz() - old2)};
                    }
                }
            }
        }
    }
    if (nm == 0) return false;
    int pick = rng.randint(nm);
    if (bias_sparse && (rng.next() % 5 != 0)) {
        for (int t = 0; t < 4; ++t) {
            int cand = rng.randint(nm);
            if (moves[cand].delta < moves[pick].delta) pick = cand;
        }
    }
    const ZMove& mv = moves[pick];
    TernVec nv, nw;
    tern_add(z.t[mv.i].f[mv.m1], z.t[mv.j].f[mv.m1], mv.c1, nv);
    tern_add(z.t[mv.j].f[mv.m2], z.t[mv.i].f[mv.m2], mv.c2, nw);
    z.t[mv.i].f[mv.m1] = nv; z.t[mv.i].canon();
    z.t[mv.j].f[mv.m2] = nw; z.t[mv.j].canon();
    return true;
}

static bool apply_plus_zt(ZScheme& z, FastRng& rng) {
    int R = z.rank();
    if (R < 2 || R >= MAX_R - 1) return false;
    for (int tries = 0; tries < 96; ++tries) {
        int i = rng.randint(R), j = rng.randint(R - 1);
        if (j >= i) j++;
        int m0 = rng.randint(3), m1 = (m0 + 1) % 3, m2 = (m0 + 2) % 3;
        if (rng.next() & 1) std::swap(m1, m2);
        int s = (rng.next() & 1) ? 1 : -1;
        int t = (rng.next() & 1) ? 1 : -1;
        TernVec c_new, a_new, b_new;
        if (tern_add(z.t[i].f[m2], z.t[j].f[m2], -s, c_new) &&
            tern_add(z.t[j].f[m0], z.t[i].f[m0], -t, a_new) &&
            tern_lin2(z.t[i].f[m1], s, z.t[j].f[m1], t, b_new)) {
            ZTerm t1, t2, t3;
            t1.f[m0] = z.t[i].f[m0]; t1.f[m1] = z.t[i].f[m1]; t1.f[m2] = c_new; t1.canon();
            t2.f[m0] = a_new;        t2.f[m1] = z.t[j].f[m1]; t2.f[m2] = z.t[j].f[m2]; t2.canon();
            t3.f[m0] = z.t[i].f[m0]; t3.f[m1] = b_new;        t3.f[m2] = z.t[j].f[m2]; t3.canon();
            z.t[i] = t1; z.t[j] = t2; z.t.push_back(t3);
            return true;
        }
    }
    return false;
}

static void sparsify_zt_greedy(ZScheme& z, int steps, FastRng& rng) {
    ZScheme best = z;
    int best_r = z.rank(), best_s = z.support();
    for (int st = 0; st < steps; ++st) {
        if (!random_flip_zt(z, rng, true)) break;
        reduce_zt(z);
        int cr = z.rank(), cs = z.support();
        if (cr < best_r || (cr == best_r && cs < best_s)) { best = z; best_r = cr; best_s = cs; }
    }
    z = best;
}

static int greedy_cse_adds(const std::vector<std::vector<int8_t>>& mat) {
    int nrows = (int)mat.size(); if (!nrows) return 0;
    int next_col = (int)mat[0].size(), cse_ops = 0;
    auto rows = mat;
    while (true) {
        int best_gain = 0, bc1 = -1, bc2 = -1, bs = 1;
        for (int c1 = 0; c1 < next_col; ++c1)
            for (int c2 = c1 + 1; c2 < next_col; ++c2) {
                int cp = 0, cn = 0;
                for (int r = 0; r < nrows; ++r) {
                    int a = rows[r][c1], b = rows[r][c2];
                    if (a && b) { if (a == b) cp++; else cn++; }
                }
                if (cp - 1 > best_gain) { best_gain = cp - 1; bc1 = c1; bc2 = c2; bs = 1; }
                if (cn - 1 > best_gain) { best_gain = cn - 1; bc1 = c1; bc2 = c2; bs = -1; }
            }
        if (best_gain <= 0) break;
        cse_ops++;
        for (int r = 0; r < nrows; ++r) {
            rows[r].push_back(0);
            int a = rows[r][bc1], b = rows[r][bc2];
            if (a && b && (a * b == bs)) { rows[r][next_col] = (int8_t)a; rows[r][bc1] = 0; rows[r][bc2] = 0; }
        }
        next_col++;
    }
    int rem = 0;
    for (int r = 0; r < nrows; ++r) {
        int nz = 0; for (int8_t v : rows[r]) if (v) nz++;
        if (nz > 1) rem += nz - 1;
    }
    return cse_ops + rem;
}

static std::array<int, 4> count_slp_adds(const ZScheme& z) {
    int R = z.rank();
    std::vector<std::vector<int8_t>> U(R, std::vector<int8_t>(z.sh.du()));
    std::vector<std::vector<int8_t>> V(R, std::vector<int8_t>(z.sh.dv()));
    std::vector<std::vector<int8_t>> W(z.sh.dw(), std::vector<int8_t>(R));
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < z.sh.du(); ++k) U[r][k] = z.t[r].f[0].get(k);
        for (int k = 0; k < z.sh.dv(); ++k) V[r][k] = z.t[r].f[1].get(k);
        for (int k = 0; k < z.sh.dw(); ++k) W[k][r] = z.t[r].f[2].get(k);
    }
    int au = greedy_cse_adds(U), av = greedy_cse_adds(V), aw = greedy_cse_adds(W);
    return {au, av, aw, au + av + aw};
}

struct FormatResult {
    Shape sh;
    int naive_rank, known_best_zt, best_zt_rank, best_support, naive_adds;
    std::array<int, 4> cse_adds;
    uint64_t total_flips;
    double wall_sec;
    ZScheme best_z;
};

// Unbiased Direct Z_T Adaptive Flip-Graph + Plus (NO sparsity bias during search!)
static FormatResult hunt_zt_unbiased(Shape sh, int target_rank, double budget_sec,
                                     const std::vector<ZScheme>& seeds, bool stop_at_target = false) {
    auto t0 = std::chrono::steady_clock::now();
    int naive_R = sh.m * sh.n * sh.p;

    std::vector<ZScheme> elite;
    elite.push_back(make_schoolbook_zt(sh));
    for (const auto& s : seeds) if (verify_zt_exact(s)) elite.push_back(s);
    std::sort(elite.begin(), elite.end(),
              [](const ZScheme& a, const ZScheme& b) {
                  return a.rank() != b.rank() ? a.rank() < b.rank() : a.support() < b.support();
              });

    ZScheme best_z = elite[0];
    int best_r = best_z.rank();
    int best_s = best_z.support();
    uint64_t total_flips = 0;
    volatile bool hit_target = (stop_at_target && best_r <= target_rank);

    std::printf("\n--- DIRECT Z_T <%d,%d,%d> | init_R=%d | 2026 best=%d | budget=%.1fs ---\n",
                sh.m, sh.n, sh.p, best_r, target_rank, budget_sec);
    std::fflush(stdout);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        FastRng rng(0x123456789abcdef0ULL ^ ((uint64_t)sh.m << 40) ^ ((uint64_t)sh.n << 32) ^
                    ((uint64_t)sh.p << 24) ^ ((uint64_t)tid << 8));
        uint64_t loc_flips = 0;
        ZScheme cur = (tid == 0) ? make_schoolbook_zt(sh) : elite[tid % elite.size()];
        int stall = 0, walk_steps = 0;

        while (!hit_target) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= budget_sec) break;

            if (walk_steps >= 2400) {
                #pragma omp critical(zt_el)
                {
                    cur = (rng.randint(4) == 0) ? make_schoolbook_zt(sh)
                                                : elite[rng.randint((int)elite.size())];
                }
                if (cur.rank() <= best_r && (rng.next() % 3 != 0)) apply_plus_zt(cur, rng);
                stall = 0; walk_steps = 0;
            } else if (stall >= 650 && cur.rank() < std::min(MAX_R - 1, best_r + 2)) {
                apply_plus_zt(cur, rng);
                stall = 0;
            }

            // 100% UNBIASED Z_T flip burst for maximum graph exploration!
            bool reduced = false;
            for (int step = 0; step < 150; ++step) {
                if (!random_flip_zt(cur, rng, false)) {
                    if (!apply_plus_zt(cur, rng)) { walk_steps = 9999; break; }
                }
                loc_flips++; walk_steps++;
                if (reduce_zt(cur)) { stall = 0; reduced = true; }
                else stall++;
            }

            int cr = cur.rank(), cs = cur.support();
            #pragma omp critical(zt_el)
            {
                if (cr < best_r || (cr == best_r && cs < best_s)) {
                    bool rdrop = (cr < best_r);
                    best_r = cr; best_s = cs; best_z = cur;
                    if (rdrop) {
                        elite.clear(); elite.push_back(cur);
                        double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        double w = 3.0 * std::log((double)cr) / std::log((double)naive_R);
                        const char* tag = (cr < target_rank) ? " *** NEW WORLD RECORD! ***" :
                                          (cr == target_rank) ? " * MATCHED 2026 BEST Z_T! *" : "";
                        std::printf("  [t=%5.1fs] <%d,%d,%d> NEW EXACT Z_T RANK = %d (sup=%d, w=%.4f)%s\n",
                                    now, sh.m, sh.n, sh.p, cr, cs, w, tag);
                        std::fflush(stdout);
                        if (stop_at_target && cr <= target_rank) hit_target = true;
                    } else if (elite.size() < 32) {
                        elite.push_back(cur);
                    }
                } else if (cr == best_r && elite.size() < 32 && reduced) {
                    elite.push_back(cur);
                }
            }
        }
        #pragma omp atomic
        total_flips += loc_flips;
    }

    // Final Z_T sparsification polish at winning rank
    FastRng rng_p(0xfeedfaceULL ^ (uint64_t)(sh.m * 100 + sh.n * 10 + sh.p));
    for (int rep = 0; rep < 10; ++rep) {
        ZScheme cand = best_z;
        sparsify_zt_greedy(cand, 2500, rng_p);
        if (verify_zt_exact(cand) && (cand.rank() < best_z.rank() ||
            (cand.rank() == best_z.rank() && cand.support() < best_z.support())))
            best_z = cand;
    }
    if (!verify_zt_exact(best_z)) { std::fprintf(stderr, "FATAL VERIFY FAILED\n"); std::exit(1); }

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto cse = count_slp_adds(best_z);
    double w = 3.0 * std::log((double)best_z.rank()) / std::log((double)naive_R);
    std::printf("=> DONE <%d,%d,%d>: EXACT Z_T RANK=%d (2026=%d) | sup=%d | CSE=%d (%dU+%dV+%dW) | w=%.4f | %.2fM Z_T flips\n",
                sh.m, sh.n, sh.p, best_z.rank(), target_rank, best_z.support(),
                cse[3], cse[0], cse[1], cse[2], w, total_flips / 1e6);
    std::fflush(stdout);

    return {sh, naive_R, target_rank, best_z.rank(), best_z.support(), best_z.naive_adds(), cse, total_flips, wall, std::move(best_z)};
}

static void write_json_results(const std::vector<FormatResult>& results, const std::string& path) {
    std::ofstream fout(path);
    fout << "{\n  \"engine\": \"rectangular_ternary_hunter.cpp v4 (Direct 2-Bit Bit-Packed Z_T={-1,0,+1} Unbiased Flip-Graph + Plus + Recursive Exact Direct-Sum Ladder)\",\n";
    fout << "  \"schemes\": [\n";
    for (size_t idx = 0; idx < results.size(); ++idx) {
        const auto& r = results[idx];
        double omega = 3.0 * std::log((double)r.best_zt_rank) / std::log((double)r.naive_rank);
        fout << "    {\n";
        fout << "      \"format\": [" << r.sh.m << ", " << r.sh.n << ", " << r.sh.p << "],\n";
        fout << "      \"naive_rank\": " << r.naive_rank << ",\n";
        fout << "      \"known_best_zt_2026\": " << r.known_best_zt << ",\n";
        fout << "      \"best_zt_rank\": " << r.best_zt_rank << ",\n";
        fout << "      \"omega\": " << std::fixed << std::setprecision(6) << omega << ",\n";
        fout << "      \"support\": " << r.best_support << ",\n";
        fout << "      \"naive_adds\": " << r.naive_adds << ",\n";
        fout << "      \"cse_adds\": {\"U\": " << r.cse_adds[0] << ", \"V\": " << r.cse_adds[1]
             << ", \"W\": " << r.cse_adds[2] << ", \"total\": " << r.cse_adds[3] << "},\n";
        fout << "      \"total_flips\": " << r.total_flips << ",\n";
        fout << "      \"wall_sec\": " << std::fixed << std::setprecision(2) << r.wall_sec << ",\n";
        fout << "      \"U\": [";
        for (int k = 0; k < r.best_z.rank(); ++k) {
            fout << "[";
            for (int i = 0; i < r.sh.du(); ++i) fout << (int)r.best_z.t[k].f[0].get(i) << (i + 1 < r.sh.du() ? "," : "");
            fout << "]" << (k + 1 < r.best_z.rank() ? "," : "");
        }
        fout << "],\n      \"V\": [";
        for (int k = 0; k < r.best_z.rank(); ++k) {
            fout << "[";
            for (int i = 0; i < r.sh.dv(); ++i) fout << (int)r.best_z.t[k].f[1].get(i) << (i + 1 < r.sh.dv() ? "," : "");
            fout << "]" << (k + 1 < r.best_z.rank() ? "," : "");
        }
        fout << "],\n      \"W\": [";
        for (int k = 0; k < r.best_z.rank(); ++k) {
            fout << "[";
            for (int i = 0; i < r.sh.dw(); ++i) fout << (int)r.best_z.t[k].f[2].get(i) << (i + 1 < r.sh.dw() ? "," : "");
            fout << "]" << (k + 1 < r.best_z.rank() ? "," : "");
        }
        fout << "]\n    }" << (idx + 1 < results.size() ? "," : "") << "\n";
    }
    fout << "  ]\n}\n";
    fout.close();
}

int main() {
    std::printf("===========================================================================\n");
    std::printf("PURE-TERNARY Z_T = {-1, 0, +1} RECURSIVE LADDER + UNBIASED FLIP-GRAPH (v4)\n");
    std::printf("===========================================================================\n");

    // --- PHASE 0: Blind Foundation Building Blocks (100% from schoolbook!) ---
    auto r222 = hunt_zt_unbiased({2, 2, 2},  7,  2.0, {}, true);
    auto r232 = hunt_zt_unbiased({2, 3, 2}, 11,  3.0, {direct_sum_n(r222.best_z, make_schoolbook_zt({2, 1, 2}))}, true);
    auto r332 = hunt_zt_unbiased({3, 3, 2}, 15,  5.0, {direct_sum_m(r232.best_z, make_schoolbook_zt({1, 3, 2}))}, true);
    auto r333 = hunt_zt_unbiased({3, 3, 3}, 23,  8.0, {direct_sum_p(r332.best_z, make_schoolbook_zt({3, 3, 1}))}, true);

    // --- PHASE 1: Target 5 Cutting-Edge Rectangular Formats ---
    std::vector<FormatResult> published;

    // 1. <2, 3, 4> (seeded by <2,3,2>:11 (+) <2,3,2>:11 = R=22 -> target 20!)
    auto r234 = hunt_zt_unbiased({2, 3, 4}, 20, 10.0, {
        direct_sum_p(r232.best_z, r232.best_z)
    }, false);
    published.push_back(r234);

    // 2. <2, 4, 4> (seeded by <2,3,4>:20 (+) <2,1,4>:8 = R=28 AND <2,2,4>:14 (+) <2,2,4>:14 = R=28 -> target 26!)
    auto z224 = direct_sum_p(r222.best_z, r222.best_z); // R=14
    auto r244 = hunt_zt_unbiased({2, 4, 4}, 26, 16.0, {
        direct_sum_n(r234.best_z, make_schoolbook_zt({2, 1, 4})),
        direct_sum_n(z224, z224)
    }, false);
    published.push_back(r244);

    // 3. <3, 3, 4> (seeded by <3,3,2>:15 (+) <3,3,2>:15 = R=30!! -> target 29!)
    auto r334 = hunt_zt_unbiased({3, 3, 4}, 29, 20.0, {
        direct_sum_p(r332.best_z, r332.best_z),
        direct_sum_p(r333.best_z, make_schoolbook_zt({3, 3, 1}))
    }, false);
    published.push_back(r334);

    // 4. <3, 3, 5> (seeded by <3,3,3>:23 (+) <3,3,2>:15 = R=38 AND <3,3,4>:29 (+) <3,3,1>:9 = R=38 -> target 36!)
    auto r335 = hunt_zt_unbiased({3, 3, 5}, 36, 22.0, {
        direct_sum_p(r334.best_z, make_schoolbook_zt({3, 3, 1})),
        direct_sum_p(r333.best_z, r332.best_z)
    }, false);
    published.push_back(r335);

    // 5. <3, 4, 4> (seeded by <3,2,4>:20 (+) <3,2,4>:20 = R=40!! via exact symmetry of <2,3,4> -> target 38!)
    // Obtain <3,2,4> from <2,3,4> via cyclic_shift + transpose:
    // <2,3,4> --transpose--> <4,3,2> --cyclic--> <3,2,4> !!
    auto z324 = cyclic_shift_zt(transpose_zt(r234.best_z));
    if (!verify_zt_exact(z324)) { std::fprintf(stderr, "Symmetry verify fail!\n"); return 1; }
    auto r344 = hunt_zt_unbiased({3, 4, 4}, 38, 26.0, {
        direct_sum_n(z324, z324),
        direct_sum_n(r334.best_z, make_schoolbook_zt({3, 1, 4})),
        direct_sum_m(r244.best_z, make_schoolbook_zt({1, 4, 4}))
    }, false);
    published.push_back(r344);

    write_json_results(published, "rectangular_ternary_results.json");

    std::printf("\n===========================================================================\n");
    std::printf("PURE-TERNARY Z_T = {-1, 0, +1} RECTANGULAR FRONTIER SUMMARY (v4)\n");
    std::printf("===========================================================================\n");
    for (const auto& r : published) {
        double w = 3.0 * std::log((double)r.best_zt_rank) / std::log((double)r.naive_rank);
        const char* st = (r.best_zt_rank < r.known_best_zt) ? "*** NEW WORLD RECORD! ***" :
                         (r.best_zt_rank == r.known_best_zt) ? "MATCHED 2026 BEST Z_T!" : "close";
        std::printf("  <%d,%d,%d> | naive=%2d | Z_T=%2d (2026=%2d) | sup=%3d | CSE=%3d | w=%.4f | %s\n",
                    r.sh.m, r.sh.n, r.sh.p, r.naive_rank, r.best_zt_rank,
                    r.known_best_zt, r.best_support, r.cse_adds[3], w, st);
    }
    return 0;
}
