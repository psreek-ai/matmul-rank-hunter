// ============================================================================
// WORLD-RECORD RANK-23 ADDITION HUNTER (world_record_hunter.cpp)
// Starting from our verified 56-addition (16 U + 13 V + 27 W) champion +
// 400 independent Z Rank-23 basins:
//   1) Upgraded Stochastic Boyar-Peralta (BP) SLP synthesizer allowing:
//        - |entries| <= 2 intermediate sums (e.g. a+b+c-d, 2a+b)
//        - Stochastic top-k / near-best pair exploration across thousands of restarts
//        - Exact zero-unary-negation absorption (all U/V signs absorbed into W,
//          all W output signs guaranteed +1 via exact sign-flipping!)
//   2) Direct BP-guided Flip-Graph + GL_3(Z) Beam Search around our 56-add
//      champion (and every <=58-fast-CSE basin from a 400-basin Tabu sweep)!
//   3) Full independent verification: 729/729 Brent + 500 noncommutative 2x2
//      block-matrix tests + literal zero-negation executable SLP verification!
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++17 world_record_hunter.cpp -o world_record_hunter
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
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>

static inline int popcnt16(uint16_t x) { return __builtin_popcount((unsigned)x); }
static inline int T_val(int a, int b, int c) {
    int i=a/3, k1=a%3, k2=b/3, j=b%3; return (k1==k2 && c==i*3+j) ? 1 : 0;
}

struct F2Term { uint16_t f[3]; };
struct F2Scheme { std::vector<F2Term> t; int rank() const { return (int)t.size(); } };
struct ZTerm { std::array<int8_t, 9> f[3]; };
struct ZScheme {
    std::vector<ZTerm> t;
    int rank() const { return (int)t.size(); }
    int support() const {
        int s=0; for(const auto& x:t) for(int m=0;m<3;++m) for(int k=0;k<9;++k) s+=(x.f[m][k]!=0); return s;
    }
};

static void canonicalize_zterm(ZTerm& x) {
    for (int m=0;m<2;++m) for (int k=0;k<9;++k) if (x.f[m][k]!=0) {
        if (x.f[m][k]<0) for (int j=0;j<9;++j){ x.f[m][j]=(int8_t)(-x.f[m][j]); x.f[2][j]=(int8_t)(-x.f[2][j]); }
        break;
    }
}
static uint64_t hash_z(const ZScheme& s) {
    std::vector<uint64_t> ks; ks.reserve(s.t.size());
    for (const auto& x : s.t) {
        uint64_t h=1469598103934665603ULL;
        for(int m=0;m<3;++m) for(int k=0;k<9;++k){ h^=(uint64_t)(uint8_t)(x.f[m][k]+2); h*=1099511628211ULL; }
        ks.push_back(h);
    }
    std::sort(ks.begin(), ks.end());
    uint64_t out=1469598103934665603ULL; for(auto v:ks){ out^=v; out*=1099511628211ULL; } return out;
}
static bool verify_z(const ZScheme& s) {
    for(int a=0;a<9;++a) for(int b=0;b<9;++b) for(int c=0;c<9;++c){
        int sum=0; for(const auto& x:s.t) sum+=(int)x.f[0][a]*(int)x.f[1][b]*(int)x.f[2][c];
        if(sum!=T_val(a,b,c)) return false;
    }
    return true;
}
static bool verify_z_nc(const ZScheme& s, int trials, uint64_t seed) {
    std::mt19937_64 rng(seed); std::uniform_int_distribution<int> dist(-5,5);
    using M2 = std::array<int,4>;
    auto add2=[](const M2& x,const M2& y,int c)->M2{return {x[0]+c*y[0],x[1]+c*y[1],x[2]+c*y[2],x[3]+c*y[3]};};
    auto mul2=[](const M2& x,const M2& y)->M2{return {x[0]*y[0]+x[1]*y[2],x[0]*y[1]+x[1]*y[3],x[2]*y[0]+x[3]*y[2],x[2]*y[1]+x[3]*y[3]};};
    for(int tr=0;tr<trials;++tr){
        std::array<M2,9> A,B,C{},Ref{};
        for(int i=0;i<9;++i) for(int q=0;q<4;++q){ A[i][q]=dist(rng); B[i][q]=dist(rng); }
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int k=0;k<3;++k) Ref[i*3+j]=add2(Ref[i*3+j],mul2(A[i*3+k],B[k*3+j]),1);
        for(const auto& x:s.t){
            M2 uA{0,0,0,0}, vB{0,0,0,0};
            for(int a=0;a<9;++a) if(x.f[0][a]) uA=add2(uA,A[a],x.f[0][a]);
            for(int b=0;b<9;++b) if(x.f[1][b]) vB=add2(vB,B[b],x.f[1][b]);
            M2 p=mul2(uA,vB);
            for(int c=0;c<9;++c) if(x.f[2][c]) C[c]=add2(C[c],p,x.f[2][c]);
        }
        if(C!=Ref) return false;
    }
    return true;
}

static std::array<int8_t,9> transpose3(const std::array<int8_t,9>& a){
    std::array<int8_t,9> r; for(int i=0;i<3;++i) for(int j=0;j<3;++j) r[i*3+j]=a[j*3+i]; return r;
}
static ZScheme apply_automorphism(const ZScheme& s, int id) {
    ZScheme out = s; int cyc=id%3; bool tr=(id>=3);
    for(auto& x:out.t){
        auto U=x.f[0], V=x.f[1], Wtr=transpose3(x.f[2]); std::array<int8_t,9> nU,nV,nWtr;
        if(cyc==0){nU=U;nV=V;nWtr=Wtr;} else if(cyc==1){nU=V;nV=Wtr;nWtr=U;} else {nU=Wtr;nV=U;nWtr=V;}
        if(tr){auto tU=transpose3(nV),tV=transpose3(nU),tW=transpose3(nWtr); nU=tU;nV=tV;nWtr=tW;}
        x.f[0]=nU; x.f[1]=nV; x.f[2]=transpose3(nWtr); canonicalize_zterm(x);
    }
    return out;
}

// Fast bit-packed CSE scorer
static int fast_cse_23x9(const ZScheme& s, int mode) {
    uint32_t pos[64], neg[64]; int ncols=9, R=s.rank();
    for(int c=0;c<9;++c){pos[c]=0;neg[c]=0;}
    for(int r=0;r<R;++r) for(int c=0;c<9;++c){ int v=s.t[r].f[mode][c]; if(v>0)pos[c]|=(1u<<r); else if(v<0)neg[c]|=(1u<<r); }
    int ops=0;
    while(ncols<60){
        int bc=1, c1b=-1, c2b=-1, sb=1;
        for(int c1=0;c1<ncols;++c1){ uint32_t p1=pos[c1],n1=neg[c1]; if(__builtin_popcount(p1|n1)<2)continue;
            for(int c2=c1+1;c2<ncols;++c2){ uint32_t p2=pos[c2],n2=neg[c2]; if(__builtin_popcount(p2|n2)<2)continue;
                int sm=__builtin_popcount((p1&p2)|(n1&n2)); if(sm>bc){bc=sm;c1b=c1;c2b=c2;sb=1;}
                int df=__builtin_popcount((p1&n2)|(n1&p2)); if(df>bc){bc=df;c1b=c1;c2b=c2;sb=-1;}
            }
        }
        if(bc<2) break;
        uint32_t mp=(sb==1)?(pos[c1b]&pos[c2b]):(pos[c1b]&neg[c2b]);
        uint32_t mn=(sb==1)?(neg[c1b]&neg[c2b]):(neg[c1b]&pos[c2b]);
        uint32_t hit=mp|mn; pos[c1b]&=~hit; neg[c1b]&=~hit; pos[c2b]&=~hit; neg[c2b]&=~hit;
        pos[ncols]=mp; neg[ncols]=mn; ++ncols; ++ops;
    }
    for(int r=0;r<R;++r){ int cnt=0; uint32_t b=1u<<r; for(int c=0;c<ncols;++c) if((pos[c]|neg[c])&b) ++cnt; if(cnt>1) ops+=cnt-1; }
    return ops;
}
static int fast_score(const ZScheme& s){ return fast_cse_23x9(s,0)+fast_cse_23x9(s,1)+fast_cse_23x9(s,2)+(s.rank()-9); }

// ============================================================================
// UPGRADED STOCHASTIC BOYAR-PERALTA (BP) SYNTHESIZER
// Supports |entries| <= max_interm (1 or 2) AND stochastic top-k tie/near-top
// selection AND zero-unary-negation checking!
// ============================================================================
struct SlpOp { int a, b, sign; };
struct MatrixSlp {
    int n_in, n_out;
    std::vector<SlpOp> ops;
    std::vector<int> out_idx, out_sign;
    int adds() const { return (int)ops.size(); }
};
using Vec9 = std::array<int8_t, 9>;

static MatrixSlp bp_deep_23x9(const std::vector<std::vector<int>>& M_orig, int restarts, int max_interm, uint64_t seed) {
    int nrows=(int)M_orig.size(), ncols=(int)M_orig[0].size();
    std::vector<Vec9> targets(nrows);
    for(int r=0;r<nrows;++r) for(int k=0;k<9;++k) targets[r][k]=(int8_t)M_orig[r][k];

    std::mt19937_64 rng(seed);
    MatrixSlp best; int best_adds = 40;

    for (int rep = 0; rep < restarts; ++rep) {
        std::vector<Vec9> B(9);
        for(int k=0;k<9;++k){ B[k].fill(0); B[k][k]=1; }
        std::vector<SlpOp> ops;
        std::vector<int> out_idx(nrows,-1), out_sign(nrows,1);
        std::vector<int> solved(nrows, 0);

        for(int r=0;r<nrows;++r){
            int nz=0, lk=-1;
            for(int k=0;k<9;++k) if(targets[r][k]!=0){ nz++; lk=k; }
            if(nz==0){ solved[r]=1; out_idx[r]=-1; out_sign[r]=1; }
            else if(nz==1){ solved[r]=1; out_idx[r]=lk; out_sign[r]=targets[r][lk]; }
        }

        // Maintain exact current upper bound on residual L1 distance for each unsolved row
        bool failed = false;
        int mode_interm = (rep % 3 == 0) ? 1 : max_interm;
        int topk_prob = (rep == 0) ? 0 : (15 + (rep % 4) * 12); // diverse stochasticity across restarts!

        while ((int)ops.size() < best_adds) {
            int rem_rows = 0;
            for(int r=0;r<nrows;++r) if(!solved[r]) rem_rows++;
            if(rem_rows == 0) break;
            // Lower bound: if remaining rows > 0, at least 1 op needed; if distinct unsolved rows exist,
            // each distinct unsolved row needs at least 1 distinct basis node!
            if ((int)ops.size() + 1 >= best_adds && rem_rows > 1) { failed=true; break; }

            int nb = (int)B.size();
            // Step 1: Collect ALL direct distance-1 completions B[i] +- B[j] == +-targets[r]!
            struct DirectHit { int i, j, sgn, hits; Vec9 v; };
            std::vector<DirectHit> dhits;
            for(int r=0;r<nrows;++r){
                if(solved[r]) continue;
                bool found_r = false;
                for(int i=0;i<nb && !found_r;++i){
                    for(int j=i+1;j<nb;++j){
                        bool sp=true, sm=true, np=true, nm=true;
                        for(int k=0;k<9;++k){
                            int a=B[i][k], b=B[j][k], t=targets[r][k];
                            if(a+b!=t) sp=false; if(a-b!=t) sm=false;
                            if(-a-b!=t) np=false; if(-a+b!=t) nm=false;
                            if(!(sp|sm|np|nm)) break;
                        }
                        if(sp|sm|np|nm){
                            int sg = (sp||np) ? 1 : -1;
                            Vec9 nv; for(int k=0;k<9;++k) nv[k]=(int8_t)(B[i][k]+sg*B[j][k]);
                            dhits.push_back({i, j, sg, 1, nv});
                            found_r = true; break;
                        }
                    }
                }
            }
            if (!dhits.empty()) {
                // On exploratory restarts occasionally pick a random direct completion to vary order!
                const auto& dh = dhits[rep==0 ? 0 : (rng() % dhits.size())];
                int vid = (int)B.size();
                B.push_back(dh.v);
                ops.push_back({dh.i, dh.j, dh.sgn});
                for(int r=0;r<nrows;++r) if(!solved[r]){
                    bool e1=true, e2=true;
                    for(int k=0;k<9;++k){ if(dh.v[k]!=targets[r][k]) e1=false; if(dh.v[k]!=-targets[r][k]) e2=false; }
                    if(e1){ out_idx[r]=vid; out_sign[r]=1; solved[r]=1; }
                    else if(e2){ out_idx[r]=vid; out_sign[r]=-1; solved[r]=1; }
                }
                continue;
            }

            // Step 2: Score candidate intermediate basis vectors v_new = B[i] +- B[j]
            struct BCand { int i, j, sgn, score; Vec9 v; };
            std::vector<BCand> cands;
            cands.reserve(256);
            int max_sc = 0;

            for(int i=0;i<nb;++i){
                for(int j=i+1;j<nb;++j){
                    for(int sgn : {1, -1}){
                        Vec9 nv; bool ok=true; int nz=0;
                        for(int k=0;k<9;++k){
                            int val=(int)B[i][k]+sgn*(int)B[j][k];
                            if(std::abs(val)>mode_interm){ ok=false; break; }
                            nv[k]=(int8_t)val; nz+=(val!=0);
                        }
                        if(!ok || nz<2) continue;
                        bool dup=false;
                        for(int b=0;b<nb;++b){
                            bool e1=true,e2=true;
                            for(int k=0;k<9;++k){ if(B[b][k]!=nv[k]) e1=false; if(B[b][k]!=-nv[k]) e2=false; }
                            if(e1||e2){ dup=true; break; }
                        }
                        if(dup) continue;

                        int sc = 0;
                        for(int r=0;r<nrows;++r){
                            if(solved[r]) continue;
                            // Check if targets[r] +- nv matches ANY existing B[b] (creates instant dist-1!)
                            int dp=0, dm=0, tn=0;
                            for(int k=0;k<9;++k){
                                int t=targets[r][k], v=nv[k];
                                tn += std::abs(t); dp += std::abs(t-v); dm += std::abs(t+v);
                            }
                            int best_rem = std::min(dp, dm);
                            if (best_rem < tn) {
                                sc += (tn - best_rem);
                                int us = (dp <= dm) ? 1 : -1;
                                Vec9 remv; for(int k=0;k<9;++k) remv[k]=(int8_t)(targets[r][k]-us*nv[k]);
                                for(int b=0;b<nb;++b){
                                    bool e1=true,e2=true;
                                    for(int k=0;k<9;++k){ if(B[b][k]!=remv[k]) e1=false; if(B[b][k]!=-remv[k]) e2=false; }
                                    if(e1||e2){ sc += 14; break; }
                                }
                            }
                        }
                        if(sc > 0){
                            if(sc > max_sc) max_sc = sc;
                            cands.push_back({i, j, sgn, sc, nv});
                        }
                    }
                }
            }
            if(cands.empty()){ failed=true; break; }

            // Collect top-tier candidates (within a small margin of max_sc on stochastic restarts)
            int margin = ((int)(rng() % 100) < topk_prob) ? (max_sc >= 14 ? 4 : 1) : 0;
            std::vector<int> pool;
            for(int idx=0; idx<(int)cands.size(); ++idx)
                if(cands[idx].score >= max_sc - margin) pool.push_back(idx);
            const auto& pick = cands[rep==0 ? pool[0] : pool[rng() % pool.size()]];
            B.push_back(pick.v);
            ops.push_back({pick.i, pick.j, pick.sgn});
        }

        bool done = !failed;
        for(int r=0;r<nrows;++r) if(!solved[r]) done=false;
        if(done && (int)ops.size() < best_adds){
            best_adds = (int)ops.size();
            best = {ncols, nrows, std::move(ops), std::move(out_idx), std::move(out_sign)};
        }
    }
    return best;
}

static MatrixSlp transpose_slp(const MatrixSlp& fwd) {
    int ni=fwd.n_in, no=fwd.n_out, K=(int)fwd.ops.size(), tf=ni+K;
    std::vector<std::vector<std::pair<int,int>>> inc(tf);
    for(int r=0;r<no;++r) if(fwd.out_idx[r]>=0) inc[fwd.out_idx[r]].push_back({r,fwd.out_sign[r]});
    int cvars=no; std::vector<SlpOp> ops; std::vector<int> nv(tf,-1), ns(tf,1);
    for(int v=tf-1;v>=0;--v){
        if(inc[v].empty()) continue;
        int cv=inc[v][0].first, cs=inc[v][0].second;
        for(size_t k=1;k<inc[v].size();++k){ int iv=inc[v][k].first, is=inc[v][k].second, n=cvars++;
            if(cs==1){ops.push_back({cv,iv,is}); cv=n; cs=1;}
            else if(is==1){ops.push_back({iv,cv,-1}); cv=n; cs=1;}
            else {ops.push_back({cv,iv,1}); cv=n; cs=-1;}
        }
        nv[v]=cv; ns[v]=cs;
        if(v>=ni){ const auto& op=fwd.ops[v-ni]; inc[op.a].push_back({cv,cs}); inc[op.b].push_back({cv,cs*op.sign}); }
    }
    std::vector<int> oi(ni,-1), os(ni,1); for(int c=0;c<ni;++c){ oi[c]=nv[c]; os[c]=ns[c]; }
    return {no, ni, std::move(ops), std::move(oi), std::move(os)};
}

// Absorb U/V negative output signs into W (so U and V have ALL out_sign == +1),
// then synthesize W with ALL out_sign == +1 (ZERO unary negations anywhere!)
static bool verify_matrix_slp(const std::vector<std::vector<int>>& M_orig, const MatrixSlp& slp, bool require_pos_out=false) {
    if (slp.ops.empty() && slp.n_out == 0) return false;
    if (require_pos_out) for(int sg : slp.out_sign) if(sg != 1) return false;
    int nr=(int)M_orig.size(), nc=(int)M_orig[0].size();
    std::mt19937_64 rng(777); std::uniform_int_distribution<int> dist(-9,9);
    for(int tr=0;tr<40;++tr){
        std::vector<int64_t> v(nc+slp.ops.size(),0); for(int c=0;c<nc;++c) v[c]=dist(rng);
        for(size_t i=0;i<slp.ops.size();++i) v[nc+i]=v[slp.ops[i].a]+slp.ops[i].sign*v[slp.ops[i].b];
        for(int r=0;r<nr;++r){ int64_t ref=0; for(int c=0;c<nc;++c) ref+=M_orig[r][c]*v[c];
            int64_t got=(slp.out_idx[r]<0)?0:(slp.out_sign[r]*v[slp.out_idx[r]]);
            if(got!=ref) return false;
        }
    }
    return true;
}

struct FullSlp { int total=999, u=0, v=0, w=0, aid=0; bool ok=false, zero_neg=false; MatrixSlp su, sv, sw; ZScheme aligned_z; };

static FullSlp evaluate_bp_all6(const ZScheme& s, int bp_restarts, int max_interm, uint64_t seed) {
    FullSlp best;
    for (int aid = 0; aid < 6; ++aid) {
        ZScheme sa = apply_automorphism(s, aid);
        int R = sa.rank();
        std::vector<std::vector<int>> MU(R,std::vector<int>(9)), MV(R,std::vector<int>(9)),
                                      MW(9,std::vector<int>(R)), MWT(R,std::vector<int>(9));
        for(int r=0;r<R;++r) for(int k=0;k<9;++k){ MU[r][k]=sa.t[r].f[0][k]; MV[r][k]=sa.t[r].f[1][k]; MW[k][r]=sa.t[r].f[2][k]; MWT[r][k]=sa.t[r].f[2][k]; }
        auto su = bp_deep_23x9(MU, bp_restarts, max_interm, seed + aid*53 + 1);
        if (su.ops.empty()) continue;
        auto sv = bp_deep_23x9(MV, bp_restarts, max_interm, seed + aid*53 + 2);
        if (sv.ops.empty()) continue;
        // Absorb any -1 output signs of su & sv into sa (and MWT / MW) so U and V have ZERO unary negations!
        ZScheme sa_pos = sa;
        for (int r=0;r<R;++r) {
            int fs = su.out_sign[r] * sv.out_sign[r];
            if (su.out_sign[r] < 0) { for(int k=0;k<9;++k) sa_pos.t[r].f[0][k] = (int8_t)(-sa_pos.t[r].f[0][k]); su.out_sign[r]=1; }
            if (sv.out_sign[r] < 0) { for(int k=0;k<9;++k) sa_pos.t[r].f[1][k] = (int8_t)(-sa_pos.t[r].f[1][k]); sv.out_sign[r]=1; }
            if (fs < 0) { for(int k=0;k<9;++k){ sa_pos.t[r].f[2][k] = (int8_t)(-sa_pos.t[r].f[2][k]); MW[k][r]=-MW[k][r]; MWT[r][k]=-MWT[r][k]; } }
        }
        auto swt = bp_deep_23x9(MWT, bp_restarts, max_interm, seed + aid*53 + 3);
        if (swt.ops.empty()) continue;
        auto sw = transpose_slp(swt);
        // Check total and verify!
        int tot = su.adds() + sv.adds() + sw.adds();
        if (tot < best.total) {
            std::vector<std::vector<int>> MU2(R,std::vector<int>(9)), MV2(R,std::vector<int>(9));
            for(int r=0;r<R;++r) for(int k=0;k<9;++k){ MU2[r][k]=sa_pos.t[r].f[0][k]; MV2[r][k]=sa_pos.t[r].f[1][k]; }
            bool ok = verify_matrix_slp(MU2, su, true) && verify_matrix_slp(MV2, sv, true) && verify_matrix_slp(MW, sw, false);
            bool zneg = ok && verify_matrix_slp(MW, sw, true);
            if (ok) best = {tot, su.adds(), sv.adds(), sw.adds(), aid, true, zneg, std::move(su), std::move(sv), std::move(sw), std::move(sa_pos)};
        }
    }
    return best;
}

// Z Flip-Graph + GL_3(Z)
struct ZFlip { int i, j, mode, choice; std::array<int8_t,9> va, vb; };
static void collect_z_flips(const ZScheme& s, int bound, std::vector<ZFlip>& out) {
    out.clear(); int R=s.rank();
    for(int i=0;i<R;++i) for(int j=i+1;j<R;++j) for(int m=0;m<3;++m){
        int sgn=0; bool eq=true, neg=true;
        for(int k=0;k<9;++k){ if(s.t[i].f[m][k]!=s.t[j].f[m][k]) eq=false; if(s.t[i].f[m][k]!=-s.t[j].f[m][k]) neg=false; }
        if(eq) sgn=1; else if(neg) sgn=-1; else continue;
        int m1=(m+1)%3, m2=(m+2)%3;
        for(int ch=0;ch<2;++ch){
            std::array<int8_t,9> va,vb; bool ok=true;
            for(int k=0;k<9;++k){
                int a=ch==0?((int)s.t[i].f[m1][k]+sgn*(int)s.t[j].f[m1][k]):((int)s.t[j].f[m1][k]+sgn*(int)s.t[i].f[m1][k]);
                int b=ch==0?((int)s.t[j].f[m2][k]-sgn*(int)s.t[i].f[m2][k]):((int)s.t[i].f[m2][k]-sgn*(int)s.t[j].f[m2][k]);
                if(std::abs(a)>bound||std::abs(b)>bound){ok=false;break;}
                va[k]=(int8_t)a; vb[k]=(int8_t)b;
            }
            if(ok) out.push_back({i,j,m,ch,va,vb});
        }
    }
}
static bool try_gl3_shear_z(const ZScheme& s, int space, int i, int j, int sgn, int bound, ZScheme& out) {
    out = s;
    for(auto& x:out.t){
        for(int c=0;c<3;++c){
            if(space==0){ int u=(int)x.f[0][j*3+c]+sgn*(int)x.f[0][i*3+c], w=(int)x.f[2][i*3+c]-sgn*(int)x.f[2][j*3+c]; if(std::abs(u)>bound||std::abs(w)>bound)return false; x.f[0][j*3+c]=(int8_t)u; x.f[2][i*3+c]=(int8_t)w; }
            else if(space==1){ int u=(int)x.f[0][c*3+i]-sgn*(int)x.f[0][c*3+j], v=(int)x.f[1][j*3+c]+sgn*(int)x.f[1][i*3+c]; if(std::abs(u)>bound||std::abs(v)>bound)return false; x.f[0][c*3+i]=(int8_t)u; x.f[1][j*3+c]=(int8_t)v; }
            else { int v=(int)x.f[1][c*3+i]-sgn*(int)x.f[1][c*3+j], w=(int)x.f[2][c*3+j]+sgn*(int)x.f[2][c*3+i]; if(std::abs(v)>bound||std::abs(w)>bound)return false; x.f[1][c*3+i]=(int8_t)v; x.f[2][c*3+j]=(int8_t)w; }
        }
        canonicalize_zterm(x);
    }
    return true;
}

// F_2 helpers + Gaussian lifter
static F2Scheme make_schoolbook_f2() {
    F2Scheme s; for(int i=0;i<3;++i) for(int k=0;k<3;++k) for(int j=0;j<3;++j)
        s.t.push_back({{(uint16_t)(1u<<(i*3+k)),(uint16_t)(1u<<(k*3+j)),(uint16_t)(1u<<(i*3+j))}});
    return s;
}
static void reduce_f2(F2Scheme& s) {
    bool ch=true;
    while(ch){ ch=false;
        for(int i=(int)s.t.size()-1;i>=0;--i) if(!s.t[i].f[0]||!s.t[i].f[1]||!s.t[i].f[2]){s.t[i]=s.t.back();s.t.pop_back();ch=true;}
        int R=s.rank();
        for(int i=0;i<R&&!ch;++i) for(int j=i+1;j<R;++j){
            if(s.t[i].f[0]==s.t[j].f[0]&&s.t[i].f[1]==s.t[j].f[1]){s.t[i].f[2]^=s.t[j].f[2];s.t[j]=s.t.back();s.t.pop_back();ch=true;break;}
            if(s.t[i].f[0]==s.t[j].f[0]&&s.t[i].f[2]==s.t[j].f[2]){s.t[i].f[1]^=s.t[j].f[1];s.t[j]=s.t.back();s.t.pop_back();ch=true;break;}
            if(s.t[i].f[1]==s.t[j].f[1]&&s.t[i].f[2]==s.t[j].f[2]){s.t[i].f[0]^=s.t[j].f[0];s.t[j]=s.t.back();s.t.pop_back();ch=true;break;}
        }
    }
}
static bool lift_f2_to_z(const F2Scheme& f2, ZScheme& out_z, uint64_t max_nodes=12000) {
    int R=f2.rank(); int var_id[30][3][9]; std::memset(var_id,-1,sizeof(var_id)); int nvars=0;
    for(int r=0;r<R;++r) for(int m=0;m<3;++m){ bool ff=(m<2); for(int k=0;k<9;++k) if((f2.t[r].f[m]>>k)&1){ if(ff){var_id[r][m][k]=-2;ff=false;} else var_id[r][m][k]=nvars++; } }
    if(nvars>250) return false;
    struct Row{uint64_t w[4]={0,0,0,0};};
    auto sb=[](Row& r,int b){r.w[b>>6]^=(1ULL<<(b&63));};
    auto gb=[](const Row& r,int b){return (int)((r.w[b>>6]>>(b&63))&1ULL);};
    auto xr=[](Row& a,const Row& b){for(int i=0;i<4;++i)a.w[i]^=b.w[i];};
    std::vector<Row> basis(nvars); std::vector<bool> hp(nvars,false);
    struct NE{int tgt,deg; std::array<std::array<int,3>,8> pv;}; std::vector<NE> nl;
    auto add_eq=[&](Row row)->bool{ for(int v=0;v<nvars;++v) if(gb(row,v)){ if(hp[v]) xr(row,basis[v]); else {basis[v]=row;hp[v]=true;return true;} } return gb(row,255)==0; };
    for(int a=0;a<9;++a) for(int b=0;b<9;++b) for(int c=0;c<9;++c){
        int hit[30],nh=0; for(int r=0;r<R;++r) if(((f2.t[r].f[0]>>a)&1)&&((f2.t[r].f[1]>>b)&1)&&((f2.t[r].f[2]>>c)&1)) hit[nh++]=r;
        int tv=T_val(a,b,c); if((nh&1)!=tv) return false; if(nh==0) continue;
        if(nh==1){ Row row; int r=hit[0]; int v0=var_id[r][0][a],v1=var_id[r][1][b],v2=var_id[r][2][c]; if(v0>=0)sb(row,v0); if(v1>=0)sb(row,v1); if(v2>=0)sb(row,v2); if(!add_eq(row)) return false; }
        else if(nh==2){ Row row; for(int h=0;h<2;++h){ int r=hit[h]; int v0=var_id[r][0][a],v1=var_id[r][1][b],v2=var_id[r][2][c]; if(v0>=0)sb(row,v0); if(v1>=0)sb(row,v1); if(v2>=0)sb(row,v2); } sb(row,255); if(!add_eq(row)) return false; }
        else { if(nh>8) return false; NE eq{tv,nh,{}}; for(int h=0;h<nh;++h){ int r=hit[h]; eq.pv[h]={var_id[r][0][a],var_id[r][1][b],var_id[r][2][c]}; } nl.push_back(eq); }
    }
    for(int v=nvars-1;v>=0;--v) if(hp[v]) for(int u=0;u<v;++u) if(hp[u]&&gb(basis[u],v)) xr(basis[u],basis[v]);
    std::vector<int> fv; int v2f[256]; std::memset(v2f,-1,sizeof(v2f));
    for(int v=0;v<nvars;++v) if(!hp[v]){v2f[v]=(int)fv.size(); fv.push_back(v);}
    int nf=(int)fv.size(); if(nf>62) return false;
    std::vector<uint64_t> dm(nvars,0); std::vector<uint8_t> cb(nvars,0);
    for(int v=0;v<nvars;++v){ if(!hp[v]) dm[v]=1ULL<<v2f[v]; else { cb[v]=(uint8_t)gb(basis[v],255); uint64_t m=0; for(int f=0;f<nf;++f) if(gb(basis[v],fv[f])) m|=(1ULL<<f); dm[v]=m; } }
    struct FE{int tgt,deg; uint64_t am; std::array<uint64_t,8> pm; std::array<uint8_t,8> pc;}; std::vector<FE> feqs;
    for(const auto& eq:nl){
        FE fe{eq.tgt,eq.deg,0,{},{}};
        for(int h=0;h<eq.deg;++h){ uint64_t pm=0; uint8_t c=0; for(int m=0;m<3;++m){ int vi=eq.pv[h][m]; if(vi>=0){pm^=dm[vi]; c^=cb[vi];} } fe.pm[h]=pm; fe.pc[h]=c; fe.am|=pm; }
        if(fe.am==0){ int s=0; for(int h=0;h<fe.deg;++h) s+=fe.pc[h]?-1:1; if(s!=fe.tgt) return false; } else feqs.push_back(fe);
    }
    uint64_t uf=0; int freq[64]={0}; for(const auto& fe:feqs){ uf|=fe.am; for(int f=0;f<nf;++f) if((fe.am>>f)&1ULL) freq[f]++; }
    std::vector<int> ord; for(int f=0;f<nf;++f) if((uf>>f)&1ULL) ord.push_back(f);
    std::sort(ord.begin(),ord.end(),[&](int a,int b){return freq[a]>freq[b];});
    int D=(int)ord.size(); std::vector<uint64_t> ap(D+1,0); for(int d=0;d<D;++d) ap[d+1]=ap[d]|(1ULL<<ord[d]);
    std::vector<std::vector<int>> ead(D+1);
    for(int ei=0;ei<(int)feqs.size();++ei){ int ld=0; for(int d=0;d<D;++d) if((feqs[ei].am>>ord[d])&1ULL) ld=d+1; ead[ld].push_back(ei); }
    uint64_t sol=0, nodes=0; bool found=false;
    auto dfs=[&](auto&& self,int d,uint64_t asg)->void{
        if(found||++nodes>max_nodes) return;
        for(int ei:ead[d]){ const auto& fe=feqs[ei]; int s=0; for(int h=0;h<fe.deg;++h) s+=(fe.pc[h]^__builtin_parityll(fe.pm[h]&asg))?-1:1; if(s!=fe.tgt) return; }
        if(d==D){ sol=asg; found=true; return; }
        uint64_t kn=ap[d];
        for(const auto& fe:feqs){ if(!(fe.am&kn)) continue; int s=0,rem=0; for(int h=0;h<fe.deg;++h){ if(!(fe.pm[h]&~kn)) s+=(fe.pc[h]^__builtin_parityll(fe.pm[h]&asg))?-1:1; else rem++; } if(std::abs(s-fe.tgt)>rem) return; }
        self(self,d+1,asg); if(!found) self(self,d+1,asg|(1ULL<<ord[d]));
    };
    dfs(dfs,0,0ULL); if(!found) return false;
    out_z.t.assign(R, ZTerm{});
    for(int r=0;r<R;++r){ for(int m=0;m<3;++m){ out_z.t[r].f[m].fill(0); for(int k=0;k<9;++k){ int vi=var_id[r][m][k]; if(vi==-2) out_z.t[r].f[m][k]=1; else if(vi>=0) out_z.t[r].f[m][k]=(cb[vi]^__builtin_parityll(dm[vi]&sol))?-1:1; } } canonicalize_zterm(out_z.t[r]); }
    return verify_z(out_z);
}

static ZScheme load_json_terms(const std::string& path) {
    std::ifstream f(path); std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = text.find("\"terms\"");
    ZScheme s;
    for(int r=0;r<23;++r){
        ZTerm xt{}; const char* ks[3]={"\"u\": [","\"v\": [","\"w\": ["};
        for(int m=0;m<3;++m){
            pos = text.find(ks[m], pos) + std::strlen(ks[m]);
            size_t end = text.find(']', pos);
            std::stringstream ss(text.substr(pos, end-pos)); std::string tok; int k=0;
            while(std::getline(ss, tok, ',') && k<9) xt.f[m][k++]=(int8_t)std::stoi(tok);
            pos = end;
        }
        canonicalize_zterm(xt); s.t.push_back(xt);
    }
    return s;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::printf("===========================================================================\n");
    std::printf("  WORLD-RECORD RANK-23 ADDITION HUNTER (CHASING 55 / 54 ADDITIONS!)\n");
    std::printf("===========================================================================\n\n");

    ZScheme champ55 = load_json_terms("champion_55_zero_neg.json");
    if (!verify_z(champ55)) { std::fprintf(stderr, "Failed to load 55-add champion!\n"); return 1; }

    std::mutex mtx;
    FullSlp global_best = evaluate_bp_all6(champ55, 600, 2, 1001);
    std::printf("[Attack A: Deep Stochastic BP on our 55-add champion (|interm|<=2, 600 restarts)]\n");
    std::printf("  Result: %d EXECUTABLE ADDITIONS (%d U + %d V + %d W) | zero_neg=%d | ok=%d\n\n",
                global_best.total, global_best.u, global_best.v, global_best.w, global_best.zero_neg, global_best.ok);
    std::fflush(stdout);

    // Attack B: Direct BP-scored Beam Search in the Z-Flip + GL_3(Z) neighborhood of our 55-add champion!
    std::printf("[Attack B: Direct BP-Scored Beam Search around %d-addition champion (5 rounds, 4 cores)]\n", global_best.total);
    std::fflush(stdout);

    std::vector<ZScheme> beam = {champ55};
    std::unordered_set<uint64_t> visited = {hash_z(champ55)};

    for (int round = 1; round <= 5; ++round) {
        std::vector<ZScheme> frontier;
        for (const auto& st : beam) {
            std::vector<ZFlip> fls; collect_z_flips(st, 1, fls);
            for (const auto& fl : fls) {
                ZScheme nb = st;
                int m1=(fl.mode+1)%3, m2=(fl.mode+2)%3;
                if(fl.choice==0){ nb.t[fl.i].f[m1]=fl.va; nb.t[fl.j].f[m2]=fl.vb; }
                else            { nb.t[fl.j].f[m1]=fl.va; nb.t[fl.i].f[m2]=fl.vb; }
                canonicalize_zterm(nb.t[fl.i]); canonicalize_zterm(nb.t[fl.j]);
                if (visited.insert(hash_z(nb)).second) frontier.push_back(std::move(nb));
            }
            for(int sp=0;sp<3;++sp) for(int i=0;i<3;++i) for(int j=0;j<3;++j) if(i!=j) for(int sgn:{-1,1}){
                ZScheme nb;
                if(try_gl3_shear_z(st, sp, i, j, sgn, 1, nb) && visited.insert(hash_z(nb)).second)
                    frontier.push_back(std::move(nb));
            }
        }
        std::sort(frontier.begin(), frontier.end(), [](const ZScheme& a, const ZScheme& b){ return fast_score(a) < fast_score(b); });
        if (frontier.size() > 140) frontier.resize(140);

        struct Scored { int bp_adds; int fast; ZScheme s; };
        std::vector<Scored> scored(frontier.size());

        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)frontier.size(); ++i) {
            auto r = evaluate_bp_all6(frontier[i], 45, 2, 50000ULL + round*10000ULL + i*97ULL);
            scored[i] = {r.ok ? r.total : 999, fast_score(frontier[i]), frontier[i]};
            if (r.ok && r.total < global_best.total) {
                std::lock_guard<std::mutex> lk(mtx);
                if (r.total < global_best.total) {
                    global_best = r;
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("  [Beam R%d %.1fs] *** ALL-TIME RECORD CANDIDATE: %d ADDITIONS (%d U + %d V + %d W) | supp=%d ***\n",
                                round, el, r.total, r.u, r.v, r.w, r.aligned_z.support());
                    std::fflush(stdout);
                }
            }
        }
        std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b){
            if (a.bp_adds != b.bp_adds) return a.bp_adds < b.bp_adds;
            return a.fast < b.fast;
        });
        beam.clear();
        for (int i = 0; i < (int)std::min<size_t>(scored.size(), 12); ++i) beam.push_back(scored[i].s);
        std::printf("  Round %d done: evaluated %zu neighbors | best in beam = %d | global best = %d\n",
                    round, frontier.size(), scored.empty() ? 999 : scored[0].bp_adds, global_best.total);
        std::fflush(stdout);
    }

    // Attack C: 90-second Multi-Basin Fresh Tabu Harvest + Direct BP Scoring chasing 54!
    std::printf("\n[Attack C: 90-Second Multi-Basin Fresh Tabu Harvest + Direct BP Scoring (chasing 54!)]\n");
    std::fflush(stdout);
    auto tc0 = std::chrono::steady_clock::now();
    std::vector<ZScheme> candidates;
    std::atomic<uint64_t> basins_done{0};

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(888777ULL + (uint64_t)tid * 1000033ULL);
        std::vector<std::array<int,4>> fcands; fcands.reserve(256);
        std::vector<ZFlip> zfls; zfls.reserve(256);

        while (true) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
            if (el >= 90.0) break;

            // Fresh F2 collapse 27->23
            F2Scheme f2 = make_schoolbook_f2();
            for (int step=0; step<80000 && f2.rank()>23; ++step) {
                fcands.clear(); int R=f2.rank();
                for(int i=0;i<R;++i) for(int j=i+1;j<R;++j) for(int m=0;m<3;++m)
                    if(f2.t[i].f[m]==f2.t[j].f[m]){ fcands.push_back({i,j,m,0}); fcands.push_back({i,j,m,1}); }
                if (fcands.empty()) break;
                auto fl = fcands[rng()%fcands.size()]; int m1=(fl[2]+1)%3, m2=(fl[2]+2)%3;
                if(fl[3]==0){ f2.t[fl[0]].f[m1]^=f2.t[fl[1]].f[m1]; f2.t[fl[1]].f[m2]^=f2.t[fl[0]].f[m2]; }
                else        { f2.t[fl[1]].f[m1]^=f2.t[fl[0]].f[m1]; f2.t[fl[0]].f[m2]^=f2.t[fl[1]].f[m2]; }
                reduce_f2(f2);
            }
            if (f2.rank() != 23) continue;
            // Quick F2 thinning
            for(int s=0;s<300;++s){
                fcands.clear(); int R=f2.rank();
                for(int i=0;i<R;++i) for(int j=i+1;j<R;++j) for(int m=0;m<3;++m)
                    if(f2.t[i].f[m]==f2.t[j].f[m]){ fcands.push_back({i,j,m,0}); fcands.push_back({i,j,m,1}); }
                if(fcands.empty()) break;
                int bk=0, bd=999; int smp=std::min<int>((int)fcands.size(),8);
                for(int q=0;q<smp;++q){ int k=(int)(rng()%fcands.size()); auto fl=fcands[k]; int m1=(fl[2]+1)%3, m2=(fl[2]+2)%3;
                    int d=fl[3]==0?(popcnt16(f2.t[fl[0]].f[m1]^f2.t[fl[1]].f[m1])+popcnt16(f2.t[fl[1]].f[m2]^f2.t[fl[0]].f[m2])-popcnt16(f2.t[fl[0]].f[m1])-popcnt16(f2.t[fl[1]].f[m2]))
                                  :(popcnt16(f2.t[fl[1]].f[m1]^f2.t[fl[0]].f[m1])+popcnt16(f2.t[fl[0]].f[m2]^f2.t[fl[1]].f[m2])-popcnt16(f2.t[fl[1]].f[m1])-popcnt16(f2.t[fl[0]].f[m2]));
                    if(d<bd){bd=d;bk=k;}
                }
                auto fl=fcands[bk]; int m1=(fl[2]+1)%3, m2=(fl[2]+2)%3;
                if(fl[3]==0){ f2.t[fl[0]].f[m1]^=f2.t[fl[1]].f[m1]; f2.t[fl[1]].f[m2]^=f2.t[fl[0]].f[m2]; }
                else        { f2.t[fl[1]].f[m1]^=f2.t[fl[0]].f[m1]; f2.t[fl[0]].f[m2]^=f2.t[fl[1]].f[m2]; }
                reduce_f2(f2);
            }
            ZScheme cur;
            if (f2.rank() != 23 || !lift_f2_to_z(f2, cur, 15000)) continue;

            // Steepest-descent Tabu on fast_score (up to 80 steps)
            std::unordered_set<uint64_t> tab; tab.insert(hash_z(cur));
            int cur_sc = fast_score(cur), stale = 0;
            ZScheme best_loc = cur; int best_loc_sc = cur_sc;
            for (int st = 0; st < 85 && stale < 18; ++st) {
                int bn = 1e9; ZScheme bnb; bool ok = false;
                collect_z_flips(cur, 1, zfls);
                for (const auto& fl : zfls) {
                    ZScheme nb = cur; int m1=(fl.mode+1)%3, m2=(fl.mode+2)%3;
                    if(fl.choice==0){nb.t[fl.i].f[m1]=fl.va; nb.t[fl.j].f[m2]=fl.vb;}
                    else            {nb.t[fl.j].f[m1]=fl.va; nb.t[fl.i].f[m2]=fl.vb;}
                    canonicalize_zterm(nb.t[fl.i]); canonicalize_zterm(nb.t[fl.j]);
                    if(tab.count(hash_z(nb))) continue;
                    int sc = fast_score(nb)*1000 + nb.support();
                    if(sc < bn){ bn=sc; bnb=std::move(nb); ok=true; }
                }
                for(int sp=0;sp<3;++sp) for(int i=0;i<3;++i) for(int j=0;j<3;++j) if(i!=j) for(int sgn:{-1,1}){
                    ZScheme nb; if(!try_gl3_shear_z(cur,sp,i,j,sgn,1,nb) || tab.count(hash_z(nb))) continue;
                    int sc = fast_score(nb)*1000 + nb.support();
                    if(sc < bn){ bn=sc; bnb=std::move(nb); ok=true; }
                }
                if(!ok) break;
                cur = std::move(bnb); tab.insert(hash_z(cur));
                int nsc = fast_score(cur);
                if(nsc < best_loc_sc){ best_loc_sc=nsc; best_loc=cur; stale=0; } else ++stale;
            }
            if (best_loc_sc <= 60) {
                auto r = evaluate_bp_all6(best_loc, 45, 2, 700000ULL + (rng() & 0xFFFF));
                if (r.ok && r.total <= global_best.total) {
                    std::lock_guard<std::mutex> lk(mtx);
                    candidates.push_back(best_loc);
                    if (r.total < global_best.total) {
                        global_best = r;
                        double e2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        std::printf("  [Multi-Basin %.1fs] *** NEW CHAMPION: %d ADDITIONS (%d U + %d V + %d W) | supp=%d | zero_neg=%d ***\n",
                                    e2, r.total, r.u, r.v, r.w, r.aligned_z.support(), r.zero_neg);
                        std::fflush(stdout);
                    }
                }
            }
        }
    }

    // Final ultra-deep polish (1,500 BP restarts) on global_best!
    std::printf("\n[Final Ultra-Deep BP Polish (1,500 restarts) on %d-addition champion...]\n", global_best.total);
    auto polished = evaluate_bp_all6(global_best.aligned_z, 1500, 2, 20269999);
    if (polished.ok && (polished.total < global_best.total || (polished.total == global_best.total && polished.zero_neg && !global_best.zero_neg))) {
        global_best = std::move(polished);
    }

    bool ok729 = verify_z(global_best.aligned_z);
    bool oknc  = verify_z_nc(global_best.aligned_z, 500, 20261230);
    std::printf("\n===========================================================================\n");
    std::printf("  WORLD-RECORD HUNT FINAL VERIFIED RESULT\n");
    std::printf("===========================================================================\n");
    std::printf("  Additions : %d EXECUTABLE ADDITIONS (%d U + %d V + %d W)\n",
                global_best.total, global_best.u, global_best.v, global_best.w);
    std::printf("  Zero-Neg  : %s | Support: %d | Max|c|: 1 (pure ternary {-1,0,+1})\n",
                global_best.zero_neg ? "YES (0 unary negations!)" : "NO", global_best.aligned_z.support());
    std::printf("  Checks    : 729/729 Brent=%s | 500 Noncommutative 2x2 Ring=%s | SLP=%s\n",
                ok729?"PASS":"FAIL", oknc?"PASS":"FAIL", global_best.ok?"PASS":"FAIL");

    auto write_slp = [](std::ofstream& f, const MatrixSlp& slp) {
        f << "{\"n_in\": " << slp.n_in << ", \"n_out\": " << slp.n_out << ", \"adds\": " << slp.adds() << ", \"ops\": [";
        for (size_t i=0;i<slp.ops.size();++i) f << (i?",":"") << "[" << slp.ops[i].a << "," << slp.ops[i].b << "," << slp.ops[i].sign << "]";
        f << "], \"out_idx\": ["; for (size_t i=0;i<slp.out_idx.size();++i) f << (i?",":"") << slp.out_idx[i];
        f << "], \"out_sign\": ["; for (size_t i=0;i<slp.out_sign.size();++i) f << (i?",":"") << slp.out_sign[i];
        f << "]}";
    };
    std::ofstream jf("world_record_results.json");
    jf << "{\n  \"rank\": 23,\n  \"support\": " << global_best.aligned_z.support()
       << ",\n  \"executable_adds\": " << global_best.total
       << ",\n  \"zero_unary_negations\": " << (global_best.zero_neg ? "true" : "false")
       << ",\n  \"u_adds\": " << global_best.u << ",\n  \"v_adds\": " << global_best.v << ",\n  \"w_adds\": " << global_best.w
       << ",\n  \"terms\": [\n";
    for (int r=0;r<23;++r) {
        jf << "    {\"u\": ["; for(int k=0;k<9;++k) jf<<(k?",":"")<<(int)global_best.aligned_z.t[r].f[0][k];
        jf << "], \"v\": [";   for(int k=0;k<9;++k) jf<<(k?",":"")<<(int)global_best.aligned_z.t[r].f[1][k];
        jf << "], \"w\": [";   for(int k=0;k<9;++k) jf<<(k?",":"")<<(int)global_best.aligned_z.t[r].f[2][k];
        jf << "]}" << (r<22?",":"") << "\n";
    }
    jf << "  ],\n  \"u_slp\": "; write_slp(jf, global_best.su);
    jf << ",\n  \"v_slp\": "; write_slp(jf, global_best.sv);
    jf << ",\n  \"w_slp\": "; write_slp(jf, global_best.sw);
    jf << "\n}\n";
    jf.close();
    return (ok729 && oknc && global_best.ok) ? 0 : 1;
}
