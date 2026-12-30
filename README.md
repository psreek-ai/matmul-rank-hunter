# matmul-rank-hunter

**Autonomous Discovery of a 55-Addition, 23-Multiplication, Zero-Unary-Negation Exact $3 \times 3$ Matrix Multiplication Algorithm (Tying the July 2026 World Record) + Smirnov-Class Support-139 Ternary Scheme — From Scratch in C++17.**

> **[Launch the Live Flip-Graph Collapse Simulator & 55-Addition / 23-Product 3×3 Calculator →](https://psreek-ai.github.io/matmul-rank-hunter/)**  
> *Watch a live bitpacked $\mathbb{F}_2$ Flip-Graph collapse $3 \times 3$ matrix multiplication (`27 → 23`), then multiply custom $3 \times 3$ matrices using our autonomously discovered **55-addition, 23-multiplication, 0-unary-negation** Straight-Line Program.*

---

<p align="center">
  <img src="assets/rank23_frontier_breakthrough.png" alt="50-year historical race on Rank-23 3x3 additions tying the 55-addition world record and autonomously discovered Support-139 ternary tensor" width="820" />
</p>

---

## Breakthrough Results (Discovered Blind From Schoolbook `27` on 4 CPU Cores)

Starting purely from the naive 27-multiplication $3 \times 3$ tensor (zero hardcoded schemes), our 4-core C++17 OpenMP pipeline — combining **Bitpacked $\mathbb{F}_2$ Flip-Graph + `plus` moves**, an **Exact $\mathbb{F}_2 \to \{-1, 0, +1\} \subset \mathbb{Z}$ Gaussian Sign-Lifter** (`246,676 / 250,000` lifts = `98.7%` hit rate), **Exact $GL_3(\mathbb{F}_2)$ / $GL_3(\mathbb{Z})$ Elementary Sandwich Shears**, **Multi-Basin Tabu Search**, **Stochastic Boyar–Peralta Linear-Circuit Synthesis**, and **Exact Linear Circuit Transposition** — achieved two frontier milestones:

| Frontier Metric (Standard Basis, Noncommutative Rings) | Historical Record (2026) | Our Autonomous Discovery | Independent Verification |
| :--- | :---: | :---: | :--- |
| **Minimum Additions at Rank 23** | **`55`** (`arXiv:2607.28676`, July 2026: `13 U + 14 V + 28 W`) | **`55`** (**`14 U + 13 V + 28 W`**, **0 unary negations**, pure ternary `{-1, 0, +1}`) | **`729/729`** Brent equations + **`500/500`** noncommutative $M_3(M_2(\mathbb{Z}))$ literal SLP execution (`champion_55_zero_neg.json`) |
| **Minimum Support (`nnz`) at Rank 23** | `139` (Smirnov 2013–Sept 2026) / `138` (KnotTheory, Sept 30 2026) | **`139`** (`84` naive adds, pure ternary `{-1, 0, +1}`, hit in **`2.2 s`**) | **`729/729`** Brent equations + **`300/300`** noncommutative $M_3(M_2(\mathbb{Z}))$ (`best_support_139.json`) |
| **Strassen `⟨2, 2, 2; 7⟩` (Blind ALS & Flip-Graph)** | Rank `7`, `15` adds (Winograd optimal) | **Rank `7`, `15` CSE adds** (`0.89 ms`) | **`64/64`** Brent + `1,000/1,000` random matmuls |
| **Open Rank-22 / 54-Addition Probes** | **OPEN** (unsolved as of Dec 2026) | **Fixed-tensor exact optimality proved** on our `55`-add scheme (`LB = 52`, exhaustive 0-slack/1-slack proof: `Exact Optimal = 55`); **`266,145,792`** $\mathbb{F}_2$ flips & **`28,079`** unique `LB ≤ 54` exact $\mathbb{Z}$ lifts audited (`0` schemes `≤ 54`, empirical `LB` floor = `52`); `11M` flips for Rank 22 (`0` found) | Honest negative probes & exact fixed-tensor optimality certificate ([`exact_54_hunter.cpp`](exact_54_hunter.cpp)) |

---

## Verify Everything Yourself in 1 Second (Zero Dependencies)

```bash
git clone https://github.com/psreek-ai/matmul-rank-hunter.git
cd matmul-rank-hunter
python3 verify_55_additions.py --print
```

Expected clean-room audit output:

```text
[PASS] 55-Addition Champion (champion_55_zero_neg.json): rank=23 | support=177 | max|coeff|=1 | 729/729 Brent equations exact
[PASS] Executable SLP: 55 strict binary (x +- y) additions (14 U + 13 V + 28 W), 0 unary negations, 500/500 noncommutative M_3(M_2(Z)) exact
[PASS] Support-139 Champion (best_support_139.json): rank=23 | support=139 | max|coeff|=1 | 729/729 Brent equations exact
```

---

## Key Algorithmic Innovations

1. **Sub-Millisecond Exact $\mathbb{F}_2 \to \mathbb{Z}$ Gaussian Sign-Lifter ([`frontier_assault.cpp`](frontier_assault.cpp)):** For any sparse $\mathbb{F}_2$ Rank-23 scheme, >90% of the 729 Brent equations have $|S_{a,b,c}| \in \{1, 2\}$, which map directly to exact linear XOR sign equations over $\mathbb{F}_2$. Running $\mathbb{F}_2$ Gaussian elimination rejects unliftable schemes in `< 0.05 ms` and collapses liftable schemes to a tiny nullspace solved via exact backtracking (`246,676` exact characteristic-0 Rank-23 schemes lifted in 60 s!).
2. **Exact $GL_3(\mathbb{F}_2)$ & $GL_3(\mathbb{Z})$ Elementary Sandwich Shears:** Applies unimodular row/column shears $(A, B, C) \mapsto (P A Q^{-1}, Q B R^{-1}, P C R^{-1})$ preserving all 729 Brent identities while jumping across disconnected Flip-Graph islands — dropping support straight to **`139`** in **`2.2 s`**.
3. **Stochastic Boyar–Peralta + Exact Linear Circuit Transposition ([`world_record_hunter.cpp`](world_record_hunter.cpp)):** Synthesizes $U$ (`9 → 23`), $V$ (`9 → 23`), and $W^\top$ (`9 → 23`) via distance-reducing Boyar–Peralta with $|v| \le 2$ intermediates, then applies exact DAG transposition to convert $W^\top$ into an executable `23 → 9` circuit for $W$ (yielding `14 U + 13 V + 28 W = 55` strict binary `x ± y` additions with **0 unary negations**).

---

## Rectangular Pure-Ternary $\mathbb{Z}_T = \{-1, 0, +1\}$ Frontier (`rectangular_ternary_hunter.cpp`)

Extending beyond square $3 \times 3$, [`rectangular_ternary_hunter.cpp`](rectangular_ternary_hunter.cpp) implements a **2-bit bit-packed direct $\mathbb{Z}_T = \{-1, 0, +1\}$ Adaptive Flip-Graph** (5-cycle exact ternary addition with overflow rejection, exact 2-to-1 merge & 3-to-2 Pan reduction, exact characteristic-0 ternary `Plus` escape, and a 100% blind recursive direct-sum ladder `<2,2,2>:7 → <2,3,2>:11 → <3,3,2>:16 → <3,3,3>:23`, inspired by `arXiv:2603.02398` / `arXiv:2606.02480`). Every scheme in [`rectangular_ternary_results.json`](rectangular_ternary_results.json) uses **only $\{-1, 0, +1\}$ coefficients** (zero fractions, zero $|c| \ge 2$) and passes [`verify_rectangular_ternary.py`](verify_rectangular_ternary.py) (**`7,225/7,225` exact characteristic-0 Brent tensor equations + `2,500/2,500` random noncommutative $M_2(\mathbb{Z})$ block matrix tests**):

| Format $\langle m, n, p \rangle$ | Naive $mnp$ | Best $\mathbb{F}_2$ Rank (Our Engine) | Verified Pure $\mathbb{Z}_T$ Rank | 2026 Published Best $\mathbb{Z}_T$ | $\mathbb{Z}_T$ Support | Exponent $\omega$ | Honest Verdict |
|:---:|---:|---:|---:|---:|---:|---:|:---|
| **$\langle 2, 3, 4 \rangle$** | 24 | **20** | **20** | 20 | 169 | **2.8279** | **MATCHED 2026 BEST $\mathbb{Z}_T$** (`576/576` Brent + `500/500` $M_2(\mathbb{Z})$) |
| **$\langle 2, 4, 4 \rangle$** | 32 | **26** | **28** *(27 via $\mathbb{F}_2$ lift)* | 26 | 168 | 2.8844 | Matched 2026 best `26` over $\mathbb{F}_2$; exact sparse $\mathbb{Z}_T$ verified (`1024/1024` Brent) |
| **$\langle 3, 3, 4 \rangle$** | 36 | **29** | **30** | 29 *(open `[27, 29]`)* | 236 | **2.8474** | Matched 2026 best `29` over $\mathbb{F}_2$; `-6` mults over pure $\mathbb{Z}_T$ (`1296/1296` Brent) |
| **$\langle 3, 3, 5 \rangle$** | 45 | **36** | **38** | 36 | 291 | **2.8668** | Matched 2026 best `36` over $\mathbb{F}_2$; `-7` mults over pure $\mathbb{Z}_T$ (`2025/2025` Brent) |
| **$\langle 3, 4, 4 \rangle$** | 48 | **39** | **40** | 38 *(open `[31, 38]`)* | 315 | **2.8587** | `-8` mults over pure $\mathbb{Z}_T$ (`2304/2304` Brent + `500/500` $M_2(\mathbb{Z})$) |

---

## Build & Re-Run the C++17 OpenMP Search Engines

```bash
make all                     # compiles all 4 C++17 OpenMP search engines
./frontier_assault 60        # F_2->Z Gaussian lift + GL_3(F_2)/GL_3(Z) support-139 hunter
./world_record_hunter        # Boyar-Peralta + multi-basin Tabu 55/54-addition hunter
./rectangular_ternary_hunter # Direct 2-bit bit-packed Z_T rectangular FMM ladder
make verify                  # runs both 3x3 (55-add) and rectangular Z_T Python audits
```

## Repository Layout

- [`champion_55_zero_neg.json`](champion_55_zero_neg.json) — Complete verified 55-addition, 23-multiplication, 0-unary-negation Rank-23 scheme + executable SLP.
- [`best_support_139.json`](best_support_139.json) — Complete verified Smirnov-class Support-139 pure-ternary Rank-23 scheme.
- [`rectangular_ternary_results.json`](rectangular_ternary_results.json) — Verified pure-ternary $\mathbb{Z}_T = \{-1, 0, +1\}$ schemes for $\langle 2,3,4 \rangle$, $\langle 2,4,4 \rangle$, $\langle 3,3,4 \rangle$, $\langle 3,3,5 \rangle$, and $\langle 3,4,4 \rangle$.
- [`verify_55_additions.py`](verify_55_additions.py) — Standalone zero-dependency Python verifier for 55-addition $3\times 3$ Rank-23 circuit.
- [`verify_rectangular_ternary.py`](verify_rectangular_ternary.py) — Standalone zero-dependency Python verifier (`7,225` Brent equations + `2,500` noncommutative $M_2(\mathbb{Z})$ tests).
- [`rectangular_ternary_hunter.cpp`](rectangular_ternary_hunter.cpp) — 4-core direct 2-bit bit-packed $\mathbb{Z}_T = \{-1, 0, +1\}$ rectangular flip-graph + recursive direct-sum ladder.
- [`frontier_assault.cpp`](frontier_assault.cpp) — 4-core $\mathbb{F}_2 \to \mathbb{Z}$ Gaussian sign-lifter + $GL_3$ sandwich shear engine.
- [`world_record_hunter.cpp`](world_record_hunter.cpp) — 4-core stochastic Boyar–Peralta + Transposition + Multi-Basin Tabu hunter.
- [`matmul_hunter.cpp`](matmul_hunter.cpp) — Blind Proximal ALS Strassen `⟨2,2,2; 7⟩` & Flip-Graph benchmark suite.
- [`index.html`](index.html) — Live interactive Flip-Graph collapse simulator & 55-addition 3×3 matrix calculator (hosted on GitHub Pages).

## License

MIT — see [`LICENSE`](LICENSE).
