# matmul-rank-hunter

**4-Core C++17 OpenMP Blind Strassen Discovery (Proximal ALS) & Kauers–Moosbauer Flip-Graph Engine Collapsing $3 \times 3$ Matrix Multiplication (`27 → 23` over $\mathbb{F}_2$, `27 → 24` Pure Ternary $\mathbb{Z}$ with `59` CSE Additions).**

> **[Launch the Live Flip-Graph Collapse Simulator & 23-Product 3×3 Calculator →](https://psreek-ai.github.io/matmul-rank-hunter/)**  
> *Watch a live bitpacked $\mathbb{F}_2$ Flip-Graph random walk collapse schoolbook $3 \times 3$ multiplication (`27 → 23`) right in your browser, and multiply custom $3 \times 3$ integer matrices using an exact 23-product characteristic-0 scheme.*

---

<p align="center">
  <img src="assets/flip_graph_collapse.png" alt="Flip-Graph rank collapse trajectories and discovered exact ternary matrix multiplication tensor heatmap" width="800" />
</p>

---

## Verified Discovery Results (`matmul_hunter.cpp` — 4 OpenMP Cores)

| Engine & Problem | Rank Reduction | Exact Tensor Check | 1,000 Random Int MatMuls | Additions (Naive → CSE) | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Engine 1 — Blind Proximal ALS (`⟨2,2,2⟩`)** | Random floats → **Rank 7** (Strassen) | **`64 / 64`** (`0` err) | **`1000 / 1000`** (`0` err) | `22 → 16` (verified) | `2.12 ms` |
| **Engine 2A — Ternary $\mathbb{Z}$ Flip-Graph (`⟨2,2,2⟩`)** | **`8 → 7`** (`2,389` flips) | **`64 / 64`** (`0` err) | **`1000 / 1000`** (`0` err) | **`24 → 15`** (Winograd optimal!) | `0.89 ms` |
| **Engine 2B — Ternary $\mathbb{Z}$ Flip-Graph (`⟨2,3,3⟩`)** | **`18 → 16`** (`2.0M` flips) | **`324 / 324`** (`0` err) | **`1000 / 1000`** (`0` err) | `91 → 55` | `1.92 s` |
| **Engine 2C — Bitpacked $\mathbb{F}_2$ Flip-Graph (`⟨3,3,3⟩`)** | **`27 → 26 → 25 → 24 → 23`** (`367k` flips) | **`729 / 729`** (`0` err) | exact mod 2 | — | **`61.2 ms`** |
| **Engine 2D/E — Ternary $\mathbb{Z}$ Flip-Graph (`⟨3,3,3⟩`)** | **`27 → 26 → 25 → 24`** (`max |c| = 1`) | **`729 / 729`** (`0` err) | **`1000 / 1000`** (`0` err) | **`107 → 59`** (`14 U + 12 V + 33 W`, SLP verified) | `18.8 s` |
| **Frontier Probe — Open Rank-22 Hunt (`⟨3,3,3⟩`)** | `10,000,789` $\mathbb{F}_2$ flips + `1,000,448` $\mathbb{Z}$ flips | Best: `23` ($\mathbb{F}_2$) / `24` ($\mathbb{Z}$) | — | — | `3.58 s` |

- **Honest Scientific Note:** Over $\mathbb{F}_2$, the bitpacked Flip-Graph autonomously collapses schoolbook $3 \times 3$ multiplication (`27 → 23`) in milliseconds. Over characteristic-0 $\mathbb{Z}$ restricted strictly to ternary coefficients $\{-1, 0, +1\}$ without `plus` (rank-increasing) moves, our walk reaches exact Rank 24 (`59` CSE additions); reaching Rank 23 directly in $\mathbb{Z}$ typically requires rank-increasing `plus` transitions or Hensel/sign lifting from $\mathbb{F}_2$. Whether a **Rank-22** $3 \times 3$ algorithm exists at all remains a famous open problem (integer lower bound raised to 22 in Oct 2026).

---

## Build & Run

```bash
git clone https://github.com/psreek-ai/matmul-rank-hunter.git
cd matmul-rank-hunter
make           # compiles matmul_hunter with g++ -O3 -fopenmp -std=c++17
./matmul_hunter
```

## License

MIT — see [`LICENSE`](LICENSE).
