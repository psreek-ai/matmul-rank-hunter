#!/usr/bin/env python3
"""
Independent Pure-Python Exact Characteristic-0 Verifier for Rectangular
Pure-Ternary Z_T = {-1, 0, +1} Fast Matrix Multiplication Schemes.

Audits every scheme in rectangular_ternary_results.json across 3 strict checks:
  1. Strict Pure-Ternary Coefficient Check: every entry of U, V, W in {-1, 0, +1}
     (zero fractions, zero |c| >= 2, zero floating-point approximation).
  2. Exact Characteristic-0 Brent Tensor Equations: verifies ALL (m*n)*(n*p)*(m*p)
     exact integer identities sum_r U[r,i,j] V[r,k,l] W[r,a,b] == d_{ia} d_{jk} d_{lb}.
  3. 500-Trial Noncommutative Block-Matrix Execution Test: multiplies random
     matrices A in M_{m x n}(M_2(Z)), B in M_{n x p}(M_2(Z)) using the scheme
     (where scalar multiplication does NOT commute!) and verifies exact equality
     against schoolbook block multiplication.
"""

import json
import math
import random
import sys


def mat2_add(X, Y, s=1):
    return [
        [X[0][0] + s * Y[0][0], X[0][1] + s * Y[0][1]],
        [X[1][0] + s * Y[1][0], X[1][1] + s * Y[1][1]],
    ]


def mat2_mul(X, Y):
    return [
        [X[0][0] * Y[0][0] + X[0][1] * Y[1][0], X[0][0] * Y[0][1] + X[0][1] * Y[1][1]],
        [X[1][0] * Y[0][0] + X[1][1] * Y[1][0], X[1][0] * Y[0][1] + X[1][1] * Y[1][1]],
    ]


def verify_scheme(sc, trials=500):
    m, n, p = sc["format"]
    U, V, W = sc["U"], sc["V"], sc["W"]
    R = len(U)
    assert R == len(V) == len(W) == sc["best_zt_rank"], f"Rank mismatch for <{m},{n},{p}>"
    du, dv, dw = m * n, n * p, m * p

    # 1. Strict pure-ternary {-1, 0, +1} check + exact support count
    sup = 0
    for r in range(R):
        assert len(U[r]) == du and len(V[r]) == dv and len(W[r]) == dw
        for v in U[r] + V[r] + W[r]:
            assert v in (-1, 0, 1), f"Non-ternary coefficient {v} in <{m},{n},{p}>"
            if v != 0:
                sup += 1
    assert sup == sc["support"], f"Support mismatch: {sup} != {sc['support']}"

    # 2. Exact Brent tensor equations (ALL du * dv * dw equations over exact Python int!)
    total_eqs = du * dv * dw
    for a in range(du):
        i, j = divmod(a, n)
        for b in range(dv):
            k, l = divmod(b, p)
            acc = [0] * dw
            for r in range(R):
                uv = U[r][a] * V[r][b]
                if uv:
                    wr = W[r]
                    for c in range(dw):
                        acc[c] += uv * wr[c]
            for c in range(dw):
                rr, qq = divmod(c, p)
                expect = 1 if (i == rr and j == k and l == qq) else 0
                assert acc[c] == expect, (
                    f"Brent equation failed for <{m},{n},{p}> at ({a},{b},{c}): {acc[c]} != {expect}"
                )

    # 3. 500 random noncommutative M_2(Z) block-matrix multiplications
    rng = random.Random(20261230 + m * 100 + n * 10 + p)
    for _ in range(trials):
        A = [[[rng.randint(-9, 9) for _ in range(2)] for _ in range(2)] for _ in range(du)]
        B = [[[rng.randint(-9, 9) for _ in range(2)] for _ in range(2)] for _ in range(dv)]
        # Execute bilinear scheme
        M = []
        for r in range(R):
            sa = [[0, 0], [0, 0]]
            sb = [[0, 0], [0, 0]]
            for a, coeff in enumerate(U[r]):
                if coeff:
                    sa = mat2_add(sa, A[a], coeff)
            for b, coeff in enumerate(V[r]):
                if coeff:
                    sb = mat2_add(sb, B[b], coeff)
            M.append(mat2_mul(sa, sb))
        C_fast = [[[0, 0], [0, 0]] for _ in range(dw)]
        for r in range(R):
            for c, coeff in enumerate(W[r]):
                if coeff:
                    C_fast[c] = mat2_add(C_fast[c], M[r], coeff)
        # Schoolbook noncommutative block product
        for i in range(m):
            for l in range(p):
                ref = [[0, 0], [0, 0]]
                for j in range(n):
                    ref = mat2_add(ref, mat2_mul(A[i * n + j], B[j * p + l]), 1)
                assert C_fast[i * p + l] == ref, f"Noncommutative block test failed for <{m},{n},{p}>"

    omega = 3.0 * math.log(R) / math.log(m * n * p)
    print(
        f"  [PASS] <{m},{n},{p}> | Pure Z_T={{-1,0,+1}} | Rank={R:2d} (naive {m*n*p:2d}, 2026 best {sc['known_best_zt_2026']:2d}) "
        f"| sup={sup:3d} | w={omega:.4f} | {total_eqs:4d}/{total_eqs:4d} Brent + {trials}/{trials} M_2(Z) OK!"
    )


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "rectangular_ternary_results.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Auditing {len(data['schemes'])} rectangular pure-ternary Z_T schemes from {path}...")
    for sc in data["schemes"]:
        verify_scheme(sc, trials=500)
    print("ALL RECTANGULAR PURE-TERNARY Z_T SCHEMES PASSED 100% EXACT & NONCOMMUTATIVE AUDIT!")


if __name__ == "__main__":
    main()
