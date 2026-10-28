// ============================================================
// CS149 Assignment 4 — ISPC vectorized attention kernels
//
// Build (where ispc is installed, e.g. the CS149 cluster):
//   ispc -O3 --target=avx2-i32x8 --arch=x86-64 --pic \
//        module.ispc -h module_ispc.h -o module_ispc.o
//
// SPMD model: each "gang" runs programCount (== 8) lanes in
// lockstep.
//   uniform T : one value shared by all lanes (scalar)
//   varying T : one value per lane (SIMD vector)
//
// NOTE on foreach: the index of `foreach (i = 0 ... N)` is a
// *varying* int (lane l sees i = chunk_base + l).  If you need a
// scalar row index, declare the loop variable explicitly:
//   for (uniform int i = 0; i < M; ++i) { ... }
// ============================================================

// ---- C = A @ B^T, A: MxK, B: NxK, C: MxN, all row-major ----
// Part 1 uses this for S = Q @ K^T  (Q: Nxd, K: Nxd, S: NxN)
//
// Vectorization: programCount columns of C per gang.  The reduction over k
// uses 8 independent accumulators (8 in-flight FMAs instead of a single
// 4-cycle latency dependency chain) and the k loop of the full-vector body
// carries no mask: masked loads/stores are only left in the peeled tail
// (fewer than programCount columns).
export void matmul_tn(uniform float A[],
                      uniform float B[],
                      uniform float C[],
                      uniform int M, uniform int N, uniform int K) {
    uniform int jFull = N - (N % programCount);
    uniform int kFull = K - (K % 8);
    for (uniform int i = 0; i < M; ++i) {          // uniform: one row per gang
        uniform int aBase = i * K;
        uniform int cBase = i * N;
        for (uniform int j = 0; j < jFull; j += programCount) {
            varying int col = j + programIndex;    // 8 lanes -> 8 columns of C
            varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            for (uniform int k = 0; k < kFull; k += 8) {
                a0 += A[aBase + k + 0] * B[col * K + k + 0];
                a1 += A[aBase + k + 1] * B[col * K + k + 1];
                a2 += A[aBase + k + 2] * B[col * K + k + 2];
                a3 += A[aBase + k + 3] * B[col * K + k + 3];
                a4 += A[aBase + k + 4] * B[col * K + k + 4];
                a5 += A[aBase + k + 5] * B[col * K + k + 5];
                a6 += A[aBase + k + 6] * B[col * K + k + 6];
                a7 += A[aBase + k + 7] * B[col * K + k + 7];
            }
            varying float acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            for (uniform int k = kFull; k < K; ++k)
                acc += A[aBase + k] * B[col * K + k];
            C[cBase + col] = acc;                  // scatter result
        }
        for (uniform int j = jFull; j < N; j += programCount) {   // peeled tail
            varying int col = j + programIndex;
            if (col < N) {
                varying float acc = 0.f;
                for (uniform int k = 0; k < K; ++k)
                    acc += A[aBase + k] * B[col * K + k];
                C[cBase + col] = acc;
            }
        }
    }
}

// ---- C = A @ B, A: MxK, B: KxN, C: MxN, all row-major ----
// Part 1 uses this for O = P @ V  (P: NxN, V: Nxd, O: Nxd)
// Same scheme as matmul_tn: 8 accumulator chains over k, no mask in the
// full-vector body, masked loads only in the peeled tail.
export void matmul_nn(uniform float A[],
                      uniform float B[],
                      uniform float C[],
                      uniform int M, uniform int N, uniform int K) {
    uniform int jFull = N - (N % programCount);
    uniform int kFull = K - (K % 8);
    for (uniform int i = 0; i < M; ++i) {
        uniform int aBase = i * K;
        uniform int cBase = i * N;
        for (uniform int j = 0; j < jFull; j += programCount) {
            varying int col = j + programIndex;
            varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            for (uniform int k = 0; k < kFull; k += 8) {
                a0 += A[aBase + k + 0] * B[(k + 0) * N + col];
                a1 += A[aBase + k + 1] * B[(k + 1) * N + col];
                a2 += A[aBase + k + 2] * B[(k + 2) * N + col];
                a3 += A[aBase + k + 3] * B[(k + 3) * N + col];
                a4 += A[aBase + k + 4] * B[(k + 4) * N + col];
                a5 += A[aBase + k + 5] * B[(k + 5) * N + col];
                a6 += A[aBase + k + 6] * B[(k + 6) * N + col];
                a7 += A[aBase + k + 7] * B[(k + 7) * N + col];
            }
            varying float acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            for (uniform int k = kFull; k < K; ++k)
                acc += A[aBase + k] * B[k * N + col];   // contiguous vector load
            C[cBase + col] = acc;
        }
        for (uniform int j = jFull; j < N; j += programCount) {   // peeled tail
            varying int col = j + programIndex;
            if (col < N) {
                varying float acc = 0.f;
                for (uniform int k = 0; k < K; ++k)
                    acc += A[aBase + k] * B[k * N + col];
                C[cBase + col] = acc;
            }
        }
    }
}

// ---- in-place softmax over rows of an MxN matrix ----
// (safe version: subtract row max before exp, matching the C++ baseline)
export void softmax_rows(uniform float X[],
                         uniform int M, uniform int N) {
    for (uniform int i = 0; i < M; ++i) {
        uniform int base = i * N;

        // pass 1: row max.  Masked-out lanes keep X[base], which is a valid
        // row element, so reduce_max over lanes still gives the true max.
        varying float m = X[base];
        for (uniform int j = 0; j < N; j += programCount) {
            varying int col = j + programIndex;
            if (col < N)
                m = max(m, X[base + col]);
        }
        uniform float mx = reduce_max(m);

        // pass 2: exp(x - mx), store back, accumulate row sum
        varying float acc = 0.f;
        for (uniform int j = 0; j < N; j += programCount) {
            varying int col = j + programIndex;
            if (col < N) {
                varying float e = exp(X[base + col] - mx);
                X[base + col] = e;
                acc += e;
            }
        }
        uniform float inv = 1.f / reduce_add(acc);

        // pass 3: normalize
        for (uniform int j = 0; j < N; j += programCount) {
            varying int col = j + programIndex;
            if (col < N)
                X[base + col] *= inv;
        }
    }
}

export void blocked_matmul_tn(uniform float A[],
                      uniform float B[],
                      uniform float C[],
                      uniform int M, uniform int N, uniform int K, 
                      uniform int tile, uniform int MLen, uniform int NLen, uniform int KLen) {
    // Same blocking as before; the k-reduction of a tile now runs on 8
    // accumulator chains and the full-vector column body has no mask (the
    // old `if (col >= jlen) break` is replaced by a peeled tail).
    for (uniform int i = 0; i < MLen; ++i) {
        uniform int iBase = i * tile;
        uniform int ilen = min(tile, M - iBase);
        for (uniform int j = 0; j < NLen; ++j) {
            uniform int jBase = j * tile;
            uniform int jlen = min(tile, N - jBase);
            uniform int jFull = jlen - (jlen % programCount);
            for (uniform int k = 0; k < KLen; ++k) {
                uniform int kBase = k * tile;
                uniform int klen = min(tile, K - kBase);
                uniform int kFull = klen - (klen % 8);
                for (uniform int bi = 0; bi < ilen; ++bi) {
                    uniform int iIdex = bi + iBase;
                    for (uniform int bj = 0; bj < jFull; bj += programCount) {
                        varying int col = bj + programIndex;
                        varying int jIdex = col + jBase;
                        varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
                        for (uniform int bk = 0; bk < kFull; bk += 8) {
                            a0 += A[iIdex * K + kBase + bk + 0] * B[jIdex * K + kBase + bk + 0];
                            a1 += A[iIdex * K + kBase + bk + 1] * B[jIdex * K + kBase + bk + 1];
                            a2 += A[iIdex * K + kBase + bk + 2] * B[jIdex * K + kBase + bk + 2];
                            a3 += A[iIdex * K + kBase + bk + 3] * B[jIdex * K + kBase + bk + 3];
                            a4 += A[iIdex * K + kBase + bk + 4] * B[jIdex * K + kBase + bk + 4];
                            a5 += A[iIdex * K + kBase + bk + 5] * B[jIdex * K + kBase + bk + 5];
                            a6 += A[iIdex * K + kBase + bk + 6] * B[jIdex * K + kBase + bk + 6];
                            a7 += A[iIdex * K + kBase + bk + 7] * B[jIdex * K + kBase + bk + 7];
                        }
                        varying float acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
                        for (uniform int bk = kFull; bk < klen; ++bk)
                            acc += A[iIdex * K + kBase + bk] * B[jIdex * K + kBase + bk];
                        C[iIdex * N + jIdex] += acc;
                    }
                    for (uniform int bj = jFull; bj < jlen; bj += programCount) {  // peeled tail
                        varying int col = bj + programIndex;
                        if (col < jlen) {
                            varying int jIdex = col + jBase;
                            varying float acc = 0.f;
                            for (uniform int bk = 0; bk < klen; ++bk)
                                acc += A[iIdex * K + kBase + bk] * B[jIdex * K + kBase + bk];
                            C[iIdex * N + jIdex] += acc;
                        }
                    }
                }
            }
        }
    }
}

export void blocked_matmul_nn(uniform float A[],
                      uniform float B[],
                      uniform float C[],
                      uniform int M, uniform int N, uniform int K, 
                      uniform int tile, uniform int MLen, uniform int NLen, uniform int KLen) {
    // Same blocking as before; 8 accumulator chains over the k tile and no
    // mask in the full-vector column body (old `if (col < jlen)` removed).
    for (uniform int i = 0; i < MLen; ++i) {
        uniform int iBase = i * tile;
        uniform int ilen = min(tile, M - iBase);
        for (uniform int j = 0; j < NLen; ++j) {
            uniform int jBase = j * tile;
            uniform int jlen = min(tile, N - jBase);
            uniform int jFull = jlen - (jlen % programCount);
            for (uniform int k = 0; k < KLen; ++k) {
                uniform int kBase = k * tile;
                uniform int klen = min(tile, K - kBase);
                uniform int kFull = klen - (klen % 8);
                for (uniform int bi = 0; bi < ilen; ++bi) {
                    uniform int iIdex = bi + iBase;
                    for (uniform int bj = 0; bj < jFull; bj += programCount) {
                        varying int col = bj + programIndex;
                        varying int jIdex = col + jBase;
                        varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
                        for (uniform int bk = 0; bk < kFull; bk += 8) {
                            a0 += A[iIdex * K + kBase + bk + 0] * B[(kBase + bk + 0) * N + jIdex];
                            a1 += A[iIdex * K + kBase + bk + 1] * B[(kBase + bk + 1) * N + jIdex];
                            a2 += A[iIdex * K + kBase + bk + 2] * B[(kBase + bk + 2) * N + jIdex];
                            a3 += A[iIdex * K + kBase + bk + 3] * B[(kBase + bk + 3) * N + jIdex];
                            a4 += A[iIdex * K + kBase + bk + 4] * B[(kBase + bk + 4) * N + jIdex];
                            a5 += A[iIdex * K + kBase + bk + 5] * B[(kBase + bk + 5) * N + jIdex];
                            a6 += A[iIdex * K + kBase + bk + 6] * B[(kBase + bk + 6) * N + jIdex];
                            a7 += A[iIdex * K + kBase + bk + 7] * B[(kBase + bk + 7) * N + jIdex];
                        }
                        varying float acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
                        for (uniform int bk = kFull; bk < klen; ++bk)
                            acc += A[iIdex * K + kBase + bk] * B[(kBase + bk) * N + jIdex];
                        C[iIdex * N + jIdex] += acc;
                    }
                    for (uniform int bj = jFull; bj < jlen; bj += programCount) {  // peeled tail
                        varying int col = bj + programIndex;
                        if (col < jlen) {
                            varying int jIdex = col + jBase;
                            varying float acc = 0.f;
                            for (uniform int bk = 0; bk < klen; ++bk)
                                acc += A[iIdex * K + kBase + bk] * B[(kBase + bk) * N + jIdex];
                            C[iIdex * N + jIdex] += acc;
                        }
                    }
                }
            }
        }
    }
}


// ============================================================
// PART 3: FUSED ATTENTION
//
// One call computes one row of attention:
//   S[j] = dot(Qrow, K[j])   (K is passed pre-transposed: KT[k*N + j])
//   P    = softmax(S)        (max-subtracted, numerically stable)
//   Orow = P @ V
// so the N x N score matrix is never materialised: each OpenMP thread
// only needs a single N-wide scratch row.
//
// SIMD structure (all loops are programCount lanes wide)
//   pass 1 (S = Q@K^T): the N columns are processed in blocks of
//     8*programCount columns.  The 8 vector accumulators of a block
//     stay in registers while k sweeps d, so each K^T row is streamed
//     exactly once with contiguous vector loads (no gathers) and one
//     broadcast per (k, block).
//   pass 2 (softmax): max, exp(), row sum and scaling are vector-wide.
//   pass 3 (P@V): lanes cover the d output features, so every lane
//     owns one output feature and all V rows are read contiguously;
//     8 probabilities are accumulated at once so V is streamed once.
// Ragged tails (N or d not a multiple of programCount) fall back to
// masked code so nothing is ever read or written out of bounds.
// ============================================================

export void fused_attn_row(uniform float Qrow[],   // [d]     query row
                           uniform float KT[],     // [d][N]  transposed K slice, row stride N
                           uniform float V[],      // [N][d]  V slice
                           uniform float S[],      // [N]     per-thread scratch row
                           uniform float Orow[],   // [d]     output row
                           uniform int N, uniform int d) {
    uniform int blk = 8 * programCount;     // columns per register block
    uniform int nb = N - (N % blk);         // full blocks
    uniform int nFull = N - (N % programCount);

    // ---------- pass 1: S = Qrow @ K^T (row max folded in) ----------
    varying float mxv = -3.402823466e+38f;
    for (uniform int jb = 0; jb < nb; jb += blk) {
        varying int c = jb + programIndex;
        varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (uniform int k = 0; k < d; ++k) {
            uniform float q = Qrow[k];
            a0 += q * KT[k * N + c + 0 * programCount];
            a1 += q * KT[k * N + c + 1 * programCount];
            a2 += q * KT[k * N + c + 2 * programCount];
            a3 += q * KT[k * N + c + 3 * programCount];
            a4 += q * KT[k * N + c + 4 * programCount];
            a5 += q * KT[k * N + c + 5 * programCount];
            a6 += q * KT[k * N + c + 6 * programCount];
            a7 += q * KT[k * N + c + 7 * programCount];
        }
        S[c + 0 * programCount] = a0;
        S[c + 1 * programCount] = a1;
        S[c + 2 * programCount] = a2;
        S[c + 3 * programCount] = a3;
        S[c + 4 * programCount] = a4;
        S[c + 5 * programCount] = a5;
        S[c + 6 * programCount] = a6;
        S[c + 7 * programCount] = a7;
        mxv = max(mxv, max(max(max(a0, a1), max(a2, a3)),
                           max(max(a4, a5), max(a6, a7))));
    }
    for (uniform int jb = nb; jb < N; jb += programCount) {   // ragged tail
        varying int c = jb + programIndex;
        if (c < N) {
            varying float acc = 0.f;
            for (uniform int k = 0; k < d; ++k)
                acc += Qrow[k] * KT[k * N + c];
            S[c] = acc;
            mxv = max(mxv, acc);
        }
    }
    uniform float mx = reduce_max(mxv);

    // ---------- pass 2: S <- exp(S - mx), accumulate the row sum ----------
    varying float sumv = 0.f;
    for (uniform int j = 0; j < nFull; j += programCount) {
        varying int c = j + programIndex;
        varying float e = exp(S[c] - mx);
        S[c] = e;
        sumv += e;
    }
    for (uniform int j = nFull; j < N; j += programCount) {   // ragged tail
        varying int c = j + programIndex;
        if (c < N) {
            varying float e = exp(S[c] - mx);
            S[c] = e;
            sumv += e;
        }
    }
    uniform float inv = 1.f / reduce_add(sumv);

    // ---------- pass 3: Orow = (S @ V) / sum ----------
    if (((d % programCount) == 0) && d <= 8 * programCount) {
        varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (uniform int j = 0; j < nFull; j += 8) {
            varying int c = programIndex;
            uniform float w0 = S[j + 0];
            a0 += w0 * V[(j + 0) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w0 * V[(j + 0) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w0 * V[(j + 0) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w0 * V[(j + 0) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w0 * V[(j + 0) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w0 * V[(j + 0) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w0 * V[(j + 0) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w0 * V[(j + 0) * d + 7 * programCount + c];
            uniform float w1 = S[j + 1];
            a0 += w1 * V[(j + 1) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w1 * V[(j + 1) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w1 * V[(j + 1) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w1 * V[(j + 1) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w1 * V[(j + 1) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w1 * V[(j + 1) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w1 * V[(j + 1) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w1 * V[(j + 1) * d + 7 * programCount + c];
            uniform float w2 = S[j + 2];
            a0 += w2 * V[(j + 2) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w2 * V[(j + 2) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w2 * V[(j + 2) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w2 * V[(j + 2) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w2 * V[(j + 2) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w2 * V[(j + 2) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w2 * V[(j + 2) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w2 * V[(j + 2) * d + 7 * programCount + c];
            uniform float w3 = S[j + 3];
            a0 += w3 * V[(j + 3) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w3 * V[(j + 3) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w3 * V[(j + 3) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w3 * V[(j + 3) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w3 * V[(j + 3) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w3 * V[(j + 3) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w3 * V[(j + 3) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w3 * V[(j + 3) * d + 7 * programCount + c];
            uniform float w4 = S[j + 4];
            a0 += w4 * V[(j + 4) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w4 * V[(j + 4) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w4 * V[(j + 4) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w4 * V[(j + 4) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w4 * V[(j + 4) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w4 * V[(j + 4) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w4 * V[(j + 4) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w4 * V[(j + 4) * d + 7 * programCount + c];
            uniform float w5 = S[j + 5];
            a0 += w5 * V[(j + 5) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w5 * V[(j + 5) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w5 * V[(j + 5) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w5 * V[(j + 5) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w5 * V[(j + 5) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w5 * V[(j + 5) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w5 * V[(j + 5) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w5 * V[(j + 5) * d + 7 * programCount + c];
            uniform float w6 = S[j + 6];
            a0 += w6 * V[(j + 6) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w6 * V[(j + 6) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w6 * V[(j + 6) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w6 * V[(j + 6) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w6 * V[(j + 6) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w6 * V[(j + 6) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w6 * V[(j + 6) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w6 * V[(j + 6) * d + 7 * programCount + c];
            uniform float w7 = S[j + 7];
            a0 += w7 * V[(j + 7) * d + 0 * programCount + c];
            if (d > 1 * programCount) a1 += w7 * V[(j + 7) * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w7 * V[(j + 7) * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w7 * V[(j + 7) * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w7 * V[(j + 7) * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w7 * V[(j + 7) * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w7 * V[(j + 7) * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w7 * V[(j + 7) * d + 7 * programCount + c];
        }
        for (uniform int j = nFull; j < N; ++j) {             // ragged tail
            varying int c = programIndex;
            uniform float w = S[j];
            a0 += w * V[j * d + c];
            if (d > 1 * programCount) a1 += w * V[j * d + 1 * programCount + c];
            if (d > 2 * programCount) a2 += w * V[j * d + 2 * programCount + c];
            if (d > 3 * programCount) a3 += w * V[j * d + 3 * programCount + c];
            if (d > 4 * programCount) a4 += w * V[j * d + 4 * programCount + c];
            if (d > 5 * programCount) a5 += w * V[j * d + 5 * programCount + c];
            if (d > 6 * programCount) a6 += w * V[j * d + 6 * programCount + c];
            if (d > 7 * programCount) a7 += w * V[j * d + 7 * programCount + c];
        }
        Orow[programIndex] = a0 * inv;
        if (d > 1 * programCount) Orow[1 * programCount + programIndex] = a1 * inv;
        if (d > 2 * programCount) Orow[2 * programCount + programIndex] = a2 * inv;
        if (d > 3 * programCount) Orow[3 * programCount + programIndex] = a3 * inv;
        if (d > 4 * programCount) Orow[4 * programCount + programIndex] = a4 * inv;
        if (d > 5 * programCount) Orow[5 * programCount + programIndex] = a5 * inv;
        if (d > 6 * programCount) Orow[6 * programCount + programIndex] = a6 * inv;
        if (d > 7 * programCount) Orow[7 * programCount + programIndex] = a7 * inv;
    } else {
        for (uniform int p = 0; p < d; p += programCount) {
            varying int c = p + programIndex;
            if (c < d) {
                varying float a0 = 0.f, a1 = 0.f;
                for (uniform int j = 0; j + 2 <= N; j += 2) {
                    a0 += S[j] * V[j * d + c];
                    a1 += S[j + 1] * V[(j + 1) * d + c];
                }
                varying float acc = a0 + a1;
                for (uniform int j = N - (N % 2); j < N; ++j)
                    acc += S[j] * V[j * d + c];
                Orow[c] = acc * inv;
            }
        }
    }
}

// ============================================================
// PART 4: FLASH ATTENTION TILE KERNELS
//
// A tile of Q, K or V is a slice of the already contiguous Q/K/V
// tensors: a Q tile is Br contiguous rows of Q, a V tile starts at row
// joffset, and a K^T tile is the column range [joffset, joffset+Bc) of
// the pre-transposed d x N buffer.  Consequently only the Br x Bc
// scratch tiles Sij/Pij and the Br-wide rows l/li/lij/lnew have to be
// materialised, which keeps the memory footprint at O(N) instead of
// O(N^2).
// ============================================================

// ---- dst[cols][rows] = src[rows][cols]^T, dst row stride ldd ----
export void transpose_block(uniform float src[], uniform float dst[],
                            uniform int rows, uniform int cols, uniform int ldd) {
    for (uniform int r = 0; r < rows; ++r) {
        uniform int sbase = r * cols;
        for (uniform int c = 0; c < cols; c += programCount) {
            varying int cc = c + programIndex;
            if (cc < cols) {
                varying float v = src[sbase + cc];
                dst[cc * ldd + r] = v;
            }
        }
    }
}

// ---- Sij = Qi @ KTj^T : (il x d) @ (jl x d)^T -> il x jl ----
// KT points at column joffset of the d x N transposed K slice
// (ldk = N); ldc is the row stride of Sij (Bc).  Same 8*programCount
// column blocking as pass 1 above.
export void flash_qk_tn(uniform float Qi[], uniform float KT[], uniform float Sij[],
                        uniform int il, uniform int jl, uniform int d,
                        uniform int ldk, uniform int ldc) {
    uniform int blk = 8 * programCount;
    uniform int nb = jl - (jl % blk);
    for (uniform int i = 0; i < il; ++i) {
        uniform int qbase = i * d;
        uniform int sbase = i * ldc;
        for (uniform int jb = 0; jb < nb; jb += blk) {
            varying int c = jb + programIndex;
            varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            for (uniform int k = 0; k < d; ++k) {
                uniform float q = Qi[qbase + k];
                a0 += q * KT[k * ldk + c + 0 * programCount];
                a1 += q * KT[k * ldk + c + 1 * programCount];
                a2 += q * KT[k * ldk + c + 2 * programCount];
                a3 += q * KT[k * ldk + c + 3 * programCount];
                a4 += q * KT[k * ldk + c + 4 * programCount];
                a5 += q * KT[k * ldk + c + 5 * programCount];
                a6 += q * KT[k * ldk + c + 6 * programCount];
                a7 += q * KT[k * ldk + c + 7 * programCount];
            }
            Sij[sbase + c + 0 * programCount] = a0;
            Sij[sbase + c + 1 * programCount] = a1;
            Sij[sbase + c + 2 * programCount] = a2;
            Sij[sbase + c + 3 * programCount] = a3;
            Sij[sbase + c + 4 * programCount] = a4;
            Sij[sbase + c + 5 * programCount] = a5;
            Sij[sbase + c + 6 * programCount] = a6;
            Sij[sbase + c + 7 * programCount] = a7;
        }
        for (uniform int jb = nb; jb < jl; jb += programCount) {   // ragged tail
            varying int c = jb + programIndex;
            if (c < jl) {
                varying float acc = 0.f;
                for (uniform int k = 0; k < d; ++k)
                    acc += Qi[qbase + k] * KT[k * ldk + c];
                Sij[sbase + c] = acc;
            }
        }
    }
}

// ---- Pij = exp(Sij) and lij[i] = sum_j Pij[i][j] (block row sums) ----
export void flash_exp_rowsum(uniform float Sij[], uniform float Pij[], uniform float lij[],
                             uniform int il, uniform int jl, uniform int ldc) {
    uniform int jFull = jl - (jl % programCount);
    for (uniform int i = 0; i < il; ++i) {
        uniform int base = i * ldc;
        varying float sumv = 0.f;
        for (uniform int j = 0; j < jFull; j += programCount) {
            varying int c = j + programIndex;
            varying float e = exp(Sij[base + c]);
            Pij[base + c] = e;
            sumv += e;
        }
        for (uniform int j = jFull; j < jl; j += programCount) {   // ragged tail
            varying int c = j + programIndex;
            if (c < jl) {
                varying float e = exp(Sij[base + c]);
                Pij[base + c] = e;
                sumv += e;
            }
        }
        lij[i] = reduce_add(sumv);
    }
}

// ---- PV = Pij @ Vj : (il x jl) @ (jl x d) -> il x d ----
// Lanes cover the d features; 8 probabilities are accumulated together
// so every V row is read once and contiguously.  ldPij is the row
// stride of Pij (Bc); PV itself has row stride d.
export void flash_pv_nn(uniform float Pij[], uniform float Vj[], uniform float PV[],
                        uniform int il, uniform int jl, uniform int d, uniform int ldPij) {
    uniform int jFull = jl - (jl % 8);
    if (((d % programCount) == 0) && d <= 8 * programCount) {
        for (uniform int i = 0; i < il; ++i) {
            uniform int pbase = i * ldPij;
            uniform int obase = i * d;
            varying float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            for (uniform int j = 0; j < jFull; j += 8) {
                varying int c = programIndex;
                uniform float w0 = Pij[pbase + j + 0];
                a0 += w0 * Vj[(j + 0) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w0 * Vj[(j + 0) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w0 * Vj[(j + 0) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w0 * Vj[(j + 0) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w0 * Vj[(j + 0) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w0 * Vj[(j + 0) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w0 * Vj[(j + 0) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w0 * Vj[(j + 0) * d + 7 * programCount + c];
                uniform float w1 = Pij[pbase + j + 1];
                a0 += w1 * Vj[(j + 1) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w1 * Vj[(j + 1) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w1 * Vj[(j + 1) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w1 * Vj[(j + 1) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w1 * Vj[(j + 1) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w1 * Vj[(j + 1) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w1 * Vj[(j + 1) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w1 * Vj[(j + 1) * d + 7 * programCount + c];
                uniform float w2 = Pij[pbase + j + 2];
                a0 += w2 * Vj[(j + 2) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w2 * Vj[(j + 2) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w2 * Vj[(j + 2) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w2 * Vj[(j + 2) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w2 * Vj[(j + 2) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w2 * Vj[(j + 2) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w2 * Vj[(j + 2) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w2 * Vj[(j + 2) * d + 7 * programCount + c];
                uniform float w3 = Pij[pbase + j + 3];
                a0 += w3 * Vj[(j + 3) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w3 * Vj[(j + 3) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w3 * Vj[(j + 3) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w3 * Vj[(j + 3) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w3 * Vj[(j + 3) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w3 * Vj[(j + 3) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w3 * Vj[(j + 3) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w3 * Vj[(j + 3) * d + 7 * programCount + c];
                uniform float w4 = Pij[pbase + j + 4];
                a0 += w4 * Vj[(j + 4) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w4 * Vj[(j + 4) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w4 * Vj[(j + 4) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w4 * Vj[(j + 4) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w4 * Vj[(j + 4) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w4 * Vj[(j + 4) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w4 * Vj[(j + 4) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w4 * Vj[(j + 4) * d + 7 * programCount + c];
                uniform float w5 = Pij[pbase + j + 5];
                a0 += w5 * Vj[(j + 5) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w5 * Vj[(j + 5) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w5 * Vj[(j + 5) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w5 * Vj[(j + 5) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w5 * Vj[(j + 5) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w5 * Vj[(j + 5) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w5 * Vj[(j + 5) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w5 * Vj[(j + 5) * d + 7 * programCount + c];
                uniform float w6 = Pij[pbase + j + 6];
                a0 += w6 * Vj[(j + 6) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w6 * Vj[(j + 6) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w6 * Vj[(j + 6) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w6 * Vj[(j + 6) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w6 * Vj[(j + 6) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w6 * Vj[(j + 6) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w6 * Vj[(j + 6) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w6 * Vj[(j + 6) * d + 7 * programCount + c];
                uniform float w7 = Pij[pbase + j + 7];
                a0 += w7 * Vj[(j + 7) * d + 0 * programCount + c];
                if (d > 1 * programCount) a1 += w7 * Vj[(j + 7) * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w7 * Vj[(j + 7) * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w7 * Vj[(j + 7) * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w7 * Vj[(j + 7) * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w7 * Vj[(j + 7) * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w7 * Vj[(j + 7) * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w7 * Vj[(j + 7) * d + 7 * programCount + c];
            }
            for (uniform int j = jFull; j < jl; ++j) {             // ragged tail
                varying int c = programIndex;
                uniform float w = Pij[pbase + j];
                a0 += w * Vj[j * d + c];
                if (d > 1 * programCount) a1 += w * Vj[j * d + 1 * programCount + c];
                if (d > 2 * programCount) a2 += w * Vj[j * d + 2 * programCount + c];
                if (d > 3 * programCount) a3 += w * Vj[j * d + 3 * programCount + c];
                if (d > 4 * programCount) a4 += w * Vj[j * d + 4 * programCount + c];
                if (d > 5 * programCount) a5 += w * Vj[j * d + 5 * programCount + c];
                if (d > 6 * programCount) a6 += w * Vj[j * d + 6 * programCount + c];
                if (d > 7 * programCount) a7 += w * Vj[j * d + 7 * programCount + c];
            }
            PV[obase + programIndex] = a0;
            if (d > 1 * programCount) PV[obase + 1 * programCount + programIndex] = a1;
            if (d > 2 * programCount) PV[obase + 2 * programCount + programIndex] = a2;
            if (d > 3 * programCount) PV[obase + 3 * programCount + programIndex] = a3;
            if (d > 4 * programCount) PV[obase + 4 * programCount + programIndex] = a4;
            if (d > 5 * programCount) PV[obase + 5 * programCount + programIndex] = a5;
            if (d > 6 * programCount) PV[obase + 6 * programCount + programIndex] = a6;
            if (d > 7 * programCount) PV[obase + 7 * programCount + programIndex] = a7;
        }
    } else {
        for (uniform int i = 0; i < il; ++i) {
            uniform int pbase = i * ldPij;
            uniform int obase = i * d;
            for (uniform int p = 0; p < d; p += programCount) {
                varying int c = p + programIndex;
                if (c < d) {
                    varying float a0 = 0.f, a1 = 0.f;
                    for (uniform int k = 0; k + 2 <= jl; k += 2) {
                        a0 += Pij[pbase + k] * Vj[k * d + c];
                        a1 += Pij[pbase + k + 1] * Vj[(k + 1) * d + c];
                    }
                    varying float acc = a0 + a1;
                    for (uniform int k = jl - (jl % 2); k < jl; ++k)
                        acc += Pij[pbase + k] * Vj[k * d + c];
                    PV[obase + c] = acc;
                }
            }
        }
    }
}

// ---- accumulation epilogue for one (Br x Bc) block: the pseudocode's
//        li   = l[i + ioffset]
//        lnew = li + lij
//        O    = (PV + li * O) / lnew
//        l[i + ioffset] = lnew
//      applied vector-wide over the d features of every row in the block.
export void flash_epilogue(uniform float PV[], uniform float Oi[], uniform float l[],
                           uniform float li[], uniform float lij[], uniform float lnew[],
                           uniform int ioffset, uniform int il, uniform int d) {
    uniform int dFull = d - (d % programCount);
    for (uniform int i = 0; i < il; ++i) {
        uniform float lold = l[i + ioffset];
        uniform float lsum = lold + lij[i];
        uniform float inv = 1.f / lsum;
        li[i] = lold;
        lnew[i] = lsum;
        uniform int base = i * d;
        for (uniform int p = 0; p < dFull; p += programCount) {
            varying int c = p + programIndex;
            Oi[base + c] = (PV[base + c] + lold * Oi[base + c]) * inv;
        }
        for (uniform int p = dFull; p < d; p += programCount) {   // ragged tail
            varying int c = p + programIndex;
            if (c < d)
                Oi[base + c] = (PV[base + c] + lold * Oi[base + c]) * inv;
        }
        l[i + ioffset] = lsum;
    }
}
