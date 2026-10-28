#include <torch/extension.h>
#include <ATen/ATen.h>
#include <iostream>
#include <time.h>
#include <sys/time.h>
#include <vector>
#include <immintrin.h>
#include <omp.h>

// ISPC (enabled for the vectorized extra credit)
#include "module_ispc.h"
using namespace ispc;

// ------------------------------------ //
// 	WARM-UP: ACCESSING TENSORS      //
// ------------------------------------ //

// Step #1: Understand Read/Write Accessors for a 2D Tensor
inline float twoDimRead(std::vector<float> &tensor, int &x, int &y, const int &sizeX) {
    // Note that sizeX is the size of a Row, not the number of rows
    return tensor[x * (sizeX)+ y];
}

inline void twoDimWrite(std::vector<float> &tensor, int &x, int &y, const int &sizeX, float &val) {
    tensor[x * (sizeX) + y] = val;
}

// Step #2: Implement Read/Write Accessors for a 4D Tensor
inline float fourDimRead(std::vector<float> &tensor, int &x, int &y, int &z, int &b, 
        const int &sizeX, const int &sizeY, const int &sizeZ) {
    return tensor[x * (sizeX * sizeY * sizeZ) + y * (sizeY * sizeZ) + z * (sizeZ) + b];
}

inline void fourDimWrite(std::vector<float> &tensor, int &x, int &y, int &z, int &b, 
        const int &sizeX, const int &sizeY, const int &sizeZ, float &val) {
    tensor[x * (sizeX * sizeY * sizeZ) + y * (sizeY * sizeZ) + z * (sizeZ) + b] = val; 
}

// DO NOT EDIT THIS FUNCTION //
std::vector<float> formatTensor(torch::Tensor tensor) {
    tensor = tensor.flatten();
    tensor = tensor.contiguous();
    std::vector<float> vec(tensor.data_ptr<float>(), tensor.data_ptr<float>() + tensor.numel());
    return vec;
}

/* Programming Your Attention Modules.
 * 
 * You are given Q, K, and V Tensors as inputs that are formatted as vectors. We have also created O and QK^t Tensors 
 * that are formatted as vectors. After you have implemented your accessors in the Warm-Up you should be able to
 * read/write to these tensors via the read/write functions above.
 *
 * You are also given 4 integers as parameters: B, H, N, d:
 *
 * B (Batch Size) - The number of samples for your attention layer. Think of it this way - if I asked my dnn
 * a question and it output 5 different answers it had a batch size of 5. These samples are independent of each
 * other and thus can be parallelized.
 *
 * H (Number of Heads) - Each head runs on its own set of Q, K, V matrices. This effectively allows each head
 * to operate the same attention algorithm, but each with each head using different hyperparameters. These
 * allow each head to have their own definition of what relevance is when looking at a token. These heads
 * can operate independently of one another and thus can be parallized.
 *
 * N (Sequence Length) - The number of tokens. You may think of this as the number of words in a sample.
 *
 * d (Embedding Dimensionality) - The number of features each token encodes per attention head. Let's
 * say I encoded a word using the follow (length, number of vowels, has a capital letters). The
 * emvedded dimensionaliy would be 3.
 * */

// ---------------------------------------------------------- //
//                  PART 1: NAIVE ATTENTION                   //
// ---------------------------------------------------------- //

torch::Tensor myNaiveAttention(torch::Tensor QTensor, torch::Tensor KTensor, torch::Tensor VTensor, torch::Tensor QK_tTensor,
                int B, int H, int N, int d){

    // Q, K, V are passed in with Shape: (B, H, N, d)
    //QK^t Intermediate Tensor has Shape (N, N)
    
    //Make O Tensor with Shape (B, H, N, d) 
    at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);

    //Format O, Q, K, and V tensors into 4D vectors
    std::vector<float> O = formatTensor(OTensor);   
    std::vector<float> Q = formatTensor(QTensor);
    std::vector<float> K = formatTensor(KTensor);
    std::vector<float> V = formatTensor(VTensor);

    //Format QK_t Tensor into a 2D vector.
    std::vector<float> QK_t = formatTensor(QK_tTensor);
    
    /* Here is an example of how to read/write 0's to  Q (B, H, N, d) using the 4D accessors

        //loop over Batch Size
         for (int b = 0; b < B; b++) {

             //loop over Heads
             for (int h = 0; h < H; h++) {

                 //loop over Sequence Length
                 for (int i = 0; i < N; i++) {

                     //loop over Embedding Dimensionality
                     for (int j = 0; j < d; j++) {
                        float val = fourDimRead(Q, b, h, i, j, H, N, d);
                        val = 0.0;
                        fourDimWrite(Q, b, h, i, j, H, N, d, val);
                     }
                 }
             }
         }
    */

    /* Here is an example of how to read/write 0's to  QK_t (N, N) using the 2D accessors

           for (int i = 0; i < N; i++) {
	       for (int j = 0; j < N; j++) {
	           float val = twoDimRead(QK_t, i, j, N);
               val = 0.0;
	           twoDimWrite(QK_t, i, j, N, val);
             }
         }
    */
    
    // -------- YOUR CODE HERE  -------- //
    // Each (b, h) slice is a contiguous N x d block of Q/K/V/O.
    // QK_t is a single N x N scratch buffer reused for every slice.
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            float* Qptr = Q.data() + ((size_t)b * H + h) * N * d;
            float* Kptr = K.data() + ((size_t)b * H + h) * N * d;
            float* Vptr = V.data() + ((size_t)b * H + h) * N * d;
            float* Optr = O.data() + ((size_t)b * H + h) * N * d;

            ispc::matmul_tn(Qptr, Kptr, QK_t.data(), N, N, d);
            ispc::softmax_rows(QK_t.data(), N, N);
            ispc::matmul_nn(QK_t.data(), Vptr, Optr, N, d, N);
        }
    }


    // DO NOT EDIT THIS RETURN STATEMENT //
    // It formats your C++ Vector O back into a Tensor of Shape (B, H, N, d) and returns it //
    return torch::from_blob(O.data(), {B, H, N, d}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
}


// ---------------------------------------------------------- //
//     PART 2: BLOCKED MATRIX MULTIPLY AND UNFUSED SOFTMAX    //
// ---------------------------------------------------------- //

torch::Tensor myUnfusedAttentionBlocked(torch::Tensor QTensor, torch::Tensor KTensor, torch::Tensor VTensor, torch::Tensor QK_tTensor,
                int B, int H, int N, int d){
    
    // Q, K, V are passed in with Shape: (B, H, N, d)
    //QK^t Intermediate Tensor has Shape (N, N)

    //Make O Tensor with Shape (B, H, N, d) 
    at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);

    //Format O, Q, K, and V tensors into 4D vectors
    std::vector<float> O = formatTensor(OTensor);
    std::vector<float> Q = formatTensor(QTensor);
    std::vector<float> K = formatTensor(KTensor);
    std::vector<float> V = formatTensor(VTensor);

    //Format QK_t Tensor into a 2D vector.
    std::vector<float> QK_t = formatTensor(QK_tTensor);

    // -------- YOUR CODE HERE  -------- //
    const int tile = 32;

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            int NLen = (N + tile - 1) / tile;
            int dLen = (d + tile - 1) / tile;

            float* Qptr = Q.data() + ((size_t)b * H + h) * N * d;
            float* Kptr = K.data() + ((size_t)b * H + h) * N * d;
            float* Vptr = V.data() + ((size_t)b * H + h) * N * d;
            float* Optr = O.data() + ((size_t)b * H + h) * N * d;

            ispc::blocked_matmul_tn(Qptr, Kptr, QK_t.data(), N, N, d, tile, NLen, NLen, dLen);
            ispc::softmax_rows(QK_t.data(), N, N);
            ispc::blocked_matmul_nn(QK_t.data(), Vptr, Optr, N, d, N, tile, NLen, dLen, NLen);
        }
    }
    // DO NOT EDIT THIS RETURN STATEMENT //
    // It formats your C++ Vector O back into a Tensor of Shape (B, H, N, d) and returns it //
    return torch::from_blob(O.data(), {B, H, N, d}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
}


// ---------------------------------------------------------- //
//                 PART 3: FUSED ATTENTION     	              //
// ---------------------------------------------------------- //

torch::Tensor myFusedAttention(torch::Tensor QTensor, torch::Tensor KTensor, torch::Tensor VTensor, torch::Tensor temp,
                int B, int H, int N, int d){

    // Q, K, V are passed in with Shape: (B, H, N, d)

    //Make O Tensor with Shape (B, H, N, d)
    at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);

    //Format Y, Q, K, and V tensors into 4D vectors
    std::vector<float> O = formatTensor(OTensor);
    std::vector<float> Q = formatTensor(QTensor);
    std::vector<float> K = formatTensor(KTensor);
    std::vector<float> V = formatTensor(VTensor);

    // -------- YOUR CODE HERE  -------- //
    //
    // The fused kernel computes ONE row of attention per call:
    //
    //   Orow = softmax(Q_i @ K^T) @ V        (only one N-wide scratch row)
    //
    // so the N x N score matrix is never materialised (O(N) footprint).
    // The kernel lives in module.ispc (ispc::fused_attn_row) and every
    // step runs programCount-wide:
    //   * Q_i @ K^T -> the N columns are processed in 64-column blocks;
    //                  8 vector accumulators stay in registers while k
    //                  sweeps d, so each K^T row is streamed once and
    //                  contiguously (no gathers).
    //   * softmax   -> max / exp / row-sum / scaling, all vector-wide.
    //   * P @ V     -> SIMD lanes cover the d output features and 8
    //                  probabilities are accumulated at once.
    // K is pre-transposed per (b, h) into a d x N buffer so the K^T rows
    // are contiguous along the sequence direction.
    // Parallelism: one (b, h, i) row per OpenMP iteration, each thread
    // owns its own scratch row -> no race condition.
    const int BH = B * H;
    std::vector<float> KT((size_t)BH * d * N);

#pragma omp parallel for schedule(static)
    for (int bh = 0; bh < BH; ++bh) {
        ispc::transpose_block(K.data() + (size_t)bh * N * d,
                              KT.data() + (size_t)bh * d * N,
                              N, d, N);
    }

    // One N-wide scratch row per thread.  (The `temp` tensor handed in by
    // the harness only has NUM_THREADS rows, which can be fewer than
    // omp_get_max_threads(), so allocate our own.)
    const int nthreads = omp_get_max_threads();
    std::vector<float> Srow((size_t)nthreads * N);

#pragma omp parallel for collapse(3) schedule(static)
    //loop over batch
    for (int b = 0; b < B; b++) {

        //loop over heads
        for (int h = 0; h < H; h++) {

            //loop over sequence length
            for (int i = 0; i < N; i++) {
                const size_t off = (size_t)b * H + h;    // start of this (b, h) slice
                const size_t idx = off * N * d + (size_t)i * d;

                ispc::fused_attn_row(Q.data() + idx,                        // Q_i
                                     KT.data() + off * (size_t)d * N,       // K^T
                                     V.data() + off * (size_t)N * d,        // V
                                     Srow.data() + (size_t)omp_get_thread_num() * N,
                                     O.data() + idx,                        // O_i
                                     N, d);
            }
        }
    }

	    
	
    // DO NOT EDIT THIS RETURN STATEMENT //
    // It formats your C++ Vector O back into a Tensor of Shape (B, H, N, d) and returns it //
    return torch::from_blob(O.data(), {B, H, N, d}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
}


// ---------------------------------------------------------- //
//                PART 4: FLASH ATTENTION 		      //
// ---------------------------------------------------------- //

torch::Tensor myFlashAttention(torch::Tensor QTensor, torch::Tensor KTensor, torch::Tensor VTensor,
               torch::Tensor QiTensor, torch::Tensor KjTensor, torch::Tensor VjTensor,
               torch::Tensor SijTensor, torch::Tensor PijTensor, torch::Tensor PVTensor,
               torch::Tensor OiTensor, torch::Tensor LTensor,  torch::Tensor LiTensor, 
	       torch::Tensor LijTensor, torch::Tensor LnewTensor, int Bc, int Br,
                int B, int H, int N, int d) {
        
    // Q, K, V are passed in with Shape: (B, H, N, d)
    // Sij, Pij are passed in with Shape: (Br, Bc)
    // Kj, Vj are passed in with Shape: (Bc, d)
    // Qi, Oi, and PV  are passed in with Shape: (Br, d)
    // L in passed in with Shape: (N)
    // Li, Lij, and Lnew are passed in with shape (Br)

    //Make O Tensor with Shape (B, H, N, d)
    at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);
   
    //Format All Tensors into Vectors
    std::vector<float> O = formatTensor(OTensor);
    std::vector<float> Q = formatTensor(QTensor);
    std::vector<float> K = formatTensor(KTensor);
    std::vector<float> V = formatTensor(VTensor);
    std::vector<float> Sij = formatTensor(SijTensor);
    std::vector<float> Pij = formatTensor(PijTensor);
    std::vector<float> l = formatTensor(LTensor);
    std::vector<float> PV = formatTensor(PVTensor);
    std::vector<float> li = formatTensor(LiTensor);
    std::vector<float> lij = formatTensor(LijTensor);
    std::vector<float> lnew = formatTensor(LnewTensor);

    // -------- YOUR CODE HERE  -------- //
    //
    // FlashAttention driven exactly as in the pseudocode, but every inner
    // loop is a SIMD kernel from module.ispc:
    //
    //   flash_qk_tn       Sij  = Qi @ Kj^T     (Br x d) @ (Bc x d)^T
    //   flash_exp_rowsum  Pij  = exp(Sij),  lij = rowsum(Pij)
    //   flash_pv_nn       PV   = Pij @ Vj      (Br x Bc) @ (Bc x d)
    //   flash_epilogue    li / lnew update and the accumulative
    //                     O = (PV + li * O) / lnew rescaling
    //
    // The Qi / Kj / Vj tiles do not need to be copied into the scratch
    // tensors: a Q tile is Br contiguous rows of Q, a V tile is Bc
    // contiguous rows of V, and a K^T tile is a column range of the
    // pre-transposed d x N K buffer.  The Br x Bc tiles Sij / Pij and the
    // Br-wide vectors l / li / lij / lnew are still materialised, so the
    // memory footprint stays O(N) instead of O(N^2).
    const int Tr = (N + Br - 1) / Br;
    const int Tc = (N + Bc - 1) / Bc;
    const int BH = B * H;

    // K^T for every (b, h): d x N, contiguous along the sequence axis.
    std::vector<float> KT((size_t)BH * d * N);
    for (int bh = 0; bh < BH; ++bh) {
        ispc::transpose_block(K.data() + (size_t)bh * N * d,
                              KT.data() + (size_t)bh * d * N,
                              N, d, N);
    }

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const size_t off = (size_t)b * H + h;
            const size_t base = off * N * d;
            float* Qp  = Q.data() + base;
            float* Vp  = V.data() + base;
            float* Op  = O.data() + base;
            float* KTp = KT.data() + off * (size_t)d * N;

            for (int idx = 0; idx < N; ++idx) {
                l[idx] = .0;
            }

            for (int j = 0; j < Tc; ++j) {
                const int joffset = Bc * j;
                const int jl = std::min(Bc, N - joffset);

                for (int i = 0; i < Tr; ++i) {
                    const int ioffset = Br * i;
                    const int il = std::min(Br, N - ioffset);

                    // line 8:  Sij = Qi @ Kj^T
                    ispc::flash_qk_tn(Qp + (size_t)ioffset * d,
                                      KTp + joffset,
                                      Sij.data(), il, jl, d, N, Bc);

                    // line 9:  Pij = exp(Sij), lij = rowsum(Pij)
                    ispc::flash_exp_rowsum(Sij.data(), Pij.data(), lij.data(), il, jl, Bc);

                    // line 10: PV = Pij @ Vj   (Pij has row stride Bc, PV has d)
                    ispc::flash_pv_nn(Pij.data(), Vp + (size_t)joffset * d,
                                      PV.data(), il, jl, d, Bc);

                    // lines 11-13: li = l, lnew = li + lij,
                    //              O = (PV + li * O) / lnew, l = lnew
                    ispc::flash_epilogue(PV.data(), Op + (size_t)ioffset * d, l.data(),
                                         li.data(), lij.data(), lnew.data(),
                                         ioffset, il, d);
                }
            }
        }
    }

    
    // DO NOT EDIT THIS RETURN STATEMENT //
    // It formats your C++ Vector O back into a Tensor of Shape (B, H, N, d) and returns it //
    return torch::from_blob(O.data(), {B, H, N, d}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
}


/* DO NOT EDIT THESE BINDINGS */
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("myNaiveAttention", &myNaiveAttention, "Naive Attention");
  m.def("myUnfusedAttentionBlocked", &myUnfusedAttentionBlocked, " Blocked Unfused Attention");
  m.def("myFusedAttention", &myFusedAttention, "Fused Attention");
  m.def("myFlashAttention", &myFlashAttention, "Flash Attention");
  m.def("twoDimRead", &twoDimRead, "twoDimRead");
  m.def("fourDimRead", &fourDimRead, "fourDimRead");
}
