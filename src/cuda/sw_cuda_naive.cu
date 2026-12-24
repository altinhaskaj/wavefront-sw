// Part C.1: naive CUDA version. One kernel launch per anti-diagonal,
// one GPU thread per cell, three diagonals in global memory.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "../../include/common.h"

#ifndef BLOCK
#define BLOCK 256               // threads per block (must be a power of two)
#endif
#define MAXC 0xFFFFFu           // 20 bits: N and M must be smaller than this

// Stop with a message if a CUDA call fails.
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) {      \
    std::fprintf(stderr, "CUDA error line %d: %s\n", __LINE__,               \
                 cudaGetErrorString(e)); std::exit(1); } } while (0)

// Packs (score, i, j) into one number so that a LARGER key means:
// higher score, then smaller i, then smaller j.
__device__ unsigned long long make_key(int score, int i, int j) {
    return ((unsigned long long)score << 40) |
           ((unsigned long long)(MAXC - i) << 20) |
           (unsigned long long)(MAXC - j);
}

__global__ void diag_kernel(const char* A, const char* B,
                            const int* prev2, const int* prev, int* curr,
                            int d, int lo, int hi, Params p,
                            unsigned int* checksum, unsigned long long* best) {
    __shared__ unsigned int sums[BLOCK];
    __shared__ unsigned long long keys[BLOCK];

    const int t = threadIdx.x;
    const int i = lo + blockIdx.x * BLOCK + t;    // one thread = one cell

    unsigned int sum = 0;
    unsigned long long key = 0;

    if (i <= hi) {
        const int j = d - i;
        const int score = (A[i] == B[j]) ? p.match : p.mismatch;
        int h = 0;
        h = max(h, prev2[i - 1] + score);   // top-left
        h = max(h, prev[i - 1] + p.gap);    // top
        h = max(h, prev[i] + p.gap);        // left
        curr[i] = h;

        sum = (unsigned int)h;
        if (h > 0) key = make_key(h, i, j);
    }

    // Block-level reduction: combine BLOCK values into one.
    sums[t] = sum;
    keys[t] = key;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s /= 2) {
        if (t < s) {
            sums[t] += sums[t + s];
            keys[t] = max(keys[t], keys[t + s]);
        }
        __syncthreads();
    }

    // One atomic per block, not one per cell.
    if (t == 0) {
        atomicAdd(checksum, sums[0]);
        atomicMax(best, keys[0]);
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s N M ID\n", argv[0]);
        return 1;
    }
    const int N  = std::atoi(argv[1]);
    const int M  = std::atoi(argv[2]);
    const int id = std::atoi(argv[3]);
    if (N < 1 || M < 1 || id < 0 || N >= (int)MAXC || M >= (int)MAXC) {
        std::fprintf(stderr, "Need 1 <= N, M < %u and ID >= 0\n", MAXC);
        return 1;
    }
    const Params p = make_params(id);

    // Generate the sequences on the host (not timed).
    std::vector<char> hA(N + 1), hB(M + 1);
    for (int i = 1; i <= N; i++) hA[i] = seq_char(2u * p.seed, (uint32_t)i);
    for (int j = 1; j <= M; j++) hB[j] = seq_char(2u * p.seed + 1u, (uint32_t)j);

    // Device memory: sequences, three diagonals, two results. O(N + M).
    char *A, *B;
    int *prev2, *prev, *curr;
    unsigned int* dSum;
    unsigned long long* dBest;
    const size_t diagBytes = (N + 1) * sizeof(int);

    CHECK(cudaMalloc(&A, N + 1));
    CHECK(cudaMalloc(&B, M + 1));
    CHECK(cudaMalloc(&prev2, diagBytes));
    CHECK(cudaMalloc(&prev, diagBytes));
    CHECK(cudaMalloc(&curr, diagBytes));
    CHECK(cudaMalloc(&dSum, sizeof(unsigned int)));
    CHECK(cudaMalloc(&dBest, sizeof(unsigned long long)));

    CHECK(cudaMemcpy(A, hA.data(), N + 1, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, hB.data(), M + 1, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(prev2, 0, diagBytes));    // zeros = borders of H
    CHECK(cudaMemset(prev, 0, diagBytes));
    CHECK(cudaMemset(curr, 0, diagBytes));
    CHECK(cudaMemset(dSum, 0, sizeof(unsigned int)));
    CHECK(cudaMemset(dBest, 0, sizeof(unsigned long long)));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));

    for (int d = 2; d <= N + M; d++) {
        const int lo = std::max(1, d - M);
        const int hi = std::min(N, d - 1);
        const int blocks = (hi - lo + BLOCK) / BLOCK;   // cells / BLOCK, rounded up

        diag_kernel<<<blocks, BLOCK>>>(A, B, prev2, prev, curr,
                                       d, lo, hi, p, dSum, dBest);

        int* old = prev2;      // rotate the three diagonals
        prev2 = prev;
        prev  = curr;
        curr  = old;
    }

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    unsigned int checksum = 0;
    unsigned long long key = 0;
    CHECK(cudaMemcpy(&checksum, dSum, sizeof checksum, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&key, dBest, sizeof key, cudaMemcpyDeviceToHost));

    int best = 0, bi = 0, bj = 0;
    if (key != 0) {                         // unpack the key
        best = (int)(key >> 40);
        bi = (int)(MAXC - ((key >> 20) & MAXC));
        bj = (int)(MAXC - (key & MAXC));
    }
    std::printf("best=%d i=%d j=%d checksum=%u time=%.6f\n",
                best, bi, bj, checksum, ms / 1000.0);

    cudaFree(A); cudaFree(B); cudaFree(prev2); cudaFree(prev);
    cudaFree(curr); cudaFree(dSum); cudaFree(dBest);
    return 0;
}