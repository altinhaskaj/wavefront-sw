// Part C.3: optimized tiled CUDA version. Same algorithm as sw_cuda_tiled.cu,
// but shared memory is sized for the chosen tile size T (dynamic shared
// memory), so more thread blocks can run on each SM at the same time.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "../../include/common.h"

#ifndef THREADS
#define THREADS 256             // most threads per block (power of two)
#endif
#define MAXT 2048               // largest tile size (limited by shared memory)
#define MAXC 0xFFFFFu           // 20 bits: N and M must be smaller than this

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) {      \
    std::fprintf(stderr, "CUDA error line %d: %s\n", __LINE__,               \
                 cudaGetErrorString(e)); std::exit(1); } } while (0)

// Larger key = higher score, then smaller i, then smaller j.
__device__ unsigned long long make_key(int score, int i, int j) {
    return ((unsigned long long)score << 40) |
           ((unsigned long long)(MAXC - i) << 20) |
           (unsigned long long)(MAXC - j);
}

__global__ void tile_kernel(const char* A, const char* B, int N, int M, int T,
                            int tileDiag, int firstTi, int tilesJ, Params p,
                            int* row, int* col, int* corner,
                            unsigned int* checksum, unsigned long long* best) {
    extern __shared__ int shm[];           // size is chosen at launch time
    int* diag0 = shm;                      // three small anti-diagonals
    int* diag1 = shm + (T + 1);
    int* diag2 = shm + 2 * (T + 1);
    int* top   = shm + 3 * (T + 1);        // row above the tile
    int* left  = shm + 4 * (T + 1);        // column left of the tile
    __shared__ unsigned int sums[THREADS];
    __shared__ unsigned long long keys[THREADS];

    const int t = threadIdx.x;
    const int nt = blockDim.x;

    // Which tile does this block compute?
    const int ti = firstTi + blockIdx.x;
    const int tj = tileDiag - ti;
    const int i0 = ti * T + 1;             // first row of the tile
    const int j0 = tj * T + 1;             // first column of the tile
    const int h = min(T, N - i0 + 1);      // tile height
    const int w = min(T, M - j0 + 1);      // tile width
    const int k = ti - tj + tilesJ - 1;    // corner slot

    // Copy the borders into shared memory BEFORE anything overwrites them.
    for (int b = t + 1; b <= w; b += nt) top[b] = row[j0 + b - 1];
    for (int a = t + 1; a <= h; a += nt) left[a] = col[i0 + a - 1];
    if (t == 0) { top[0] = corner[k]; left[0] = top[0]; }
    __syncthreads();

    unsigned int sum = 0;
    unsigned long long key = 0;
    int* prev2 = diag0;
    int* prev  = diag1;
    int* curr  = diag2;

    // Walk the anti-diagonals inside the tile. Cell (a, b) has a + b = s.
    for (int s = 2; s <= h + w; s++) {
        const int lo = max(1, s - w);
        const int hi = min(h, s - 1);

        for (int a = lo + t; a <= hi; a += nt) {
            const int b = s - a;
            const int i = i0 + a - 1;
            const int j = j0 + b - 1;

            const int nw = (a == 1) ? top[b - 1]
                         : (b == 1) ? left[a - 1] : prev2[a - 1];
            const int up = (a == 1) ? top[b]  : prev[a - 1];
            const int lf = (b == 1) ? left[a] : prev[a];

            const int score = (A[i] == B[j]) ? p.match : p.mismatch;
            int v = max(0, nw + score);
            v = max(v, up + p.gap);
            v = max(v, lf + p.gap);
            curr[a] = v;

            sum += (unsigned int)v;
            if (v > 0) key = max(key, make_key(v, i, j));

            // Save the new borders for the tiles below and to the right.
            if (a == h) row[j] = v;
            if (b == w) col[i] = v;
            if (a == h && b == w) corner[k] = v;
        }
        __syncthreads();        // everyone finishes this line first

        int* old = prev2;
        prev2 = prev;
        prev  = curr;
        curr  = old;
    }

    // Block reduction, then one atomic per tile.
    sums[t] = sum;
    keys[t] = key;
    __syncthreads();
    for (int step = nt / 2; step > 0; step /= 2) {
        if (t < step) {
            sums[t] += sums[t + step];
            keys[t] = max(keys[t], keys[t + step]);
        }
        __syncthreads();
    }
    if (t == 0) {
        atomicAdd(checksum, sums[0]);
        atomicMax(best, keys[0]);
    }
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: %s N M ID T\n", argv[0]);
        return 1;
    }
    const int N  = std::atoi(argv[1]);
    const int M  = std::atoi(argv[2]);
    const int id = std::atoi(argv[3]);
    const int T  = std::atoi(argv[4]);
    if (N < 1 || M < 1 || id < 0 || N >= (int)MAXC || M >= (int)MAXC ||
        T < 1 || T > MAXT) {
        std::fprintf(stderr, "Need 1 <= N, M < %u, ID >= 0, 1 <= T <= %d\n",
                     MAXC, MAXT);
        return 1;
    }
    const Params p = make_params(id);

    std::vector<char> hA(N + 1), hB(M + 1);
    for (int i = 1; i <= N; i++) hA[i] = seq_char(2u * p.seed, (uint32_t)i);
    for (int j = 1; j <= M; j++) hB[j] = seq_char(2u * p.seed + 1u, (uint32_t)j);

    const int tilesI = (N + T - 1) / T;
    const int tilesJ = (M + T - 1) / T;
    int threads = 1;                       // largest power of two <= min(T, THREADS)
    while (threads * 2 <= std::min(T, THREADS)) threads *= 2;

    // Device memory, O(N + M): sequences and tile borders only.
    char *A, *B;
    int *row, *col, *corner;
    unsigned int* dSum;
    unsigned long long* dBest;
    const size_t rowBytes = (M + 1) * sizeof(int);
    const size_t colBytes = (N + 1) * sizeof(int);
    const size_t cornerBytes = (tilesI + tilesJ - 1) * sizeof(int);

    CHECK(cudaMalloc(&A, N + 1));
    CHECK(cudaMalloc(&B, M + 1));
    CHECK(cudaMalloc(&row, rowBytes));
    CHECK(cudaMalloc(&col, colBytes));
    CHECK(cudaMalloc(&corner, cornerBytes));
    CHECK(cudaMalloc(&dSum, sizeof(unsigned int)));
    CHECK(cudaMalloc(&dBest, sizeof(unsigned long long)));

    CHECK(cudaMemcpy(A, hA.data(), N + 1, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, hB.data(), M + 1, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(row, 0, rowBytes));
    CHECK(cudaMemset(col, 0, colBytes));
    CHECK(cudaMemset(corner, 0, cornerBytes));
    CHECK(cudaMemset(dSum, 0, sizeof(unsigned int)));
    CHECK(cudaMemset(dBest, 0, sizeof(unsigned long long)));

    // Shared memory per block: 5 arrays of T + 1 ints.
    const size_t shmBytes = 5 * (size_t)(T + 1) * sizeof(int);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));

    for (int D = 0; D <= tilesI + tilesJ - 2; D++) {
        const int first = std::max(0, D - (tilesJ - 1));
        const int last  = std::min(tilesI - 1, D);

        tile_kernel<<<last - first + 1, threads, shmBytes>>>(A, B, N, M, T,
                                   D, first, tilesJ, p, row, col, corner, dSum, dBest);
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
    if (key != 0) {
        best = (int)(key >> 40);
        bi = (int)(MAXC - ((key >> 20) & MAXC));
        bj = (int)(MAXC - (key & MAXC));
    }
    std::printf("best=%d i=%d j=%d checksum=%u time=%.6f\n",
                best, bi, bj, checksum, ms / 1000.0);

    cudaFree(A); cudaFree(B); cudaFree(row); cudaFree(col);
    cudaFree(corner); cudaFree(dSum); cudaFree(dBest);
    return 0;
}
