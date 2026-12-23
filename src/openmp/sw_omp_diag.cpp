#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>
#include "../../include/common.h"

// Best score and its position.
struct Best {
    int score, i, j;
};

// True if a wins over b: higher score, then smaller i, then smaller j.
static bool better(const Best& a, const Best& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.i != b.i) return a.i < b.i;
    return a.j < b.j;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s N M ID\n", argv[0]);
        return 1;
    }
    const int N  = std::atoi(argv[1]);
    const int M  = std::atoi(argv[2]);
    const int id = std::atoi(argv[3]);
    if (N < 1 || M < 1 || id < 0) {
        std::fprintf(stderr, "Need N >= 1, M >= 1, ID >= 0\n");
        return 1;
    }
    const Params p = make_params(id);

    std::vector<char> A(N + 1), B(M + 1);
    for (int i = 1; i <= N; i++) A[i] = seq_char(2u * p.seed, (uint32_t)i);
    for (int j = 1; j <= M; j++) B[j] = seq_char(2u * p.seed + 1u, (uint32_t)j);

    // Three anti-diagonals, indexed by the row number i. All start as zeros.
    std::vector<int> d0(N + 1, 0), d1(N + 1, 0), d2(N + 1, 0);
    int* prev2 = d0.data();   // diagonal d-2
    int* prev  = d1.data();   // diagonal d-1
    int* curr  = d2.data();   // diagonal d

    Best best = {0, 0, 0};
    uint32_t checksum = 0;

    const double start = omp_get_wtime();

    #pragma omp parallel reduction(+:checksum)
    {
        Best local = {0, 0, 0};              // private to each thread

        for (long long d = 2; d <= (long long)N + M; d++) {
            const int lo = (int)std::max(1LL, d - M);
            const int hi = (int)std::min((long long)N, d - 1);

            #pragma omp for schedule(static)
            for (int i = lo; i <= hi; i++) {
                const int j = (int)(d - i);
                const int score = (A[i] == B[j]) ? p.match : p.mismatch;
                int h = 0;
                h = std::max(h, prev2[i - 1] + score); // top-left
                h = std::max(h, prev[i - 1] + p.gap);  // top
                h = std::max(h, prev[i] + p.gap);      // left
                curr[i] = h;

                checksum += (uint32_t)h;
                const Best cell = {h, i, j};
                if (h > 0 && better(cell, local)) local = cell;
            }   // implicit barrier: the whole diagonal is finished

            #pragma omp single
            {
                curr[0] = 0;                       // top border, H[0][d]
                if (d <= N) curr[(int)d] = 0;      // left border, H[d][0]
                int* old = prev2;                  // rotate the buffers
                prev2 = prev;
                prev  = curr;
                curr  = old;
            }   // implicit barrier: everyone sees the new pointers
        }

        #pragma omp critical
        {
            if (better(local, best)) best = local;
        }
    }

    const double seconds = omp_get_wtime() - start;

    std::printf("best=%d i=%d j=%d checksum=%u time=%.6f\n",
                best.score, best.i, best.j, (unsigned)checksum, seconds);
    return 0;
}