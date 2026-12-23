#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>
#include "../../include/common.h"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s N M ID\n", argv[0]);
        return 1;
    }
    const int N  = std::atoi(argv[1]);   // rows (length of A)
    const int M  = std::atoi(argv[2]);   // columns (length of B)
    const int id = std::atoi(argv[3]);   // personal ID k
    if (N < 1 || M < 1 || id < 0) {
        std::fprintf(stderr, "Need N >= 1, M >= 1, ID >= 0\n");
        return 1;
    }
    const Params p = make_params(id);

    // Generate the sequences. Index 0 is unused, so indices match the PDF.
    std::vector<char> A(N + 1), B(M + 1);
    for (int i = 1; i <= N; i++) A[i] = seq_char(2u * p.seed, (uint32_t)i);
    for (int j = 1; j <= M; j++) B[j] = seq_char(2u * p.seed + 1u, (uint32_t)j);

    // Only two rows of H are kept in memory. Both start as zeros.
    std::vector<int> prev(M + 1, 0), curr(M + 1, 0);

    int best = 0, best_i = 0, best_j = 0;
    uint32_t checksum = 0;

    const double start = omp_get_wtime();

    for (int i = 1; i <= N; i++) {
        curr[0] = 0;                              // left border
        for (int j = 1; j <= M; j++) {
            const int score = (A[i] == B[j]) ? p.match : p.mismatch;
            int h = 0;
            h = std::max(h, prev[j - 1] + score); // top-left
            h = std::max(h, prev[j] + p.gap);     // top
            h = std::max(h, curr[j - 1] + p.gap); // left
            curr[j] = h;

            checksum += (uint32_t)h;
            if (h > best) {                       // ">" keeps the FIRST best
                best = h;
                best_i = i;
                best_j = j;
            }
        }
        std::swap(prev, curr);                    // current row becomes previous
    }

    const double seconds = omp_get_wtime() - start;

    std::printf("best=%d i=%d j=%d checksum=%u time=%.6f\n",
                best, best_i, best_j, (unsigned)checksum, seconds);
    return 0;
}