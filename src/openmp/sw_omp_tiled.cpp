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

// Computes one tile. The hot loop works only on local variables, so the
// compiler can keep them in CPU registers.
static void compute_tile(const char* A, const char* B, const Params p,
                         int i0, int i1, int j0, int j1,
                         int* row, int* col, int& corner,
                         Best& best, uint32_t& checksum) {
    int diag_start = corner;               // H[i0-1][j0-1]
    uint32_t sum = 0;
    Best local = best;

    for (int i = i0; i <= i1; i++) {
        const char a = A[i];
        int left = col[i];                 // H[i][j0-1]
        int diag = diag_start;             // H[i-1][j0-1]
        diag_start = left;                 // for the next row
        int row_max = 0;                   // largest value in this row

        for (int j = j0; j <= j1; j++) {
            const int up = row[j];         // H[i-1][j]
            const int score = (a == B[j]) ? p.match : p.mismatch;
            int h = 0;
            h = std::max(h, diag + score);
            h = std::max(h, up + p.gap);
            h = std::max(h, left + p.gap);

            row[j] = h;
            diag = up;
            left = h;

            sum += (uint32_t)h;
            row_max = std::max(row_max, h);
        }
        // Search for the position only if this row can beat the best so far.
        if (row_max > 0 && row_max >= local.score) {
            int j = j0;
            while (row[j] != row_max) j++;  // first column holding row_max
            const Best cell = {row_max, i, j};
            if (better(cell, local)) local = cell;
        }
        col[i] = left;                     // H[i][j1]
    }
    corner = row[j1];                      // H[i1][j1]
    best = local;
    checksum += sum;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: %s N M ID T\n", argv[0]);
        return 1;
    }
    const int N  = std::atoi(argv[1]);
    const int M  = std::atoi(argv[2]);
    const int id = std::atoi(argv[3]);
    const int T  = std::atoi(argv[4]);    // tile size
    if (N < 1 || M < 1 || id < 0 || T < 1) {
        std::fprintf(stderr, "Need N, M, T >= 1 and ID >= 0\n");
        return 1;
    }
    const Params p = make_params(id);

    std::vector<char> A(N + 1), B(M + 1);
    for (int i = 1; i <= N; i++) A[i] = seq_char(2u * p.seed, (uint32_t)i);
    for (int j = 1; j <= M; j++) B[j] = seq_char(2u * p.seed + 1u, (uint32_t)j);

    const int TI = (N - 1) / T + 1;       // number of tile rows
    const int TJ = (M - 1) / T + 1;       // number of tile columns

    // Only tile borders are stored. All start as zeros.
    std::vector<int> row(M + 1, 0);       // bottom row of the tile above
    std::vector<int> col(N + 1, 0);       // right column of the tile to the left
    std::vector<int> corner(TI + TJ - 1, 0); // one corner per table diagonal

    Best best = {0, 0, 0};
    uint32_t checksum = 0;

    const double start = omp_get_wtime();

    #pragma omp parallel reduction(+:checksum)
    {
        Best local = {0, 0, 0};

        for (int s = 0; s <= TI + TJ - 2; s++) {   // tile diagonals
            const int first = std::max(0, s - (TJ - 1));
            const int last  = std::min(TI - 1, s);

            #pragma omp for schedule(dynamic, 1)
            for (int ti = first; ti <= last; ti++) {
                const int tj = s - ti;
                const int i0 = ti * T + 1;
                const int j0 = tj * T + 1;
                const int i1 = (ti == TI - 1) ? N : i0 + T - 1;  // last tile
                const int j1 = (tj == TJ - 1) ? M : j0 + T - 1;  // may be smaller

                const int k = ti - tj + (TJ - 1);
                compute_tile(A.data(), B.data(), p, i0, i1, j0, j1,
                             row.data(), col.data(), corner[k], local, checksum);
            }   // implicit barrier: the tile diagonal is finished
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