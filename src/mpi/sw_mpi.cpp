#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <mpi.h>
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

// Computes rows i0..i1 of this rank's columns 1..w.
//   row : in = row i0-1, out = row i1
//   col : in = column left of my part, out = my last column (index 0 = row i0)
static void compute_block(const char* A, const char* B, const Params p,
                          int i0, int i1, int w, int corner,
                          int* row, int* col,
                          Best& best, uint32_t& checksum) {
    int diag_start = corner;
    const int pair_score[2] = {p.mismatch, p.match};
    uint32_t sum = 0;
    Best local = best;

    for (int i = i0; i <= i1; i++) {
        const char a = A[i];
        int left = col[i - i0];
        int diag = diag_start;
        diag_start = left;
        int row_max = 0;

        for (int j = 1; j <= w; j++) {
            const int up = row[j];
            const int score = pair_score[a == B[j]];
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
        if (row_max > 0 && row_max >= local.score) {
            int j = 1;
            while (row[j] != row_max) j++;
            const Best cell = {row_max, i, j};
            if (better(cell, local)) local = cell;
        }
        col[i - i0] = left;
    }
    best = local;
    checksum += sum;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc != 5) {
        if (rank == 0) std::fprintf(stderr, "Usage: %s N M ID BH\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    const int N  = std::atoi(argv[1]);
    const int M  = std::atoi(argv[2]);
    const int id = std::atoi(argv[3]);
    const int BH = std::atoi(argv[4]);     // block height
    if (N < 1 || M < 1 || id < 0 || BH < 1) {
        if (rank == 0) std::fprintf(stderr, "Need N, M, BH >= 1 and ID >= 0\n");
        MPI_Finalize();
        return 1;
    }
    const Params p = make_params(id);

    // Column distribution. If M < P, the extra ranks get no columns.
    const int active = std::min(P, M);
    int width = 0, first = 1;              // my columns: first .. first+width-1
    if (rank < active) {
        const int base = M / active, extra = M % active;
        width = base + (rank < extra ? 1 : 0);
        first = 1 + rank * base + std::min(rank, extra);
    }

    // Every rank needs all of A, but only its own part of B.
    std::vector<char> A(N + 1), B(width + 1);
    for (int i = 1; i <= N; i++) A[i] = seq_char(2u * p.seed, (uint32_t)i);
    for (int j = 1; j <= width; j++)
        B[j] = seq_char(2u * p.seed + 1u, (uint32_t)(first + j - 1));

    const int bh = std::min(BH, N);
    std::vector<int> row(width + 1, 0);    // last computed row of my columns
    std::vector<int> msg(bh + 1, 0);       // msg[0] = corner, rest = column

    Best best = {0, 0, 0};
    uint32_t checksum = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    if (rank < active) {
        for (long long top = 1; top <= N; top += bh) {
            const int i0 = (int)top;
            const int i1 = (int)std::min((long long)N, top + bh - 1);
            const int h = i1 - i0 + 1;     // the last block may be smaller

            if (rank > 0) {
                MPI_Recv(msg.data(), h + 1, MPI_INT, rank - 1, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                std::fill(msg.begin(), msg.end(), 0);   // left border of H
            }

            const int corner = msg[0];
            const int next_corner = row[width];  // H[i0-1][my last column]

            compute_block(A.data(), B.data(), p, i0, i1, width, corner,
                          row.data(), msg.data() + 1, best, checksum);

            if (rank + 1 < active) {
                msg[0] = next_corner;
                MPI_Send(msg.data(), h + 1, MPI_INT, rank + 1, 0,
                         MPI_COMM_WORLD);
            }
        }
    }

    // Convert my column number to a global column number.
    if (best.score > 0) best.j += first - 1;

    unsigned mine = checksum, total = 0;
    MPI_Reduce(&mine, &total, 1, MPI_UNSIGNED, MPI_SUM, 0, MPI_COMM_WORLD);

    // Collect every rank's best and apply the tie-break on rank 0.
    int my_best[3] = {best.score, best.i, best.j};
    std::vector<int> all(3 * P);
    MPI_Gather(my_best, 3, MPI_INT, all.data(), 3, MPI_INT, 0, MPI_COMM_WORLD);

    Best global = {0, 0, 0};
    if (rank == 0) {
        for (int r = 0; r < P; r++) {
            const Best c = {all[3 * r], all[3 * r + 1], all[3 * r + 2]};
            if (better(c, global)) global = c;
        }
    }

    const double elapsed = MPI_Wtime() - start;
    double slowest = 0;                    // report the slowest rank
    MPI_Reduce(&elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::printf("best=%d i=%d j=%d checksum=%u time=%.6f\n",
                    global.score, global.i, global.j, total, slowest);
    }
    MPI_Finalize();
    return 0;
}