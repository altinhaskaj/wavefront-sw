#include <algorithm>
#include <cstdio>
#include <vector>
#include <mpi.h>

// Number of round trips to average: many for small messages, few for big ones.
static int repetitions(int bytes) {
    if (bytes <= 4096) return 2000;
    if (bytes <= 65536) return 500;
    if (bytes <= 1048576) return 100;
    return 20;
}

// Rank 0 sends n bytes to rank 1, and rank 1 sends them back, reps times.
static void exchange(char* buf, int n, int reps, int rank) {
    for (int r = 0; r < reps; r++) {
        if (rank == 0) {
            MPI_Send(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
            MPI_Recv(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else {
            MPI_Recv(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Send(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) {
        if (rank == 0) std::fprintf(stderr, "Run with exactly 2 ranks.\n");
        MPI_Finalize();
        return 1;
    }

    const int MAX_BYTES = 16 * 1024 * 1024;   // 16 MB
    const int TRIALS = 5;                     // we report the median
    std::vector<char> buf(MAX_BYTES, 'x');
    std::vector<double> sizes, times;

    if (rank == 0) std::printf("bytes,time_us\n");

    for (int n = 1; n <= MAX_BYTES; n *= 2) {
        const int reps = repetitions(n);
        std::vector<double> trial(TRIALS);

        exchange(buf.data(), n, reps / 10 + 1, rank);   // warm-up, not timed

        for (int t = 0; t < TRIALS; t++) {
            MPI_Barrier(MPI_COMM_WORLD);
            const double start = MPI_Wtime();
            exchange(buf.data(), n, reps, rank);
            // One-way time = half of one round trip.
            trial[t] = (MPI_Wtime() - start) / (2.0 * reps);
        }
        std::sort(trial.begin(), trial.end());
        const double median = trial[TRIALS / 2];

        if (rank == 0) {
            std::printf("%d,%.4f\n", n, median * 1e6);
            sizes.push_back(n);
            times.push_back(median);
        }
    }

    if (rank == 0) {
        // Fit T(n) = alpha + beta * n by least squares on the RELATIVE error
        // (weight 1/T^2), so small messages count as much as large ones.
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t k = 0; k < sizes.size(); k++) {
            const double w = 1.0 / (times[k] * times[k]);
            sw  += w;
            sx  += w * sizes[k];
            sy  += w * times[k];
            sxx += w * sizes[k] * sizes[k];
            sxy += w * sizes[k] * times[k];
        }
        const double beta  = (sw * sxy - sx * sy) / (sw * sxx - sx * sx);
        const double alpha = (sy - beta * sx) / sw;
        std::printf("# alpha_us=%.4f beta_ns_per_byte=%.4f bandwidth_GB_per_s=%.2f\n",
                    alpha * 1e6, beta * 1e9, 1.0 / beta / 1e9);
    }

    MPI_Finalize();
    return 0;
}