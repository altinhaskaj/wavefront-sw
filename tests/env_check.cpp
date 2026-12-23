#include <cstdio>
#include <mpi.h>
#include <omp.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);                // start MPI

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);  // my process number
    MPI_Comm_size(MPI_COMM_WORLD, &size);  // total number of processes

    int threads = 0;
    #pragma omp parallel                   // start a team of threads
    {
        #pragma omp single                 // only one thread does this
        threads = omp_get_num_threads();
    }

    std::printf("Hello from rank %d of %d, OpenMP threads: %d\n",
                rank, size, threads);

    MPI_Finalize();                        // stop MPI
    return 0;
}