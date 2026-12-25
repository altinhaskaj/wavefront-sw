# Builds every version.  "make" = CPU programs, "make cuda" = GPU programs.
# Recipes start with ">" instead of a TAB, so pasting cannot break them.
.RECIPEPREFIX = >

CXXFLAGS = -O3 -Wall -Wextra -fopenmp
NVFLAGS  = -O3 -std=c++17 -arch=sm_75

ifeq ($(OS),Windows_NT)
  # Windows: MSYS2 g++ and MS-MPI
  MPICXX   = g++
  MPIFLAGS =
  MPILIB   = -lmsmpi
  EXE      = .exe
else
  # Linux: Open MPI
  MPICXX   = mpicxx
  MPIFLAGS = -DOMPI_SKIP_MPICXX
  MPILIB   =
  EXE      =
endif

# Create the build folder if it does not exist yet.
ifeq ($(wildcard build),)
  $(shell mkdir build)
endif

CPU = build/sw_seq$(EXE) build/sw_diag$(EXE) build/sw_tiled$(EXE) \
      build/pingpong$(EXE) build/sw_mpi$(EXE) build/sw_hybrid$(EXE)
GPU = build/sw_cuda_naive build/sw_cuda_tiled build/sw_cuda_opt

.PHONY: all cuda
all: $(CPU)
cuda: $(GPU)

$(CPU) $(GPU): include/common.h

build/sw_seq$(EXE): src/seq/sw_seq.cpp
> g++ $(CXXFLAGS) $< -o $@

build/sw_diag$(EXE): src/openmp/sw_omp_diag.cpp
> g++ $(CXXFLAGS) $< -o $@

build/sw_tiled$(EXE): src/openmp/sw_omp_tiled.cpp
> g++ $(CXXFLAGS) $< -o $@

build/pingpong$(EXE): src/mpi/pingpong.cpp
> $(MPICXX) $(CXXFLAGS) $(MPIFLAGS) $< -o $@ $(MPILIB)

build/sw_mpi$(EXE): src/mpi/sw_mpi.cpp
> $(MPICXX) $(CXXFLAGS) $(MPIFLAGS) $< -o $@ $(MPILIB)

build/sw_hybrid$(EXE): src/hybrid/sw_hybrid.cpp
> $(MPICXX) $(CXXFLAGS) $(MPIFLAGS) $< -o $@ $(MPILIB)

build/sw_cuda_%: src/cuda/sw_cuda_%.cu
> nvcc $(NVFLAGS) $< -o $@