#ifndef COMMON_H
#define COMMON_H

#include <stdint.h>

/* From the project PDF, section 2.1. Do not change. */
static uint32_t fmix32(uint32_t x) {        /* MurmurHash3 finalizer */
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}

/* k-th character (k = 1, 2, ...) of the sequence with stream id sid */
static char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

/* Personal parameters, PDF section 3. */
struct Params {
    uint32_t seed;
    int match, mismatch, gap;
};

static Params make_params(int id) {
    static const int MATCH[8]    = { 2,  3,  2,  3,  2,  3,  2,  3};
    static const int MISMATCH[8] = {-3, -3, -2, -4, -4, -3, -3, -4};
    static const int GAP[8]      = {-4, -5, -4, -5, -3, -6, -5, -6};

    Params p;
    p.seed     = 1000u * (uint32_t)id + 17u;
    p.match    = MATCH[id % 8];
    p.mismatch = MISMATCH[id % 8];
    p.gap      = GAP[id % 8];
    return p;
}

#endif