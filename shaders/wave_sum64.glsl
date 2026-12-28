#ifndef SUM64_TYPE
#define SUM64_TYPE float
#endif
// The sum over the workgroup, which is one wave64: every lane gets it.
SUM64_TYPE sum64(SUM64_TYPE x) {
    [[unroll]] for (uint s=32; s>0; s/=2) x += subgroupShuffleXor(x, s);
    return x;
}
