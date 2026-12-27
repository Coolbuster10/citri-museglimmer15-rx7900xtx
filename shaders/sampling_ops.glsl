// Top-k candidates over a vocabulary (op 32), shared by the model decode
// shaders.
#ifdef MUSE
// Wave64 subgroup selection over 1,024 elements per workgroup (16 per lane),
// zero barriers and zero shared memory: 3 passes instead of 6 for 202,048 vocab
// and K=64, bit-identical to the 256-element bitonic sort.
#define TOP_CANDIDATES_CHUNK 1024
#define TOP_PER_LANE (TOP_CANDIDATES_CHUNK / 64)
void top_candidates() {
    float v[TOP_PER_LANE];
    uint ids[TOP_PER_LANE];
    [[unroll]] for (uint j = 0; j < TOP_PER_LANE; j++) {
        uint n = row * TOP_CANDIDATES_CHUNK + j * 64 + lane;
        ids[j] = n >= p.c ? 0xffffffffu : (p.e == 0 ? n : w[p.a + 2 * n]);
        v[j]   = n >= p.c ? -1.0 / 0.0  : readf(p.a + (p.e == 0 ? n : 2 * n + 1));
    }
    uint out_id = 0xffffffffu;
    float out_val = -1.0 / 0.0;
    for (uint k = 0; k < p.d; k++) {
        float best = -1.0 / 0.0;
        [[unroll]] for (uint j = 0; j < TOP_PER_LANE; j++) best = max(best, v[j]);
        best = subgroupMax(best);
        uint win = 0xffffffffu;
        [[unroll]] for (uint j = 0; j < TOP_PER_LANE; j++) if (v[j] == best) win = min(win, ids[j]);
        win = subgroupMin(win);
        [[unroll]] for (uint j = 0; j < TOP_PER_LANE; j++) {
            if (ids[j] == win) { v[j] = -1.0 / 0.0; ids[j] = 0xffffffffu; }
        }
        if (lane == k) { out_id = win; out_val = best; }
    }
    if (lane < p.d) {
        uint dest = p.b + 2 * (row * p.d + lane);
        w[dest] = out_id;
        put(dest + 1, out_val);
    }
}
#else
// Top-k candidates over a vocabulary (op 32), shared by the model decode
// shaders.
shared float sort_value[256];
shared uint sort_id[256];
void top_candidates() {
    for(uint i=lane;i<256;i+=64) {
        uint n=row*256+i;
        sort_value[i]=n>=p.c ? -1.0/0.0 : readf(p.a+(p.e==0 ? n : 2*n+1));
        sort_id[i]=n>=p.c ? 0xffffffffu : p.e==0 ? n : w[p.a+2*n];
    }
    barrier();
    for(uint k=2;k<=256;k*=2) for(uint j=k/2;j>0;j/=2) {
        for(uint pair=lane;pair<128;pair+=64) {
            uint i=(pair/j)*2*j+pair%j, other=i+j;
            float a=sort_value[i],b=sort_value[other];
            uint ia=sort_id[i],ib=sort_id[other];
            bool after=a<b || (a==b && ia>ib);
            if(after==((i&k)==0)) {
                sort_value[i]=b; sort_value[other]=a;
                sort_id[i]=ib; sort_id[other]=ia;
            }
        }
        barrier();
    }
    if(lane<p.d) {
        uint dest=p.b+2*(row*p.d+lane);
        w[dest]=sort_id[lane]; put(dest+1,sort_value[lane]);
    }
}
#endif
