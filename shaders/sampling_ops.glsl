// Top-k candidates over a vocabulary (op 32), at most 64: each workgroup, one
// wave64, keeps the best p.d of 1,024 elements (16 per lane), in order, with
// ties by ascending ID.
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
