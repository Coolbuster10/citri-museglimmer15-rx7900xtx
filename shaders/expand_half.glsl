// Four bytes as two binary16 pairs, bytes 0 and 2 then 1 and 3: OR-ing a
// byte into 1024's mantissa makes 1024+byte exactly (signed bytes offset by
// 128). muse_expand_codes orders activations the same way, so the products
// are unchanged.
uvec2 expand_bytes(uint v,bool signed_codes,float scale,float bias) {
    if(signed_codes) v^=0x80808080u;
    uint even=(v&0x00ff00ffu)|0x64006400u, odd=((v>>8)&0x00ff00ffu)|0x64006400u;
    f16vec2 zero=f16vec2(signed_codes ? 1152.0 : 1024.0);
    f16vec2 s=f16vec2(scale),b=f16vec2(bias);
    return uvec2(packFloat2x16(fma(unpackFloat2x16(even)-zero,s,b)),packFloat2x16(fma(unpackFloat2x16(odd)-zero,s,b)));
}

uvec2 weight_pair(QuantBlock block,uint fmt,uint j) {
    if(fmt==G_IQ3S || fmt==G_IQ3XXS) {
        float scale=block.d*block.factors.x*(fmt==G_IQ3S ? 1.0 : 0.5);
        return expand_bytes(block.codes[j],true,scale,0);
    }
    if(fmt==G_IQ2XXS || fmt==G_IQ2XS || fmt==G_IQ2S)
        return expand_bytes(block.codes[j],true,block.d*0.25*block.factors[j/4],0);
    if(fmt==G_Q4 || fmt==G_Q5) return expand_bytes(block.codes[j],false,block.factors.x,block.factors.y);
    if(fmt==G_Q2) return expand_bytes(block.codes[j],false,block.factors[j/4],block.mins[j/4]);
    bool halves=fmt==G_Q6 || fmt==G_Q3 || fmt==G_IQ1S || fmt==G_IQ1M;
    return expand_bytes(block.codes[j],true,halves ? block.factors[j/4] : block.d,0);
}
