#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
layout(binding=0,std430) buffer Arena { uint w[]; };
float readf(uint at) { return uintBitsToFloat(w[at]); }
void put(uint at,float x) { w[at]=floatBitsToUint(x); }
float bf16(uint base,uint i) { return uintBitsToFloat(((w[base+i/2]>>(16*(i&1)))&0xffff)<<16); }
// A block of 32 activations, one per lane: its scale, 32 signed bytes and their sum.
void quantize(uint at,float value) {
    uint lane=gl_SubgroupInvocationID;
    float scale=subgroupMax(abs(value))/127.0;
    int code=scale==0 ? 0 : int(roundEven(value/scale));
    int total=subgroupAdd(code);
    uint bits=uint(code)&255;
    bits|=subgroupShuffleXor(bits,1)<<8;
    bits|=subgroupShuffleXor(bits,2)<<16;
    if(lane==0) { put(at,scale); w[at+9]=uint(total); }
    if(lane%4==0) w[at+1+lane/4]=bits;
}
