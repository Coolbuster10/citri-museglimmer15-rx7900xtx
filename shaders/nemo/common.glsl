#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// Weights, state and constants of a group of layers; and the working data that all groups
// share, whose first two words are the position of the batch's first token and its size.
// Rows of working data are one token each: token z of a dispatch's gl_NumWorkGroups.z.
layout(binding=0,std430) buffer Arena { uint w[]; };
layout(binding=1,std430) buffer Work { uint a[]; };
#define POSITION a[0]
#define COUNT a[1]
#define TOKEN gl_WorkGroupID.z
float weightf(uint at) { return uintBitsToFloat(w[at]); }
float readf(uint at) { return uintBitsToFloat(a[at]); }
void put(uint at,float x) { a[at]=floatBitsToUint(x); }
float bf16(uint base,uint i) { return uintBitsToFloat(((w[base+i/2]>>(16*(i&1)))&0xffff)<<16); }
vec4 signed_bytes(uint x) { return vec4(ivec4(int(x)<<24,int(x)<<16,int(x)<<8,int(x))>>24); }
float half_at(uint at,uint i) { return unpackHalf2x16(w[at+i/2]>>(16*(i&1))).x; }
#ifdef EMIT
// A projection's input, 32 elements per subgroup. For one token: a scale, signed bytes and
// their sum (ten words). For a batch's matrix kernels: binary16 in the order of weight_pair
// (expand_half.glsl), elements 0 2 1 3 of each four.
layout(constant_id=0) const uint HALF=0;
void emit(uint base,uint block,float value) {
    uint lane=gl_SubgroupInvocationID;
    if(HALF!=0) {
        float other=subgroupShuffleXor(value,2);
        if((lane&2)==0) a[base+16*block+2*(lane/4)+(lane&1)]=packFloat2x16(f16vec2(value,other));
        return;
    }
    uint at=base+10*block;
    float scale=subgroupMax(abs(value))/127.0;
    int code=scale==0 ? 0 : int(roundEven(value/scale));
    int total=subgroupAdd(code);
    uint bits=uint(code)&255;
    bits|=subgroupShuffleXor(bits,1)<<8;
    bits|=subgroupShuffleXor(bits,2)<<16;
    if(lane==0) { put(at,scale); a[at+9]=uint(total); }
    if(lane%4==0) a[at+1+lane/4]=bits;
}
#endif
