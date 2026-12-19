
// Blockwise signed Walsh-Hadamard rotation (tritspeed signed_hadamard, blockwise):
// out[v][b*n + i] = (H_n . (signs * in[v][b*n ..]))[i] / sqrt(n), with one sign vector shared by every block.
// Input is BF16 (IN_BF16) or FP32; output FP32. n is a power of two from 128 to 2048.
// Dispatch: (len / n, vectors, 1) with 128 threads/group; each thread holds n/128 values.
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

#ifdef IN_BF16
layout(set = 0, binding = 0) readonly buffer InBuf { uint16_t IN[]; };
#define LOAD(i) bf(IN[i])
#else
layout(set = 0, binding = 0) readonly buffer InBuf { float IN[]; };
#define LOAD(i) IN[i]
#endif
layout(set = 0, binding = 1) readonly buffer SignBuf { int8_t SIGNS[]; };
layout(set = 0, binding = 2) writeonly buffer OutBuf { float OUT[]; };

layout(push_constant) uniform PC {
    uint len;   // values per vector
    uint n;     // block size
    float inv_sqrt_n;
} pc;

shared float buf[2048];

void main() {
    uint t = gl_LocalInvocationID.x;
    uint base = gl_WorkGroupID.y * pc.len + gl_WorkGroupID.x * pc.n;
    for (uint i = t; i < pc.n; i += 128u) buf[i] = LOAD(base + i) * float(SIGNS[i]);
    barrier();
    for (uint h = 1u; h < pc.n; h <<= 1u) {
        for (uint p = t; p < (pc.n >> 1u); p += 128u) {
            uint i = (p / h) * (h << 1u) + (p % h);
            float a = buf[i];
            float b = buf[i + h];
            buf[i] = a + b;
            buf[i + h] = a - b;
        }
        barrier();
    }
    for (uint i = t; i < pc.n; i += 128u) OUT[base + i] = buf[i] * pc.inv_sqrt_n;
}
