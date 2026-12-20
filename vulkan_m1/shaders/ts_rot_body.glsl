// Blockwise signed Walsh-Hadamard rotation (tritspeed signed_hadamard, blockwise):
// out[v][b*n + i] = (H_n . (signs * in[v][b*n ..]))[i] / sqrt(n), with one sign vector shared by every block.
// Input is BF16 (IN_BF16) or FP32; output FP32. n is a power of two from 128 to 2048.
// Dispatch: (len / n, vectors, 1) with 64 threads/group.
// Fast path (n == 128): 1 full Adreno 840 wave (64 lanes x 2 elems), ZERO shared memory and ZERO barriers!
// (On 32-lane desktop GPUs, uses 1 tiny shared-mem exchange for the h=32 butterfly.)
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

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
    if (pc.n == 128u) {
        float v0 = LOAD(base + t) * float(SIGNS[t]);
        float v1 = LOAD(base + t + 64u) * float(SIGNS[t + 64u]);

        // Stages h = 1, 2, 4, 8, 16: purely in-register subgroupShuffleXor (works on 32- and 64-lane GPUs).
        for (uint h = 1u; h <= 16u; h <<= 1u) {
            float sgn = ((t & h) == 0u) ? 1.0 : -1.0;
            float p0 = subgroupShuffleXor(v0, h);
            float p1 = subgroupShuffleXor(v1, h);
            v0 = fma(sgn, v0, p0);
            v1 = fma(sgn, v1, p1);
        }
        // Stage h = 32: in-register on 64-lane Adreno, 1 shared exchange on 32-lane GPUs.
        if (gl_SubgroupSize >= 64u) {
            float sgn = ((t & 32u) == 0u) ? 1.0 : -1.0;
            float p0 = subgroupShuffleXor(v0, 32u);
            float p1 = subgroupShuffleXor(v1, 32u);
            v0 = fma(sgn, v0, p0);
            v1 = fma(sgn, v1, p1);
        } else {
            buf[t] = v0;
            buf[t + 64u] = v1;
            barrier();
            float sgn = ((t & 32u) == 0u) ? 1.0 : -1.0;
            float p0 = buf[t ^ 32u];
            float p1 = buf[(t ^ 32u) + 64u];
            v0 = fma(sgn, v0, p0);
            v1 = fma(sgn, v1, p1);
        }
        // Stage h = 64: purely local pair butterfly.
        float a = v0 + v1;
        float b = v0 - v1;
        OUT[base + t] = a * pc.inv_sqrt_n;
        OUT[base + t + 64u] = b * pc.inv_sqrt_n;
        return;
    }

    for (uint i = t; i < pc.n; i += 64u) buf[i] = LOAD(base + i) * float(SIGNS[i]);
    barrier();
    for (uint h = 1u; h < pc.n; h <<= 1u) {
        for (uint p = t; p < (pc.n >> 1u); p += 64u) {
            uint i = (p / h) * (h << 1u) + (p % h);
            float a = buf[i];
            float b = buf[i + h];
            buf[i] = a + b;
            buf[i + h] = a - b;
        }
        barrier();
    }
    for (uint i = t; i < pc.n; i += 64u) OUT[base + i] = buf[i] * pc.inv_sqrt_n;
}
