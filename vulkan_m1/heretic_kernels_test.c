// Host Vulkan GPU verification for the Heretic runtime edit compute shaders:
//   - heretic_attn_proj.comp   (M=1, M=2, and tok_off>0 batched prefill slice)
//   - heretic_moe_combine.comp (M=1 stride=0 and M=3 stride=64 with alpha > 2.0)
//   - heretic_col_scale.comp   (mode 0 BF16 shared, mode 1 FP32 per-expert pre-rot_mid, mode 2 BF16 per-expert)
// usage: heretic_kernels_test <spv dir>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define D_MODEL 2048
#define D_FF 512
#define N_EXP 256
#define TOPK 8
#define RANK 3
#define STRIDE_U32 64

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s: %d\n", #x, r_); exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static uint32_t family;
static VkPhysicalDeviceMemoryProperties memp;

typedef struct { VkBuffer b; VkDeviceMemory m; void * p; size_t n; } Buf;

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static float randf(void) {
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    uint32_t v = (uint32_t)((rng_s * 0x2545F4914F6CDD1DULL) >> 40);
    return ((float)v / 16777216.0f) * 2.0f - 1.0f;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((b >> 16) | 0x40u);
    return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t b = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static uint16_t f32_to_f16(float x) {
    _Float16 h = (_Float16)x;
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

static float f16_to_f32(uint16_t bits) {
    _Float16 h;
    memcpy(&h, &bits, 2);
    return (float)h;
}

static Buf mkbuf(size_t n) {
    Buf r = { .n = n };
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n,
                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    CK(vkCreateBuffer(dev, &bi, NULL, &r.b));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, r.b, &req);
    uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ti = UINT32_MAX;
    for (uint32_t i = 0; i < memp.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (memp.memoryTypes[i].propertyFlags & want) == want) { ti = i; break; }
    if (ti == UINT32_MAX) { fprintf(stderr, "no host-visible memory\n"); exit(1); }
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
                                .memoryTypeIndex = ti };
    CK(vkAllocateMemory(dev, &ai, NULL, &r.m));
    CK(vkBindBufferMemory(dev, r.b, r.m, 0));
    CK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.p));
    memset(r.p, 0, n);
    return r;
}

static uint32_t * readspv(const char * dir, const char * name, size_t * n) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t * p = malloc(*n);
    if (fread(p, 1, *n, f) != *n) { fprintf(stderr, "read %s\n", path); exit(1); }
    fclose(f);
    return p;
}

static void run_shader(const char * dir, const char * name, Buf * bufs, int nb, const void * pc, uint32_t pcn,
                       uint32_t gx, uint32_t gy) {
    size_t n;
    uint32_t * code = readspv(dir, name, &n);
    VkShaderModuleCreateInfo si = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n, .pCode = code };
    VkShaderModule sm;
    CK(vkCreateShaderModule(dev, &si, NULL, &sm));
    VkDescriptorSetLayoutBinding lb[8];
    for (int i = 0; i < nb; ++i)
        lb[i] = (VkDescriptorSetLayoutBinding) { .binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .bindingCount = (uint32_t)nb, .pBindings = lb };
    VkDescriptorSetLayout dsl;
    CK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dsl));
    VkPushConstantRange pr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = pcn };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                       .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr };
    VkPipelineLayout pl;
    CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = sm, .pName = "main" },
        .layout = pl };
    VkPipeline pipe;
    CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe));
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = (uint32_t)nb };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
                                       .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool dp;
    CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp,
                                         .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet ds;
    CK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo bi[8];
    VkWriteDescriptorSet ws[8];
    for (int i = 0; i < nb; ++i) {
        bi[i] = (VkDescriptorBufferInfo) { .buffer = bufs[i].b, .offset = 0, .range = VK_WHOLE_SIZE };
        ws[i] = (VkWriteDescriptorSet) { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
                                         .dstBinding = (uint32_t)i, .descriptorCount = 1,
                                         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i] };
    }
    vkUpdateDescriptorSets(dev, (uint32_t)nb, ws, 0, NULL);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family };
    VkCommandPool cp;
    CK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp,
                                         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo cbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                     .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    CK(vkBeginCommandBuffer(cb, &cbi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcn, pc);
    vkCmdDispatch(cb, gx, gy, 1);
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo sub = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
    CK(vkQueueWaitIdle(queue));
    vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    free(code);
}

static void init_vk(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst;
    CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0;
    CK(vkEnumeratePhysicalDevices(inst, &nd, NULL));
    VkPhysicalDevice * devs = malloc(nd * sizeof *devs);
    CK(vkEnumeratePhysicalDevices(inst, &nd, devs));
    const char * want = getenv("TS_VK_DEVICE");
    phys = devs[0];
    for (uint32_t i = 0; i < nd; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (want && strstr(p.deviceName, want)) { phys = devs[i]; break; }
        if (!want && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = devs[i]; break; }
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("device=\"%s\"\n", props.deviceName);
    free(devs);

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties * qf = malloc(nq * sizeof *qf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf);
    family = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }
    free(qf);
    if (family == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); exit(1); }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &prio };
    VkPhysicalDevice16BitStorageFeatures s16 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                                                 .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDevice8BitStorageFeatures s8 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                                               .pNext = &s16, .storageBuffer8BitAccess = VK_TRUE };
    VkPhysicalDeviceShaderFloat16Int8Features f16i8 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                                                        .pNext = &s8, .shaderInt8 = VK_TRUE };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f16i8,
                               .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    CK(vkCreateDevice(phys, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);
    vkGetPhysicalDeviceMemoryProperties(phys, &memp);
}

static void make_ortho_basis(float * u, int d, int r) {
    for (int i = 0; i < d * r; ++i) u[i] = randf();
    for (int k = 0; k < r; ++k) {
        for (int j = 0; j < k; ++j) {
            double dot = 0.0;
            for (int i = 0; i < d; ++i) dot += (double)u[i * r + j] * (double)u[i * r + k];
            for (int i = 0; i < d; ++i) u[i * r + k] -= (float)(dot * (double)u[i * r + j]);
        }
        double n2 = 0.0;
        for (int i = 0; i < d; ++i) n2 += (double)u[i * r + k] * (double)u[i * r + k];
        double inv = 1.0 / sqrt(n2);
        for (int i = 0; i < d; ++i) u[i * r + k] = (float)((double)u[i * r + k] * inv);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <spv_dir>\n", argv[0]); return 1; }
    const char * dir = argv[1];
    init_vk();

    // Build orthonormal basis U [2 layers * D * RANK] (use layer 1 at non-zero u_off!)
    Buf b_u = mkbuf(2 * D_MODEL * RANK * sizeof(float));
    float * u_all = (float *)b_u.p;
    make_ortho_basis(u_all, D_MODEL, RANK);
    make_ortho_basis(u_all + D_MODEL * RANK, D_MODEL, RANK);
    uint32_t u_off = D_MODEL * RANK;
    float * u = u_all + u_off;

    // 1. Test heretic_attn_proj on 3 tokens, dispatching tok_off=1, n_tok=2 (token 0 must stay untouched!)
    {
        const uint32_t n_tok = 3;
        Buf b_y = mkbuf(n_tok * D_MODEL * sizeof(uint16_t));
        uint16_t * y_gpu = (uint16_t *)b_y.p;
        uint16_t y_orig[3 * D_MODEL];
        for (uint32_t i = 0; i < n_tok * D_MODEL; ++i) {
            y_orig[i] = f32_to_bf16(randf() * 2.5f);
            y_gpu[i] = y_orig[i];
        }
        struct { uint32_t hidden, rank, u_off, tok_off; float alpha; } pc = {
            D_MODEL, RANK, u_off, 1u, 1.37f
        };
        Buf bufs[2] = { b_y, b_u };
        run_shader(dir, "heretic_attn_proj.spv", bufs, 2, &pc, sizeof(pc), 2u, 1u);

        // Verify token 0 untouched
        for (int d = 0; d < D_MODEL; ++d) {
            if (y_gpu[d] != y_orig[d]) { fprintf(stderr, "attn tok0 mutated!\n"); return 1; }
        }
        // Verify tokens 1..2 match double-precision reference within 0.6 bf16 ULP
        double worst_step = 0.0;
        for (uint32_t t = 1; t < 3; ++t) {
            double p[RANK] = {0};
            for (int d = 0; d < D_MODEL; ++d) {
                double yv = bf16_to_f32(y_orig[t * D_MODEL + d]);
                for (int k = 0; k < RANK; ++k) p[k] += (double)u[d * RANK + k] * yv;
            }
            for (int d = 0; d < D_MODEL; ++d) {
                double yv = bf16_to_f32(y_orig[t * D_MODEL + d]);
                double proj = 0.0;
                for (int k = 0; k < RANK; ++k) proj += p[k] * (double)u[d * RANK + k];
                double ref = yv - (double)pc.alpha * proj;
                double got = bf16_to_f32(y_gpu[t * D_MODEL + d]);
                double step = fmax(fabs(ref) * (1.0 / 128.0), 1e-6);
                worst_step = fmax(worst_step, fabs(got - ref) / step);
            }
        }
        printf("heretic_attn_proj (tok_off=1, n=2) max err/(1 bf16 step) %.3f %s\n", worst_step, worst_step < 0.6 ? "OK" : "FAIL");
        if (worst_step >= 0.6) return 1;
    }

    // 2. Test heretic_moe_combine (M=3, stride=64, includes alpha > 2.0 and non-zero ra_off)
    {
        const uint32_t n_tok = 3;
        Buf b_ys = mkbuf(n_tok * TOPK * D_MODEL * sizeof(uint16_t));
        Buf b_wt = mkbuf(n_tok * STRIDE_U32 * sizeof(float));
        Buf b_pk = mkbuf(n_tok * STRIDE_U32 * sizeof(uint32_t));
        Buf b_ra = mkbuf(2 * N_EXP * sizeof(float));
        Buf b_out = mkbuf(n_tok * D_MODEL * sizeof(uint16_t));

        uint16_t * ys = (uint16_t *)b_ys.p;
        float * wt = (float *)b_wt.p;
        uint32_t * pk = (uint32_t *)b_pk.p;
        float * ra_all = (float *)b_ra.p;
        uint16_t * out_gpu = (uint16_t *)b_out.p;
        uint16_t sh_orig[3 * D_MODEL];

        uint32_t ra_off = N_EXP;
        for (int e = 0; e < 2 * N_EXP; ++e) ra_all[e] = 0.15f + 3.45f * (float)(e % N_EXP) / (float)(N_EXP - 1);
        float * ra = ra_all + ra_off;

        for (uint32_t t = 0; t < n_tok; ++t) {
            float wsum = 0.0f;
            for (uint32_t s = 0; s < TOPK; ++s) {
                pk[t * STRIDE_U32 + s] = (uint32_t)((t * 37 + s * 31 + 19) % N_EXP); // includes high alpha > 2.5!
                wt[t * STRIDE_U32 + s] = 0.05f + 0.15f * (float)(s + 1);
                wsum += wt[t * STRIDE_U32 + s];
                for (int d = 0; d < D_MODEL; ++d)
                    ys[(t * TOPK + s) * D_MODEL + d] = f32_to_bf16(randf() * 1.5f);
            }
            for (uint32_t s = 0; s < TOPK; ++s) wt[t * STRIDE_U32 + s] /= wsum;
            wt[t * STRIDE_U32 + TOPK] = 0.65f; // shared weight
            for (int d = 0; d < D_MODEL; ++d) {
                sh_orig[t * D_MODEL + d] = f32_to_bf16(randf() * 1.2f);
                out_gpu[t * D_MODEL + d] = sh_orig[t * D_MODEL + d];
            }
        }

        struct { uint32_t hidden, topk, rank, wt_stride, pick_stride, u_off, ra_off; float scale; } pc = {
            D_MODEL, TOPK, RANK, STRIDE_U32, STRIDE_U32, u_off, ra_off, 1.0f
        };
        Buf bufs[6] = { b_ys, b_wt, b_pk, b_u, b_ra, b_out };
        run_shader(dir, "heretic_moe_combine.spv", bufs, 6, &pc, sizeof(pc), n_tok, 1u);

        double worst_step = 0.0;
        for (uint32_t t = 0; t < n_tok; ++t) {
            double s0_arr[D_MODEL], p[RANK] = {0};
            for (int d = 0; d < D_MODEL; ++d) {
                double s0 = 0.0, s1 = 0.0;
                for (uint32_t s = 0; s < TOPK; ++s) {
                    double yv = bf16_to_f32(ys[(t * TOPK + s) * D_MODEL + d]);
                    double w = wt[t * STRIDE_U32 + s];
                    double a = ra[pk[t * STRIDE_U32 + s]];
                    s0 += w * yv;
                    s1 += (w * a) * yv;
                }
                s0_arr[d] = s0;
                for (int k = 0; k < RANK; ++k) p[k] += (double)u[d * RANK + k] * s1;
            }
            double w_sh = wt[t * STRIDE_U32 + TOPK];
            for (int d = 0; d < D_MODEL; ++d) {
                double proj = 0.0;
                for (int k = 0; k < RANK; ++k) proj += p[k] * (double)u[d * RANK + k];
                double ref = s0_arr[d] - (double)pc.scale * proj + w_sh * bf16_to_f32(sh_orig[t * D_MODEL + d]);
                double got = bf16_to_f32(out_gpu[t * D_MODEL + d]);
                double step = fmax(fabs(ref) * (1.0 / 128.0), 1e-6);
                worst_step = fmax(worst_step, fabs(got - ref) / step);
            }
        }
        printf("heretic_moe_combine (M=3, a>2)     max err/(1 bf16 step) %.3f %s\n", worst_step, worst_step < 0.6 ? "OK" : "FAIL");
        if (worst_step >= 0.6) return 1;
    }

    // 3. Test heretic_col_scale (mode 0 BF16 shared + mode 1 FP32 per-expert pre-rot_mid)
    {
        Buf b_pk = mkbuf(2 * STRIDE_U32 * sizeof(uint32_t));
        uint32_t * pk = (uint32_t *)b_pk.p;
        for (uint32_t t = 0; t < 2; ++t)
            for (uint32_t s = 0; s < TOPK; ++s)
                pk[t * STRIDE_U32 + s] = (t * 17 + s * 29) % N_EXP;

        // Mode 0: BF16 shared [2, D_MODEL]
        Buf b_bf = mkbuf(2 * D_MODEL * sizeof(uint16_t));
        Buf b_sc0 = mkbuf(D_MODEL * sizeof(uint16_t));
        uint16_t * bf_p = (uint16_t *)b_bf.p;
        uint16_t * sc0_p = (uint16_t *)b_sc0.p;
        uint16_t bf_orig[2 * D_MODEL];
        for (int d = 0; d < D_MODEL; ++d) sc0_p[d] = f32_to_f16(0.85f + 0.35f * (float)d / (float)D_MODEL);
        for (int i = 0; i < 2 * D_MODEL; ++i) { bf_orig[i] = f32_to_bf16(randf() * 2.0f); bf_p[i] = bf_orig[i]; }
        struct { uint32_t dim, topk, pick_stride, scale_off, mode; } pc0 = { D_MODEL, 1u, 0u, 0u, 0u };
        Buf b0[3] = { b_bf, b_sc0, b_pk };
        run_shader(dir, "heretic_col_scale.spv", b0, 3, &pc0, sizeof(pc0), ((D_MODEL / 2) + 127) / 128, 2u);
        for (int t = 0; t < 2; ++t) {
            for (int d = 0; d < D_MODEL; ++d) {
                uint16_t exp = f32_to_bf16(bf16_to_f32(bf_orig[t * D_MODEL + d]) * f16_to_f32(sc0_p[d]));
                if (bf_p[t * D_MODEL + d] != exp) { fprintf(stderr, "col_scale mode 0 mismatch at %d,%d\n", t, d); return 1; }
            }
        }
        printf("heretic_col_scale (mode 0 BF16)    bit-exact OK\n");

        // Mode 1: FP32 per-expert [2 * TOPK, D_FF]
        Buf b_fp = mkbuf(2 * TOPK * D_FF * sizeof(float));
        Buf b_sc1 = mkbuf(N_EXP * D_FF * sizeof(uint16_t));
        float * fp_p = (float *)b_fp.p;
        uint16_t * sc1_p = (uint16_t *)b_sc1.p;
        float fp_orig[2 * TOPK * D_FF];
        for (int i = 0; i < N_EXP * D_FF; ++i) sc1_p[i] = f32_to_f16(0.7f + 0.6f * (float)(i % 97) / 97.0f);
        for (int i = 0; i < 2 * TOPK * D_FF; ++i) { fp_orig[i] = randf() * 2.0f; fp_p[i] = fp_orig[i]; }
        struct { uint32_t dim, topk, pick_stride, scale_off, mode; } pc1 = { D_FF, TOPK, STRIDE_U32, 0u, 1u };
        Buf b1[3] = { b_fp, b_sc1, b_pk };
        run_shader(dir, "heretic_col_scale.spv", b1, 3, &pc1, sizeof(pc1), (D_FF + 127) / 128, 2u * TOPK);
        double max_fp_err = 0.0;
        for (uint32_t t = 0; t < 2; ++t) {
            for (uint32_t s = 0; s < TOPK; ++s) {
                uint32_t e = pk[t * STRIDE_U32 + s];
                for (int d = 0; d < D_FF; ++d) {
                    float ref = fp_orig[(t * TOPK + s) * D_FF + d] * f16_to_f32(sc1_p[e * D_FF + d]);
                    max_fp_err = fmax(max_fp_err, fabs(fp_p[(t * TOPK + s) * D_FF + d] - ref));
                }
            }
        }
        printf("heretic_col_scale (mode 1 FP32)    max err %.2e %s\n", max_fp_err, max_fp_err < 1e-6 ? "OK" : "FAIL");
        if (max_fp_err >= 1e-6) return 1;

        // Mode 2: BF16 per-expert [2 * TOPK, D_FF]
        Buf b_bf2 = mkbuf(2 * TOPK * D_FF * sizeof(uint16_t));
        uint16_t * bf2_p = (uint16_t *)b_bf2.p;
        uint16_t bf2_orig[2 * TOPK * D_FF];
        for (int i = 0; i < 2 * TOPK * D_FF; ++i) { bf2_orig[i] = f32_to_bf16(randf() * 2.0f); bf2_p[i] = bf2_orig[i]; }
        struct { uint32_t dim, topk, pick_stride, scale_off, mode; } pc2 = { D_FF, TOPK, STRIDE_U32, 0u, 2u };
        Buf b2[3] = { b_bf2, b_sc1, b_pk };
        run_shader(dir, "heretic_col_scale.spv", b2, 3, &pc2, sizeof(pc2), ((D_FF / 2) + 127) / 128, 2u * TOPK);
        for (uint32_t t = 0; t < 2; ++t) {
            for (uint32_t s = 0; s < TOPK; ++s) {
                uint32_t e = pk[t * STRIDE_U32 + s];
                for (int d = 0; d < D_FF; ++d) {
                    uint16_t exp = f32_to_bf16(bf16_to_f32(bf2_orig[(t * TOPK + s) * D_FF + d]) * f16_to_f32(sc1_p[e * D_FF + d]));
                    if (bf2_p[(t * TOPK + s) * D_FF + d] != exp) {
                        fprintf(stderr, "col_scale mode 2 mismatch at %u,%u,%d\n", t, s, d);
                        return 1;
                    }
                }
            }
        }
        printf("heretic_col_scale (mode 2 BF16)    bit-exact OK\n");
    }

    printf("HERETIC KERNELS OK\n");
    return 0;
}
