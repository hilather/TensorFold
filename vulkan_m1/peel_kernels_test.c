// Host Vulkan GPU verification for TritSpeed per-expert FP16 low-rank peel/residual sidecar shaders:
//   - ts_peel_proj_a.comp           (mode=0 gate+up, mode=1 down; 1-token & 2-token M2 union)
//   - moe_ptq_gate_up_m2_peel.comp  (1-plane & 2-plane ternary + fused FP16 B*Z before SiLU)
//   - moe_ptq_down_m2_peel.comp     (1-plane & 2-plane ternary + fused FP16 B*Z before BF16)
//   - identity when rank=0 (matches plain ternary planes bit-for-bit)
// usage: peel_kernels_test <spv dir>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define D_MODEL 256
#define D_FF    128
#define N_EXP   8
#define TOPK    4
#define RANK    4

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s: %d\n", #x, r_); exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static uint32_t family;
static VkPhysicalDeviceMemoryProperties memp;

typedef struct { VkBuffer b; VkDeviceMemory m; void * p; size_t n; } Buf;

static uint64_t rng_s = 0x517cc1b727220a95ULL;
static float randf(void) {
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    uint32_t v = (uint32_t)((rng_s * 0x2545F4914F6CDD1DULL) >> 40);
    return ((float)v / 16777216.0f) * 2.0f - 1.0f;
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

static float bf16_to_f32(uint16_t h) {
    uint32_t b = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static float silu_f32(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}

// Pack 128 balanced trits in {-1,0,+1} + fp16 scale into 28-byte (7 u32) ts_ptq1_0 block.
static void pack_ptq1_block(const int8_t t[128], uint16_t d_f16, uint8_t out[28]) {
    static const int p3[5] = { 81, 27, 9, 3, 1 };
    for (int m = 0; m < 16; ++m) {
        int q = 0;
        for (int n = 0; n < 5; ++n) q += (t[16 * n + m] + 1) * p3[n];
        out[m] = (uint8_t)((q * 256 + 242) / 243);
    }
    for (int m = 0; m < 8; ++m) {
        int q = 0;
        for (int n = 0; n < 5; ++n) q += (t[80 + 8 * n + m] + 1) * p3[n];
        out[16 + m] = (uint8_t)((q * 256 + 242) / 243);
    }
    for (int m = 0; m < 2; ++m) {
        int q = 0;
        for (int n = 0; n < 4; ++n) q += (t[120 + 2 * n + m] + 1) * p3[n];
        out[24 + m] = (uint8_t)((q * 256 + 242) / 243);
    }
    out[26] = (uint8_t)(d_f16 & 0xffu);
    out[27] = (uint8_t)(d_f16 >> 8);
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

static void freebuf(Buf b) {
    vkUnmapMemory(dev, b.m);
    vkDestroyBuffer(dev, b.b, NULL);
    vkFreeMemory(dev, b.m, NULL);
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

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    uint32_t n_bind;
} Pipe;

static Pipe mkpipe(const char * dir, const char * name, uint32_t n_bind, uint32_t pc_bytes) {
    Pipe r = { .n_bind = n_bind };
    VkDescriptorSetLayoutBinding b[10];
    for (uint32_t i = 0; i < n_bind; ++i) {
        b[i] = (VkDescriptorSetLayoutBinding){
            .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .bindingCount = n_bind, .pBindings = b };
    CK(vkCreateDescriptorSetLayout(dev, &dci, NULL, &r.dsl));
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = pc_bytes };
    VkPipelineLayoutCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                       .setLayoutCount = 1, .pSetLayouts = &r.dsl,
                                       .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    CK(vkCreatePipelineLayout(dev, &pci, NULL, &r.pl));
    size_t sz = 0;
    uint32_t * words = readspv(dir, name, &sz);
    VkShaderModuleCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = words };
    VkShaderModule sm;
    CK(vkCreateShaderModule(dev, &smi, NULL, &sm));
    free(words);
    VkComputePipelineCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = r.pl
    };
    CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &r.pipe));
    vkDestroyShaderModule(dev, sm, NULL);
    return r;
}

static void run_pipe(Pipe p, VkDescriptorPool pool, VkCommandPool cpool,
                     const Buf * bufs, const void * pc, uint32_t pc_bytes,
                     uint32_t gx, uint32_t gy, uint32_t gz) {
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &p.dsl };
    VkDescriptorSet ds;
    CK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo bi[10];
    VkWriteDescriptorSet wr[10];
    for (uint32_t i = 0; i < p.n_bind; ++i) {
        bi[i] = (VkDescriptorBufferInfo){ .buffer = bufs[i].b, .offset = 0, .range = VK_WHOLE_SIZE };
        wr[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]
        };
    }
    vkUpdateDescriptorSets(dev, p.n_bind, wr, 0, NULL);

    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                         .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                     .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    CK(vkBeginCommandBuffer(cb, &bgi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    vkCmdDispatch(cb, gx, gy, gz);
    CK(vkEndCommandBuffer(cb));

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    CK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(dev, cpool, 1, &cb);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <spv dir>\n", argv[0]); return 1; }
    const char * dir = argv[1];

    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst;
    CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0;
    CK(vkEnumeratePhysicalDevices(inst, &nd, NULL));
    if (nd == 0) { fprintf(stderr, "no Vulkan GPU\n"); return 1; }
    VkPhysicalDevice * devs = malloc(nd * sizeof *devs);
    CK(vkEnumeratePhysicalDevices(inst, &nd, devs));
    const char * want = getenv("TS_VK_DEVICE");
    phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nd && !phys; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (want ? strstr(p.deviceName, want) != NULL : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) phys = devs[i];
    }
    if (!phys) phys = devs[0];
    free(devs);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("Vulkan GPU: %s\n", props.deviceName);
    vkGetPhysicalDeviceMemoryProperties(phys, &memp);

    uint32_t nf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nf, NULL);
    VkQueueFamilyProperties * qfp = malloc(nf * sizeof *qfp);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nf, qfp);
    family = UINT32_MAX;
    for (uint32_t i = 0; i < nf; ++i)
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }
    free(qfp);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family,
                                    .queueCount = 1, .pQueuePriorities = &prio };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                             .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                             .pNext = &f11,
                                             .storageBuffer8BitAccess = VK_TRUE,
                                             .shaderInt8 = VK_TRUE };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f12,
                               .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    CK(vkCreateDevice(phys, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 128 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                        .maxSets = 32, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool pool;
    CK(vkCreateDescriptorPool(dev, &dpci, NULL, &pool));
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family };
    VkCommandPool cpool;
    CK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));

    Pipe p_proj = mkpipe(dir, "ts_peel_proj_a.spv", 4, 32);
    Pipe p_gu   = mkpipe(dir, "moe_ptq_gate_up_m2_peel.spv", 8, 32);
    Pipe p_dn   = mkpipe(dir, "moe_ptq_down_m2_peel.spv", 8, 28);

    // Build N_EXP experts (even = 1-plane, odd = 2-plane) with known FP32 dequant + FP16 sidecars (A, B)
    const uint32_t nb_in  = D_MODEL / 128;
    const uint32_t nb_mid = D_FF / 128;
    const uint32_t rec_max_words = (2 * D_FF * nb_in + D_MODEL * nb_mid) * 7 * 2;
    Buf b_w0    = mkbuf((size_t)N_EXP * rec_max_words * 4);
    Buf b_w1    = mkbuf(64);
    Buf b_sinfo = mkbuf(N_EXP * 4);

    float * w_g = calloc((size_t)N_EXP * D_FF * D_MODEL, sizeof(float));
    float * w_u = calloc((size_t)N_EXP * D_FF * D_MODEL, sizeof(float));
    float * w_d = calloc((size_t)N_EXP * D_MODEL * D_FF, sizeof(float));

    uint32_t word_off = 0;
    for (uint32_t e = 0; e < N_EXP; ++e) {
        uint32_t planes = (e & 1u) ? 2u : 1u;
        ((uint32_t *)b_sinfo.p)[e] = word_off | ((planes - 1u) << 30u);
        uint8_t * dst = (uint8_t *)b_w0.p + (size_t)word_off * 4;
        size_t boff = 0;
        // gate rows then up rows then down rows
        for (int which = 0; which < 3; ++which) {
            uint32_t rows = (which < 2) ? D_FF : D_MODEL;
            uint32_t cols = (which < 2) ? D_MODEL : D_FF;
            float * wdst  = (which == 0) ? (w_g + (size_t)e * D_FF * D_MODEL)
                          : (which == 1) ? (w_u + (size_t)e * D_FF * D_MODEL)
                                         : (w_d + (size_t)e * D_MODEL * D_FF);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t b = 0; b < cols / 128; ++b) {
                    for (uint32_t pl = 0; pl < planes; ++pl) {
                        int8_t tr[128];
                        for (int i = 0; i < 128; ++i) {
                            float rv = randf();
                            tr[i] = (rv > 0.33f) ? 1 : (rv < -0.33f ? -1 : 0);
                        }
                        uint16_t df = f32_to_f16((pl == 0 ? 0.08f : 0.025f) * (0.5f + 0.5f * fabsf(randf())));
                        pack_ptq1_block(tr, df, dst + boff);
                        boff += 28;
                        float dv = f16_to_f32(df);
                        for (int i = 0; i < 128; ++i) wdst[(size_t)r * cols + b * 128 + (uint32_t)i] += (float)tr[i] * dv;
                    }
                }
            }
        }
        word_off += (uint32_t)(boff / 4);
    }

    const uint32_t ga_n = N_EXP * RANK * D_MODEL;
    const uint32_t da_n = N_EXP * RANK * D_FF;
    const uint32_t gb_n = N_EXP * D_FF * RANK;
    const uint32_t db_n = N_EXP * D_MODEL * RANK;
    Buf b_pa = mkbuf((size_t)(2 * ga_n + da_n) * 2);
    Buf b_pb = mkbuf((size_t)(2 * gb_n + db_n) * 2);
    uint16_t * pa = (uint16_t *)b_pa.p;
    uint16_t * pb = (uint16_t *)b_pb.p;
    for (uint32_t i = 0; i < 2 * ga_n + da_n; ++i) pa[i] = f32_to_f16(randf() * 0.15f);
    for (uint32_t i = 0; i < 2 * gb_n + db_n; ++i) pb[i] = f32_to_f16(randf() * 0.15f);

    // 2-token M2 union with overlap (expert 0 & 1 shared by both tokens, expert 2 tok0 only, expert 3 tok1 only, etc.)
    const uint32_t n_uniq = 6;
    Buf b_union = mkbuf(n_uniq * 16);
    uint32_t * um = (uint32_t *)b_union.p;
    const uint32_t u_init[6][4] = {
        { 0, 0, 0, 0 }, // 1p expert 0: both tok 0 (slot 0) and tok 1 (slot 0)
        { 1, 1, 1, 1 }, // 2p expert 1: both tok 0 (slot 1) and tok 1 (slot 1)
        { 2, 2, 0xffffffffu, 2 }, // 1p expert 2: tok 0 only (slot 2)
        { 3, 0xffffffffu, 2, 3 }, // 2p expert 3: tok 1 only (slot 2)
        { 4, 3, 0xffffffffu, 4 }, // 1p expert 4: tok 0 only (slot 3)
        { 5, 0xffffffffu, 3, 5 }, // 2p expert 5: tok 1 only (slot 3)
    };
    memcpy(um, u_init, sizeof u_init);

    Buf b_xr = mkbuf(2 * D_MODEL * 4);
    Buf b_h  = mkbuf(2 * TOPK * D_FF * 4);
    Buf b_ys = mkbuf(2 * TOPK * D_MODEL * 2);
    Buf b_pz = mkbuf(16 * 2 * 2 * 64 * 4);
    float * xr = (float *)b_xr.p;
    for (uint32_t i = 0; i < 2 * D_MODEL; ++i) xr[i] = randf() * 0.5f;

    // 1) Run gate_up with peel sidecar (rank = RANK)
    struct { uint32_t n_uniq, topk, k, rank, e_lr, mode, a0_off, a1_off; } pc_a = {
        n_uniq, TOPK, D_MODEL, RANK, N_EXP, 0, 0, ga_n
    };
    Buf ba_gu[4] = { b_xr, b_pa, b_union, b_pz };
    run_pipe(p_proj, pool, cpool, ba_gu, &pc_a, sizeof pc_a, 2 * RANK, n_uniq, 1);

    struct { uint32_t n_uniq, topk, n, k, rank, e_lr, gb_off, ub_off; } pc_gu = {
        n_uniq, TOPK, D_FF, D_MODEL, RANK, N_EXP, 0, gb_n
    };
    Buf b_gu[8] = { b_xr, b_w0, b_w1, b_union, b_sinfo, b_h, b_pb, b_pz };
    run_pipe(p_gu, pool, cpool, b_gu, &pc_gu, sizeof pc_gu, (D_FF + 3) / 4, n_uniq, 1);

    // Verify gate_up against CPU FP64 reference (planes + B*A)
    float * h_got = (float *)b_h.p;
    double gu_num = 0.0, gu_den = 0.0;
    for (uint32_t u = 0; u < n_uniq; ++u) {
        uint32_t eid = u_init[u][3];
        for (int pos = 0; pos < 2; ++pos) {
            uint32_t slot = u_init[u][1 + pos];
            if (slot == 0xffffffffu) continue;
            uint32_t hrow = (uint32_t)pos * TOPK + slot;
            const float * xp = xr + (size_t)pos * D_MODEL;
            double zg[RANK], zu[RANK];
            for (uint32_t j = 0; j < RANK; ++j) {
                double sg = 0.0, su = 0.0;
                for (uint32_t d = 0; d < D_MODEL; ++d) {
                    sg += (double)f16_to_f32(pa[(eid * RANK + j) * D_MODEL + d]) * (double)xp[d];
                    su += (double)f16_to_f32(pa[ga_n + (eid * RANK + j) * D_MODEL + d]) * (double)xp[d];
                }
                zg[j] = sg; zu[j] = su;
            }
            for (uint32_t c = 0; c < D_FF; ++c) {
                double g = 0.0, uv = 0.0;
                for (uint32_t d = 0; d < D_MODEL; ++d) {
                    g  += (double)w_g[((size_t)eid * D_FF + c) * D_MODEL + d] * (double)xp[d];
                    uv += (double)w_u[((size_t)eid * D_FF + c) * D_MODEL + d] * (double)xp[d];
                }
                for (uint32_t j = 0; j < RANK; ++j) {
                    g  += (double)f16_to_f32(pb[(eid * D_FF + c) * RANK + j]) * zg[j];
                    uv += (double)f16_to_f32(pb[gb_n + (eid * D_FF + c) * RANK + j]) * zu[j];
                }
                double ref = (double)(silu_f32((float)g) * (float)uv);
                double diff = (double)h_got[(size_t)hrow * D_FF + c] - ref;
                gu_num += diff * diff;
                gu_den += ref * ref;
            }
        }
    }
    double gu_rel = sqrt(gu_num / (gu_den > 1e-18 ? gu_den : 1e-18));

    // 2) Run down with peel sidecar (rank = RANK) using b_h as mid input
    struct { uint32_t n_uniq, topk, k, rank, e_lr, mode, a0_off, a1_off; } pc_ad = {
        n_uniq, TOPK, D_FF, RANK, N_EXP, 1, 2 * ga_n, 0
    };
    Buf ba_dn[4] = { b_h, b_pa, b_union, b_pz };
    run_pipe(p_proj, pool, cpool, ba_dn, &pc_ad, sizeof pc_ad, RANK, n_uniq, 1);

    struct { uint32_t n_uniq, topk, n, k, rank, e_lr, db_off; } pc_dn = {
        n_uniq, TOPK, D_MODEL, D_FF, RANK, N_EXP, 2 * gb_n
    };
    Buf b_dn[8] = { b_h, b_w0, b_w1, b_union, b_sinfo, b_ys, b_pb, b_pz };
    run_pipe(p_dn, pool, cpool, b_dn, &pc_dn, sizeof pc_dn, (D_MODEL + 7) / 8, n_uniq, 1);

    uint16_t * ys_got = (uint16_t *)b_ys.p;
    double dn_num = 0.0, dn_den = 0.0;
    for (uint32_t u = 0; u < n_uniq; ++u) {
        uint32_t eid = u_init[u][3];
        for (int pos = 0; pos < 2; ++pos) {
            uint32_t slot = u_init[u][1 + pos];
            if (slot == 0xffffffffu) continue;
            uint32_t hrow = (uint32_t)pos * TOPK + slot;
            const float * hp = h_got + (size_t)hrow * D_FF;
            double zd[RANK];
            for (uint32_t j = 0; j < RANK; ++j) {
                double sd = 0.0;
                for (uint32_t ii = 0; ii < D_FF; ++ii)
                    sd += (double)f16_to_f32(pa[2 * ga_n + (eid * RANK + j) * D_FF + ii]) * (double)hp[ii];
                zd[j] = sd;
            }
            for (uint32_t c = 0; c < D_MODEL; ++c) {
                double y = 0.0;
                for (uint32_t ii = 0; ii < D_FF; ++ii)
                    y += (double)w_d[((size_t)eid * D_MODEL + c) * D_FF + ii] * (double)hp[ii];
                for (uint32_t j = 0; j < RANK; ++j)
                    y += (double)f16_to_f32(pb[2 * gb_n + (eid * D_MODEL + c) * RANK + j]) * zd[j];
                double got = (double)bf16_to_f32(ys_got[(size_t)hrow * D_MODEL + c]);
                double diff = got - y;
                dn_num += diff * diff;
                dn_den += y * y;
            }
        }
    }
    double dn_rel = sqrt(dn_num / (dn_den > 1e-18 ? dn_den : 1e-18));

    // 3) Verify rank=0 identity on down (matches plain ternary planes without sidecar)
    pc_dn.rank = 0;
    run_pipe(p_dn, pool, cpool, b_dn, &pc_dn, sizeof pc_dn, (D_MODEL + 7) / 8, n_uniq, 1);
    double id_num = 0.0, id_den = 0.0;
    for (uint32_t u = 0; u < n_uniq; ++u) {
        uint32_t eid = u_init[u][3];
        for (int pos = 0; pos < 2; ++pos) {
            uint32_t slot = u_init[u][1 + pos];
            if (slot == 0xffffffffu) continue;
            uint32_t hrow = (uint32_t)pos * TOPK + slot;
            const float * hp = h_got + (size_t)hrow * D_FF;
            for (uint32_t c = 0; c < D_MODEL; ++c) {
                double y = 0.0;
                for (uint32_t ii = 0; ii < D_FF; ++ii)
                    y += (double)w_d[((size_t)eid * D_MODEL + c) * D_FF + ii] * (double)hp[ii];
                double got = (double)bf16_to_f32(ys_got[(size_t)hrow * D_MODEL + c]);
                double diff = got - y;
                id_num += diff * diff;
                id_den += y * y;
            }
        }
    }
    double id_rel = sqrt(id_num / (id_den > 1e-18 ? id_den : 1e-18));

    printf("peel_kernels_test: gate_up rel_l2=%.3e, down(bf16) rel_l2=%.3e, rank0_id rel_l2=%.3e\n", gu_rel, dn_rel, id_rel);
    // BF16 quantization floor is ~2.2e-3 RMS; FP32 gate_up should be < 1e-4!
    int ok = (gu_rel < 1e-4 && dn_rel < 3.5e-3 && id_rel < 3.5e-3);

    free(w_g); free(w_u); free(w_d);
    freebuf(b_w0); freebuf(b_w1); freebuf(b_sinfo); freebuf(b_pa); freebuf(b_pb);
    freebuf(b_union); freebuf(b_xr); freebuf(b_h); freebuf(b_ys); freebuf(b_pz);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return ok ? 0 : 1;
}
