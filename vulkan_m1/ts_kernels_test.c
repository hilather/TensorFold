// Host check of the ternary expert kernels (ts_rot, moe_ptq_gate_up, moe_ptq_down) on any desktop Vulkan GPU with
// 32-lane (or wider) subgroups. One MoE layer at Qwen4 sizes (d_model 2048, d_ff 512), with experts mixed between
// one- and two-plane records spread over both weight buffers and one routed expert not resident, is run on the GPU
// and compared with a double-precision reference built from the verbatim decoders in ts_gears_ref.c.
// usage: ts_kernels_test <spv dir>   (TS_VK_DEVICE picks the device by name substring; default: first discrete GPU)
#define main ts_gears_ref_main
#include "ts_gears_ref.c"
#undef main

#include <math.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define D_MODEL 2048
#define D_FF 512
#define N_EXP 6
#define N_SLOTS 5
#define ROT 128

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s: %d\n", #x, r_); exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static uint32_t family;
static VkPhysicalDeviceMemoryProperties memp;

typedef struct { VkBuffer b; VkDeviceMemory m; void * p; size_t n; } Buf;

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
    *n = (size_t) ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t * p = malloc(*n);
    if (fread(p, 1, *n, f) != *n) { fprintf(stderr, "read %s\n", path); exit(1); }
    fclose(f);
    return p;
}

// Run one dispatch of spv `name` with the given buffers bound to 0..nb-1 and push constants.
static double run_reps(const char * dir, const char * name, Buf * bufs, int nb, const void * pc, uint32_t pcn,
                       uint32_t gx, uint32_t gy, int reps);
static void run(const char * dir, const char * name, Buf * bufs, int nb, const void * pc, uint32_t pcn,
                uint32_t gx, uint32_t gy) {
    run_reps(dir, name, bufs, nb, pc, pcn, gx, gy, 1);
}

// Records `reps` dispatches back to back (with a barrier between) and returns the wall time per dispatch in us.
static double run_reps(const char * dir, const char * name, Buf * bufs, int nb, const void * pc, uint32_t pcn,
                       uint32_t gx, uint32_t gy, int reps) {
    size_t n;
    uint32_t * code = readspv(dir, name, &n);
    VkShaderModuleCreateInfo si = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n, .pCode = code };
    VkShaderModule sm;
    CK(vkCreateShaderModule(dev, &si, NULL, &sm));
    VkDescriptorSetLayoutBinding lb[8];
    for (int i = 0; i < nb; ++i)
        lb[i] = (VkDescriptorSetLayoutBinding) { .binding = (uint32_t) i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .bindingCount = (uint32_t) nb, .pBindings = lb };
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
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = (uint32_t) nb };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
                                       .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool pool;
    CK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool,
                                        .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet ds;
    CK(vkAllocateDescriptorSets(dev, &dai, &ds));
    VkDescriptorBufferInfo dbi[8];
    VkWriteDescriptorSet w[8];
    for (int i = 0; i < nb; ++i) {
        dbi[i] = (VkDescriptorBufferInfo) { .buffer = bufs[i].b, .range = VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet) { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
                                        .dstBinding = (uint32_t) i, .descriptorCount = 1,
                                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[i] };
    }
    vkUpdateDescriptorSets(dev, (uint32_t) nb, w, 0, NULL);
    VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family };
    VkCommandPool cp;
    CK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcn, pc);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    for (int r = 0; r < reps; ++r) {
        if (r) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                                    0, NULL, 0, NULL);
        vkCmdDispatch(cb, gx, gy, 1);
    }
    CK(vkEndCommandBuffer(cb));
    struct timespec t0, t1;
    VkSubmitInfo sub = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    clock_gettime(CLOCK_MONOTONIC, &t0);
    CK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
    CK(vkQueueWaitIdle(queue));
    clock_gettime(CLOCK_MONOTONIC, &t1);
    vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDescriptorPool(dev, pool, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    free(code);
    return ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / reps;
}

static void init_vk(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ii = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst;
    CK(vkCreateInstance(&ii, NULL, &inst));
    uint32_t nd = 0;
    CK(vkEnumeratePhysicalDevices(inst, &nd, NULL));
    VkPhysicalDevice devs[16];
    if (nd > 16) nd = 16;
    CK(vkEnumeratePhysicalDevices(inst, &nd, devs));
    const char * want = getenv("TS_VK_DEVICE");
    phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nd && !phys; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (want ? strstr(p.deviceName, want) != NULL : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) phys = devs[i];
    }
    if (!phys) { fprintf(stderr, "no matching Vulkan device\n"); exit(1); }
    VkPhysicalDeviceSubgroupProperties sg = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg };
    vkGetPhysicalDeviceProperties2(phys, &p2);
    fprintf(stderr, "device=\"%s\" subgroup=%u\n", p2.properties.deviceName, sg.subgroupSize);
    if (sg.subgroupSize < 32 || !(sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) {
        fprintf(stderr, "needs 32-lane subgroups with shuffle\n");
        exit(1);
    }
    vkGetPhysicalDeviceMemoryProperties(phys, &memp);
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties qp[16];
    if (nq > 16) nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qp);
    family = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }
    if (family == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); exit(1); }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family,
                                   .queueCount = 1, .pQueuePriorities = &prio };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                             .storageBuffer8BitAccess = VK_TRUE, .shaderInt8 = VK_TRUE };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12,
                                             .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11 };
    f2.features.shaderInt16 = VK_TRUE;
    VkDeviceCreateInfo di = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1,
                              .pQueueCreateInfos = &qi };
    CK(vkCreateDevice(phys, &di, NULL, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);
}

static uint64_t krng = 0x9e3779b97f4a7c15ull;
static uint32_t krnd(void) {
    krng ^= krng << 13; krng ^= krng >> 7; krng ^= krng << 17;
    return (uint32_t) (krng >> 16);
}

static uint16_t f32_to_f16(float x) {
    _Float16 h = (_Float16) x;
    uint16_t r;
    memcpy(&r, &h, 2);
    return r;
}

// A random ts_ptq1_0 block: valid base-3 bytes (< 243, the last two < 81) and a scale in [0.002, 0.02).
// Random plane packed as llama.cpp packs ternary bytes: q = base-3 number of the byte's trits (4-trit bytes
// shifted up one digit, q * 3), stored as ceil(q * 256 / 243), so bytes span the real range 0..255.
// Scales are random in sign and size, with an occasional zero.
static void rand_plane(uint8_t * b) {
    for (int i = 0; i < 26; ++i) {
        uint32_t q = krnd() % (i < 24 ? 243u : 81u);
        if (i >= 24) q *= 3u;
        b[i] = (uint8_t) ((q * 256u + 242u) / 243u);
    }
    float v = 0.002f + 0.018f * (float) (krnd() % 10000) / 10000.0f;
    uint32_t r = krnd() % 16u;
    if (r == 0) v = 0.0f;
    else if (r < 8) v = -v;
    uint16_t d = f32_to_f16(v);
    memcpy(b + 26, &d, 2);
}

// Decode `rows` rows of `k` weights stored as consecutive blocks of `planes` planes.
static void decode_rows(const uint8_t * src, int planes, int rows, int k, float * out) {
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < k / 128; ++b) {
            const uint8_t * blk = src + ((size_t) r * (k / 128) + b) * 28 * planes;
            float * o = out + (size_t) r * k + b * 128;
            if (planes == 1) dequantize_row_ts_ptq1_0((const block_ts_ptq1_0 *) blk, o, 128);
            else dequantize_row_ts_ptq2_0((const block_ts_ptq2_0 *) blk, o, 128);
        }
}

static void rot_ref(const double * in, int len, int n, double * out) {
    for (int b = 0; b < len / n; ++b)
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (int j = 0; j < n; ++j) s += (__builtin_popcount((unsigned) (i & j)) & 1 ? -1.0 : 1.0) * in[b * n + j];
            out[b * n + i] = s / sqrt((double) n);
        }
}

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int fails = 0;
// Largest error relative to the vector's RMS; layout or order mistakes show up as errors near 1.
static void cmp(const char * what, const double * ref, const float * got, int n, double tol) {
    double rms = 0, worst = 0;
    for (int i = 0; i < n; ++i) rms += ref[i] * ref[i];
    rms = sqrt(rms / n) + 1e-30;
    for (int i = 0; i < n; ++i) { double e = fabs(ref[i] - got[i]) / rms; if (e > worst) worst = e; }
    int ok = worst <= tol;
    fails += !ok;
    printf("%-28s max err/rms %.3g (tol %.0g) %s\n", what, worst, tol, ok ? "OK" : "FAIL");
}

static int golden_main(const char * dir, const char * pack_path, const char * golden_path);

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <spv dir> [experts_ts.bin golden.bin]\n", argv[0]); return 2; }
    const char * dir = argv[1];
    init_vk();
    if (argc >= 4) return golden_main(dir, argv[2], argv[3]);

    // Experts 0..5: planes and buffer per expert; expert 4 is not resident.
    const int planes[N_EXP] = { 2, 1, 2, 1, 2, 2 };
    const int in_w1[N_EXP] = { 0, 1, 1, 0, 0, 1 };
    const uint32_t ids[N_SLOTS] = { 3, 0, 4, 5, 1 };
    size_t rec_bytes[N_EXP], off[2] = { 64, 128 }; // non-zero starts so offsets are exercised
    uint32_t rec[N_EXP];
    uint8_t * recs[N_EXP];
    for (int e = 0; e < N_EXP; ++e) {
        size_t gu = (size_t) 2 * D_FF * (D_MODEL / 128) * 28 * planes[e];
        size_t dn = (size_t) D_MODEL * (D_FF / 128) * 28 * planes[e];
        rec_bytes[e] = gu + dn;
        recs[e] = malloc(rec_bytes[e]);
        for (size_t b = 0; b < rec_bytes[e] / 28; ++b) rand_plane(recs[e] + b * 28);
        rec[e] = (uint32_t) (off[in_w1[e]] / 4) | (in_w1[e] ? 0x80000000u : 0u);
        off[in_w1[e]] += rec_bytes[e] + 4096;
    }
    rec[4] = 0xffffffffu;
    Buf w0 = mkbuf(off[0]), w1 = mkbuf(off[1]);
    for (int e = 0; e < N_EXP; ++e) {
        if (e == 4) continue;
        Buf * w = in_w1[e] ? &w1 : &w0;
        memcpy((uint8_t *) w->p + (size_t) (rec[e] & 0x7fffffffu) * 4, recs[e], rec_bytes[e]);
    }

    // Input x in BF16, signs all +1 except a few flipped, to exercise the sign path.
    Buf xb = mkbuf(D_MODEL * 2), sg = mkbuf(D_MODEL), xr = mkbuf(D_MODEL * 4);
    double x[D_MODEL], xs[D_MODEL], xrr[D_MODEL];
    for (int i = 0; i < D_MODEL; ++i) {
        float v = ((float) (krnd() % 20001) - 10000.0f) / 5000.0f;
        uint32_t u;
        memcpy(&u, &v, 4);
        uint16_t h = (uint16_t) (u >> 16);
        ((uint16_t *) xb.p)[i] = h;
        x[i] = bf16_to_f32(h);
    }
    int8_t * signs = sg.p;
    for (int i = 0; i < D_MODEL; ++i) signs[i] = (i % 7 == 3) ? -1 : 1;
    for (int i = 0; i < D_MODEL; ++i) xs[i] = x[i] * signs[i % ROT];
    rot_ref(xs, D_MODEL, ROT, xrr);
    struct { uint32_t len, n; float inv; } rpc = { D_MODEL, ROT, 1.0f / sqrtf((float) ROT) };
    Buf rb[3] = { xb, sg, xr };
    run(dir, "ts_rot_bf16.spv", rb, 3, &rpc, sizeof rpc, D_MODEL / ROT, 1);
    cmp("rot_in (bf16 in)", xrr, xr.p, D_MODEL, 1e-6);

    // Gate/up for every slot, one pipeline per gear over disjoint slot masks.
    Buf idb = mkbuf(sizeof ids), recb = mkbuf(sizeof rec), hb = mkbuf((size_t) N_SLOTS * D_FF * 4);
    memcpy(idb.p, ids, sizeof ids);
    memcpy(recb.p, rec, sizeof rec);
    uint32_t mask1 = 0, mask2 = 0;
    for (int s = 0; s < N_SLOTS; ++s) {
        if (planes[ids[s]] == 1) mask1 |= 1u << s;
        else mask2 |= 1u << s;
    }
    Buf gb[6] = { xr, w0, w1, idb, recb, hb };
    struct { uint32_t slots, n, k; } gpc;
    gpc = (typeof(gpc)) { N_SLOTS | (mask1 << 8), D_FF, D_MODEL };
    run(dir, "moe_ptq_gate_up_p1.spv", gb, 6, &gpc, sizeof gpc, (D_FF + 1) / 2, N_SLOTS);
    gpc.slots = N_SLOTS | (mask2 << 8);
    run(dir, "moe_ptq_gate_up_p2.spv", gb, 6, &gpc, sizeof gpc, (D_FF + 1) / 2, N_SLOTS);

    // Reference: gate/up from the GPU's rotated x (checked above), so each stage is checked on its own.
    static double h_ref[N_SLOTS * D_FF], hr_ref[N_SLOTS * D_FF], y_ref[N_SLOTS * D_MODEL];
    float * guw = malloc(sizeof(float) * 2 * D_FF * D_MODEL), * dnw = malloc(sizeof(float) * D_MODEL * D_FF);
    const float * xrg = xr.p;
    for (int s = 0; s < N_SLOTS; ++s) {
        int e = (int) ids[s];
        if (e == 4) { for (int c = 0; c < D_FF; ++c) h_ref[s * D_FF + c] = 0; continue; }
        decode_rows(recs[e], planes[e], 2 * D_FF, D_MODEL, guw);
        for (int c = 0; c < D_FF; ++c) {
            double g = 0, u = 0;
            for (int i = 0; i < D_MODEL; ++i) {
                g += (double) guw[(size_t) c * D_MODEL + i] * xrg[i];
                u += (double) guw[(size_t) (D_FF + c) * D_MODEL + i] * xrg[i];
            }
            h_ref[s * D_FF + c] = g / (1.0 + exp(-g)) * u;
        }
    }
    cmp("gate_up silu (mixed gears)", h_ref, hb.p, N_SLOTS * D_FF, 1e-5);

    // Mid rotation per slot (FP32 in), then down.
    Buf sg2 = mkbuf(D_FF), hrb = mkbuf((size_t) N_SLOTS * D_FF * 4);
    for (int i = 0; i < D_FF; ++i) ((int8_t *) sg2.p)[i] = (i % 5 == 1) ? -1 : 1;
    rpc = (typeof(rpc)) { D_FF, ROT, 1.0f / sqrtf((float) ROT) };
    Buf mb[3] = { hb, sg2, hrb };
    run(dir, "ts_rot_f32.spv", mb, 3, &rpc, sizeof rpc, D_FF / ROT, N_SLOTS);
    for (int s = 0; s < N_SLOTS; ++s) {
        double t[D_FF];
        for (int i = 0; i < D_FF; ++i) t[i] = ((float *) hb.p)[s * D_FF + i] * ((int8_t *) sg2.p)[i % ROT];
        rot_ref(t, D_FF, ROT, hr_ref + s * D_FF);
    }
    cmp("rot_mid (fp32 in, per slot)", hr_ref, hrb.p, N_SLOTS * D_FF, 1e-6);

    Buf yb = mkbuf((size_t) N_SLOTS * D_MODEL * 2);
    Buf db[6] = { hrb, w0, w1, idb, recb, yb };
    struct { uint32_t slots, n, k, down_off; } dpc;
    for (int p = 1; p <= 2; ++p) {
        dpc = (typeof(dpc)) { N_SLOTS | ((p == 1 ? mask1 : mask2) << 8), D_MODEL, D_FF,
                              (uint32_t) (2 * D_FF * (D_MODEL / 128) * 7 * p) };
        run(dir, p == 1 ? "moe_ptq_down_p1.spv" : "moe_ptq_down_p2.spv", db, 6, &dpc, sizeof dpc, D_MODEL / 2, N_SLOTS);
    }
    const float * hrg = hrb.p;
    for (int s = 0; s < N_SLOTS; ++s) {
        int e = (int) ids[s];
        if (e == 4) { for (int c = 0; c < D_MODEL; ++c) y_ref[s * D_MODEL + c] = 0; continue; }
        decode_rows(recs[e] + (size_t) 2 * D_FF * (D_MODEL / 128) * 28 * planes[e], planes[e], D_MODEL, D_FF, dnw);
        for (int c = 0; c < D_MODEL; ++c) {
            double y = 0;
            for (int i = 0; i < D_FF; ++i) y += (double) dnw[(size_t) c * D_FF + i] * hrg[s * D_FF + i];
            y_ref[s * D_MODEL + c] = y;
        }
    }
    static float y_got[N_SLOTS * D_MODEL];
    for (int i = 0; i < N_SLOTS * D_MODEL; ++i) y_got[i] = bf16_to_f32(((uint16_t *) yb.p)[i]);
    // BF16 output: each value must be within one BF16 step (2^-7 relative) of the reference, plus a tiny floor.
    double rms = 0, worst = 0;
    for (int i = 0; i < N_SLOTS * D_MODEL; ++i) rms += y_ref[i] * y_ref[i];
    rms = sqrt(rms / (N_SLOTS * D_MODEL));
    for (int i = 0; i < N_SLOTS * D_MODEL; ++i) {
        double e = fabs(y_ref[i] - y_got[i]) / (fabs(y_ref[i]) * 0x1p-7 + rms * 1e-5);
        if (e > worst) worst = e;
    }
    fails += worst > 1.0;
    printf("%-28s max err/(1 bf16 step) %.3g %s\n", "down (mixed gears, bf16 out)", worst, worst <= 1.0 ? "OK" : "FAIL");

    // The non-resident expert must give exact zeros.
    int zero_ok = 1;
    for (int c = 0; c < D_FF; ++c) zero_ok &= ((float *) hb.p)[2 * D_FF + c] == 0.0f;
    for (int c = 0; c < D_MODEL; ++c) zero_ok &= ((uint16_t *) yb.p)[2 * D_MODEL + c] == 0;
    fails += !zero_ok;
    printf("%-28s %s\n", "non-resident expert zeros", zero_ok ? "OK" : "FAIL");

    // Token pair (draft head) kernels: each unique expert of the pair is read once and applied to every position
    // that picked it. topk 4 here; position 0 picks experts 3,0,5,1 and position 1 picks 0,2,5,3.
    {
        enum { TK = 4, NU = 5 };
        const uint32_t ue[NU] = { 3, 0, 5, 1, 2 };
        const uint32_t us0[NU] = { 0, 1, 2, 3, 0xffffffffu };
        const uint32_t us1[NU] = { 3, 0, 2, 0xffffffffu, 1 };
        Buf unb = mkbuf(NU * 16), sib = mkbuf(N_EXP * 4), x2 = mkbuf(2 * D_MODEL * 4), wb2 = mkbuf(off[0] + off[1]);
        size_t off2 = 64;
        for (int u = 0; u < NU; ++u) {
            uint32_t * q = (uint32_t *) unb.p + u * 4;
            q[0] = ue[u]; q[1] = us0[u]; q[2] = us1[u]; q[3] = 0;
        }
        for (int e = 0; e < N_EXP; ++e) {
            if (e == 4) { ((uint32_t *) sib.p)[e] = 0xffffffffu; continue; }
            if (planes[e] == 1 && e == 3) {
                // Exercise W2 (1-plane half-slot pool, bit 29) alongside W0/W1!
                memcpy((uint8_t *) wb2.p + off2, recs[e], rec_bytes[e]);
                ((uint32_t *) sib.p)[e] = (uint32_t) (off2 / 4) | 0x20000000u;
                off2 += rec_bytes[e] + 4096;
            } else {
                ((uint32_t *) sib.p)[e] = (rec[e] & 0x1fffffffu) | (in_w1[e] ? 0x80000000u : 0u) | (planes[e] == 2 ? 0x40000000u : 0u);
            }
        }
        for (int i = 0; i < 2 * D_MODEL; ++i) ((float *) x2.p)[i] = ((float) (krnd() % 20001) - 10000.0f) / 5000.0f;
        Buf h2 = mkbuf((size_t) 2 * TK * D_FF * 4), hr2 = mkbuf((size_t) 2 * TK * D_FF * 4), y2 = mkbuf((size_t) 2 * TK * D_MODEL * 2);
        struct { uint32_t n_uniq, topk, n, k; } ppc = { NU, TK, D_FF, D_MODEL };
        Buf g2[8] = { x2, w0, w1, unb, sib, h2, wb2, w0 };
        run(dir, "moe_ptq_gate_up_m2.spv", g2, 8, &ppc, sizeof ppc, (D_FF + 3) / 4, NU);
        static double h2_ref[2 * TK * D_FF], hr2_ref[2 * TK * D_FF], y2_ref[2 * TK * D_MODEL];
        const float * xg = x2.p;
        for (int u = 0; u < NU; ++u) {
            int e = (int) ue[u];
            decode_rows(recs[e], planes[e], 2 * D_FF, D_MODEL, guw);
            for (int pos = 0; pos < 2; ++pos) {
                uint32_t sl = pos == 0 ? us0[u] : us1[u];
                if (sl == 0xffffffffu) continue;
                int row = pos == 0 ? (int) sl : TK + (int) sl;
                for (int c = 0; c < D_FF; ++c) {
                    double g = 0, v = 0;
                    for (int i = 0; i < D_MODEL; ++i) {
                        g += (double) guw[(size_t) c * D_MODEL + i] * xg[pos * D_MODEL + i];
                        v += (double) guw[(size_t) (D_FF + c) * D_MODEL + i] * xg[pos * D_MODEL + i];
                    }
                    h2_ref[row * D_FF + c] = g / (1.0 + exp(-g)) * v;
                }
            }
        }
        cmp("pair gate_up (mixed gears)", h2_ref, h2.p, 2 * TK * D_FF, 1e-5);
        rpc = (typeof(rpc)) { D_FF, ROT, 1.0f / sqrtf((float) ROT) };
        Buf m2[3] = { h2, sg2, hr2 };
        run(dir, "ts_rot_f32.spv", m2, 3, &rpc, sizeof rpc, D_FF / ROT, 2 * TK);
        for (int r = 0; r < 2 * TK; ++r) {
            double t[D_FF];
            for (int i = 0; i < D_FF; ++i) t[i] = ((float *) h2.p)[r * D_FF + i] * ((int8_t *) sg2.p)[i % ROT];
            rot_ref(t, D_FF, ROT, hr2_ref + r * D_FF);
        }
        cmp("pair rot_mid", hr2_ref, hr2.p, 2 * TK * D_FF, 1e-6);
        ppc = (typeof(ppc)) { NU, TK, D_MODEL, D_FF };
        Buf d2[8] = { hr2, w0, w1, unb, sib, y2, wb2, w0 };
        run(dir, "moe_ptq_down_m2.spv", d2, 8, &ppc, sizeof ppc, (D_MODEL + 7) / 8, NU);
        const float * hg = hr2.p;
        for (int u = 0; u < NU; ++u) {
            int e = (int) ue[u];
            decode_rows(recs[e] + (size_t) 2 * D_FF * (D_MODEL / 128) * 28 * planes[e], planes[e], D_MODEL, D_FF, dnw);
            for (int pos = 0; pos < 2; ++pos) {
                uint32_t sl = pos == 0 ? us0[u] : us1[u];
                if (sl == 0xffffffffu) continue;
                int row = pos == 0 ? (int) sl : TK + (int) sl;
                for (int c = 0; c < D_MODEL; ++c) {
                    double y = 0;
                    for (int i = 0; i < D_FF; ++i) y += (double) dnw[(size_t) c * D_FF + i] * hg[row * D_FF + i];
                    y2_ref[row * D_MODEL + c] = y;
                }
            }
        }
        double r2 = 0, w2 = 0;
        for (int i = 0; i < 2 * TK * D_MODEL; ++i) r2 += y2_ref[i] * y2_ref[i];
        r2 = sqrt(r2 / (2 * TK * D_MODEL));
        for (int i = 0; i < 2 * TK * D_MODEL; ++i) {
            double e = fabs(y2_ref[i] - bf16_to_f32(((uint16_t *) y2.p)[i])) / (fabs(y2_ref[i]) * 0x1p-7 + r2 * 1e-5);
            if (e > w2) w2 = e;
        }
        fails += w2 > 1.0;
        printf("%-28s max err/(1 bf16 step) %.3g %s\n", "pair down (bf16 out)", w2, w2 <= 1.0 ? "OK" : "FAIL");
        const char * bench2 = getenv("TS_BENCH");
        if (bench2 && !fails) {
            int reps = atoi(bench2);
            if (reps < 1) reps = 100;
            ppc = (typeof(ppc)) { NU, TK, D_FF, D_MODEL };
            double t = run_reps(dir, "moe_ptq_gate_up_m2.spv", g2, 8, &ppc, sizeof ppc, (D_FF + 3) / 4, NU, reps);
            printf("bench pair gate_up, %d experts %8.1f us\n", NU, t);
            ppc = (typeof(ppc)) { NU, TK, D_MODEL, D_FF };
            t = run_reps(dir, "moe_ptq_down_m2.spv", d2, 8, &ppc, sizeof ppc, (D_MODEL + 7) / 8, NU, reps);
            printf("bench pair down, %d experts    %8.1f us\n", NU, t);
        }
    }

    // TS_BENCH=<reps>: time each kernel at one decode position (5 slots here; Qwen4 routes 8), and report the
    // weight bytes each dispatch reads, so the speed can be read as GB/s.
    const char * bench = getenv("TS_BENCH");
    if (bench && !fails) {
        int reps = atoi(bench);
        if (reps < 1) reps = 100;
        size_t gu_b[3] = { 0 }, dn_b[3] = { 0 };
        for (int s = 0; s < N_SLOTS; ++s) {
            int e = (int) ids[s];
            if (e == 4) continue;
            gu_b[planes[e]] += (size_t) 2 * D_FF * (D_MODEL / 128) * 28 * planes[e];
            dn_b[planes[e]] += (size_t) D_MODEL * (D_FF / 128) * 28 * planes[e];
        }
        rpc = (typeof(rpc)) { D_MODEL, ROT, 1.0f / sqrtf((float) ROT) };
        double t = run_reps(dir, "ts_rot_bf16.spv", rb, 3, &rpc, sizeof rpc, D_MODEL / ROT, 1, reps);
        printf("bench rot_in            %8.1f us\n", t);
        for (int p = 1; p <= 2; ++p) {
            gpc = (typeof(gpc)) { N_SLOTS | ((p == 1 ? mask1 : mask2) << 8), D_FF, D_MODEL };
            t = run_reps(dir, p == 1 ? "moe_ptq_gate_up_p1.spv" : "moe_ptq_gate_up_p2.spv", gb, 6, &gpc, sizeof gpc,
                         (D_FF + 1) / 2, N_SLOTS, reps);
            printf("bench gate_up %d-plane    %8.1f us  %6.2f MB  %6.1f GB/s\n", p, t, gu_b[p] / 1e6, gu_b[p] / t / 1e3);
        }
        rpc = (typeof(rpc)) { D_FF, ROT, 1.0f / sqrtf((float) ROT) };
        t = run_reps(dir, "ts_rot_f32.spv", mb, 3, &rpc, sizeof rpc, D_FF / ROT, N_SLOTS, reps);
        printf("bench rot_mid           %8.1f us\n", t);
        for (int p = 1; p <= 2; ++p) {
            dpc = (typeof(dpc)) { N_SLOTS | ((p == 1 ? mask1 : mask2) << 8), D_MODEL, D_FF,
                                  (uint32_t) (2 * D_FF * (D_MODEL / 128) * 7 * p) };
            t = run_reps(dir, p == 1 ? "moe_ptq_down_p1.spv" : "moe_ptq_down_p2.spv", db, 6, &dpc, sizeof dpc,
                         D_MODEL / 2, N_SLOTS, reps);
            printf("bench down %d-plane       %8.1f us  %6.2f MB  %6.1f GB/s\n", p, t, dn_b[p] / 1e6, dn_b[p] / t / 1e3);
        }
    }

    printf(fails ? "TS KERNELS FAIL\n" : "TS KERNELS OK\n");
    return fails ? 1 : 0;
}

// Golden mode: run real experts from an experts_ts.bin pack through the kernels and compare each expert's output
// with the exporter's golden values. golden.bin: u32 n_layers, then per layer u32 layer, u32 n_experts,
// f32 x[d_model], then per expert u32 id and f32 y[d_model] (the exporter's float reference of down(rot_mid(h))).
static uint64_t rd64le(const uint8_t * p) { uint64_t v; memcpy(&v, p, 8); return v; }
static uint32_t rd32le(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }

static int golden_main(const char * dir, const char * pack_path, const char * golden_path) {
    FILE * pf = fopen(pack_path, "rb");
    FILE * gf = fopen(golden_path, "rb");
    if (!pf || !gf) { fprintf(stderr, "open failed\n"); return 2; }
    uint8_t h[4096];
    if (fread(h, 1, sizeof h, pf) != sizeof h || memcmp(h, "TFVTSPK1", 8) != 0) { fprintf(stderr, "bad pack\n"); return 2; }
    const uint32_t n_exp = rd32le(h + 16), dm = rd32le(h + 20), dff = rd32le(h + 24);
    const uint64_t index_off = rd64le(h + 32);
    const uint32_t rin = rd32le(h + 164), rmid = rd32le(h + 168);
    const uint64_t rin_off = rd64le(h + 172), rmid_off = rd64le(h + 180);
    if (dm != D_MODEL || dff != D_FF) { fprintf(stderr, "dims %u x %u\n", dm, dff); return 2; }
    printf("pack: %u experts/layer, rot_in %u, rot_mid %u\n", n_exp, rin, rmid);
    // Sign vectors: offset 0 means all +1; otherwise int8 values in the file.
    Buf sg_in = mkbuf(D_MODEL), sg_mid = mkbuf(D_FF);
    int rn = rin ? (int) rin : ROT, rm = rmid ? (int) rmid : ROT;
    for (int i = 0; i < D_MODEL; ++i) ((int8_t *) sg_in.p)[i] = 1;
    for (int i = 0; i < D_FF; ++i) ((int8_t *) sg_mid.p)[i] = 1;
    if (rin_off) { fseek(pf, (long) rin_off, SEEK_SET); if (fread(sg_in.p, 1, rin, pf) != rin) return 2; }
    if (rmid_off) { fseek(pf, (long) rmid_off, SEEK_SET); if (fread(sg_mid.p, 1, rmid, pf) != rmid) return 2; }

    uint32_t nl;
    if (fread(&nl, 4, 1, gf) != 1) return 2;
    const size_t max_rec = (size_t) 2 * D_FF * (D_MODEL / 128) * 56 + (size_t) D_MODEL * (D_FF / 128) * 56;
    int worst_fail = 0;
    for (uint32_t li = 0; li < nl; ++li) {
        uint32_t layer, ne;
        if (fread(&layer, 4, 1, gf) != 1 || fread(&ne, 4, 1, gf) != 1) return 2;
        static float x[D_MODEL];
        if (fread(x, 4, D_MODEL, gf) != D_MODEL) return 2;
        uint32_t ids[64];
        static float yref[64][D_MODEL];
        for (uint32_t e = 0; e < ne; ++e)
            if (fread(&ids[e], 4, 1, gf) != 1 || fread(yref[e], 4, D_MODEL, gf) != D_MODEL) return 2;
        Buf w0 = mkbuf(max_rec * ne + 4096), w1 = mkbuf(4096), w2 = mkbuf(max_rec * ne + 4096);
        Buf unb = mkbuf(ne * 16), sib = mkbuf(ne * 4);
        uint32_t * sinfo = sib.p;
        uint32_t mask2 = 0;
        size_t at0 = 0, at2 = 0;
        for (uint32_t e = 0; e < ne; ++e) {
            uint8_t ent[24];
            fseek(pf, (long) (index_off + ((uint64_t) layer * n_exp + ids[e]) * 24), SEEK_SET);
            if (fread(ent, 1, 24, pf) != 24) return 2;
            uint64_t off = rd64le(ent);
            uint32_t gu = rd32le(ent + 8), dn = rd32le(ent + 12);
            int g_gu = ent[16], g_dn = ent[17];
            if (g_gu != g_dn || (g_gu != 3 && g_gu != 4)) { fprintf(stderr, "expert %u gears %d/%d not handled\n", ids[e], g_gu, g_dn); return 2; }
            fseek(pf, (long) off, SEEK_SET);
            if (g_gu == 3) {
                if (fread((uint8_t *) w2.p + at2, 1, gu + dn, pf) != gu + dn) return 2;
                sinfo[e] = (uint32_t) (at2 / 4) | 0x20000000u;
                at2 += ((gu + dn + 4095) / 4096) * 4096;
            } else {
                if (fread((uint8_t *) w0.p + at0, 1, gu + dn, pf) != gu + dn) return 2;
                sinfo[e] = (uint32_t) (at0 / 4) | 0x40000000u;
                mask2 |= 1u << e;
                at0 += ((gu + dn + 4095) / 4096) * 4096;
            }
            uint32_t * uq = (uint32_t *) unb.p + e * 4;
            uq[0] = e; uq[1] = e; uq[2] = e; uq[3] = 0;
        }
        // Run the real pair kernels (moe_ptq_gate_up_m2 / moe_ptq_down_m2) with both positions!
        Buf xb = mkbuf(2 * D_MODEL * 4), xr = mkbuf(2 * D_MODEL * 4);
        Buf hb = mkbuf((size_t) 2 * ne * D_FF * 4), hrb = mkbuf((size_t) 2 * ne * D_FF * 4);
        Buf yb = mkbuf((size_t) 2 * ne * D_MODEL * 2);
        memcpy(xb.p, x, sizeof x);
        memcpy((float *) xb.p + D_MODEL, x, sizeof x);
        struct { uint32_t len, n; float inv; } rpc = { D_MODEL, (uint32_t) rn, 1.0f / sqrtf((float) rn) };
        Buf rb[3] = { xb, sg_in, xr };
        run(dir, "ts_rot_f32.spv", rb, 3, &rpc, sizeof rpc, D_MODEL / rn, 2);
        struct { uint32_t n_uniq, topk, n, k; } ppc = { ne, ne, D_FF, D_MODEL };
        Buf gb[8] = { xr, w0, w1, unb, sib, hb, w2, w0 };
        run(dir, "moe_ptq_gate_up_m2.spv", gb, 8, &ppc, sizeof ppc, (D_FF + 3) / 4, ne);
        rpc = (typeof(rpc)) { D_FF, (uint32_t) rm, 1.0f / sqrtf((float) rm) };
        Buf mb[3] = { hb, sg_mid, hrb };
        run(dir, "ts_rot_f32.spv", mb, 3, &rpc, sizeof rpc, D_FF / rm, 2 * ne);
        ppc = (typeof(ppc)) { ne, ne, D_MODEL, D_FF };
        Buf db[8] = { hrb, w0, w1, unb, sib, yb, w2, w0 };
        run(dir, "moe_ptq_down_m2.spv", db, 8, &ppc, sizeof ppc, (D_MODEL + 7) / 8, ne);
        for (uint32_t e = 0; e < ne; ++e) {
            double rms = 0, worst = 0;
            for (int i = 0; i < D_MODEL; ++i) rms += (double) yref[e][i] * yref[e][i];
            rms = sqrt(rms / D_MODEL);
            for (int i = 0; i < D_MODEL; ++i) {
                double got = bf16_to_f32(((uint16_t *) yb.p)[e * D_MODEL + i]);
                double err = fabs(got - yref[e][i]) / (fabs(yref[e][i]) * 0x1p-7 + rms * 1e-4);
                if (err > worst) worst = err;
            }
            int ok = worst <= 1.0;
            worst_fail |= !ok;
            printf("layer %2u expert %3u planes %d: max err/(1 bf16 step) %.3f %s\n", layer, ids[e],
                   (mask2 >> e) & 1 ? 2 : 1, worst, ok ? "OK" : "FAIL");
        }
    }
    printf(worst_fail ? "GOLDEN FAIL\n" : "GOLDEN OK\n");
    return worst_fail;
}
