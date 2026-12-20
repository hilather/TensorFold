// Host Vulkan GPU verification for route_topk.comp and route_topk_mb.comp,
// including TRITSPEED_TOPK_NORM_K (top-6 experts weighted by the top-8 sum).
// usage: route_topk_test <spv dir>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define N_EXP 256
#define LOG_STRIDE 288
#define PICK_STRIDE 64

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
    return ((float)v / 16777216.0f) * 6.0f - 3.0f;
}

static float bf16_cut(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    if ((b & 0x7fffffffu) > 0x7f800000u) return x;
    uint32_t r = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    float out;
    memcpy(&out, &r, 4);
    return out;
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
                       uint32_t gx) {
    size_t n;
    uint32_t * code = readspv(dir, name, &n);
    VkShaderModuleCreateInfo si = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n, .pCode = code };
    VkShaderModule sm;
    CK(vkCreateShaderModule(dev, &si, NULL, &sm));
    VkDescriptorSetLayoutBinding lb[4];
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
    VkDescriptorBufferInfo dbis[4];
    VkWriteDescriptorSet ws[4];
    for (int i = 0; i < nb; ++i) {
        dbis[i] = (VkDescriptorBufferInfo) { .buffer = bufs[i].b, .offset = 0, .range = bufs[i].n };
        ws[i] = (VkWriteDescriptorSet) { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
                                         .dstBinding = (uint32_t)i, .descriptorCount = 1,
                                         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[i] };
    }
    vkUpdateDescriptorSets(dev, (uint32_t)nb, ws, 0, NULL);
    VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family };
    VkCommandPool cp;
    CK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp,
                                         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &cbbi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcn, pc);
    vkCmdDispatch(cb, gx, 1, 1);
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo smi = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CK(vkQueueSubmit(queue, 1, &smi, VK_NULL_HANDLE));
    CK(vkQueueWaitIdle(queue));
    vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    free(code);
}

// Reference matching llama.cpp / tritspeed PR 55 (full softmax probabilities, top-k kept, divided by top-norm_k sum).
static void ref_route_pr55(const float * logs, uint32_t topk, uint32_t norm_k, uint32_t * out_picks, float * out_wts) {
    uint32_t nk = norm_k > topk ? norm_k : topk;
    double max_l = logs[0];
    for (uint32_t i = 1; i < N_EXP; ++i) if (logs[i] > max_l) max_l = logs[i];
    double z = 0.0;
    double probs[N_EXP];
    for (uint32_t i = 0; i < N_EXP; ++i) { probs[i] = exp((double)logs[i] - max_l); z += probs[i]; }
    for (uint32_t i = 0; i < N_EXP; ++i) probs[i] /= z;

    int used[N_EXP] = {0};
    uint32_t idx[16];
    double p_sel[16];
    double p_sum = 0.0;
    for (uint32_t t = 0; t < nk; ++t) {
        double bv = -1.0;
        uint32_t bi = 0;
        for (uint32_t i = 0; i < N_EXP; ++i) {
            if (!used[i] && (logs[i] > (bv < 0.0 ? -1e30 : (double)logs[bi]) ||
                             (bv >= 0.0 && logs[i] == logs[bi] && i < bi))) {
                bv = probs[i];
                bi = i;
            }
        }
        used[bi] = 1;
        p_sum += probs[bi];
        if (t < topk) {
            idx[t] = bi;
            p_sel[t] = probs[bi];
        }
    }
    for (uint32_t t = 0; t < topk; ++t) {
        out_picks[t] = idx[t];
        out_wts[t] = bf16_cut((float)(p_sel[t] / p_sum));
    }
    out_picks[topk] = N_EXP;
    float sh = bf16_cut(logs[N_EXP]);
    out_wts[topk] = bf16_cut(1.0f / (1.0f + expf(-sh)));
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <spv dir>\n", argv[0]); return 2; }
    const char * dir = argv[1];

    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst;
    CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0;
    CK(vkEnumeratePhysicalDevices(inst, &nd, NULL));
    if (nd == 0) { fprintf(stderr, "no vulkan devices\n"); return 1; }
    VkPhysicalDevice * devs = calloc(nd, sizeof *devs);
    CK(vkEnumeratePhysicalDevices(inst, &nd, devs));
    phys = devs[0];
    for (uint32_t i = 0; i < nd; ++i) {
        VkPhysicalDeviceProperties dp;
        vkGetPhysicalDeviceProperties(devs[i], &dp);
        if (dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = devs[i]; break; }
    }
    free(devs);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("device=\"%s\"\n", props.deviceName);
    vkGetPhysicalDeviceMemoryProperties(phys, &memp);
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties * qfs = calloc(nqf, sizeof *qfs);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs);
    family = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; ++i)
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }
    free(qfs);
    if (family == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); return 1; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family,
                                    .queueCount = 1, .pQueuePriorities = &prio };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                             .storageBuffer8BitAccess = VK_TRUE, .shaderInt8 = VK_TRUE };
    VkPhysicalDevice16BitStorageFeatures f16 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                                                 .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f16,
                               .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    CK(vkCreateDevice(phys, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);

    // Prepare 5 tokens of logits (including an exact tie on token 2 to test deterministic tie-break).
    const uint32_t N_TOK = 5;
    Buf b_logs = mkbuf(N_TOK * LOG_STRIDE * sizeof(float));
    Buf b_p8 = mkbuf(N_TOK * PICK_STRIDE * sizeof(uint32_t));
    Buf b_w8 = mkbuf(N_TOK * PICK_STRIDE * sizeof(float));
    Buf b_p6n8 = mkbuf(N_TOK * PICK_STRIDE * sizeof(uint32_t));
    Buf b_w6n8 = mkbuf(N_TOK * PICK_STRIDE * sizeof(float));
    Buf b_p6r = mkbuf(N_TOK * PICK_STRIDE * sizeof(uint32_t));
    Buf b_w6r = mkbuf(N_TOK * PICK_STRIDE * sizeof(float));

    float * logs = (float *)b_logs.p;
    for (uint32_t t = 0; t < N_TOK; ++t) {
        for (uint32_t e = 0; e <= N_EXP; ++e) logs[t * LOG_STRIDE + e] = randf();
    }
    // Exact tie at top of token 2: expert 73 and expert 19 share max logit 4.25 (19 must win before 73).
    logs[2 * LOG_STRIDE + 73] = 4.25f;
    logs[2 * LOG_STRIDE + 19] = 4.25f;

    // 1. Test route_topk.comp (single token 0) for top8, top6+norm8, top6 renorm
    struct { uint32_t experts, topk, norm_k; } pc1;
    Buf s8[3] = { b_logs, b_p8, b_w8 };
    pc1 = (typeof(pc1)){ N_EXP, 8, 0 };
    run_shader(dir, "route_topk.spv", s8, 3, &pc1, sizeof pc1, 1);

    Buf s6n8[3] = { b_logs, b_p6n8, b_w6n8 };
    pc1 = (typeof(pc1)){ N_EXP, 6, 8 };
    run_shader(dir, "route_topk.spv", s6n8, 3, &pc1, sizeof pc1, 1);

    Buf s6r[3] = { b_logs, b_p6r, b_w6r };
    pc1 = (typeof(pc1)){ N_EXP, 6, 0 };
    run_shader(dir, "route_topk.spv", s6r, 3, &pc1, sizeof pc1, 1);

    uint32_t * p8 = (uint32_t *)b_p8.p; float * w8 = (float *)b_w8.p;
    uint32_t * p6n8 = (uint32_t *)b_p6n8.p; float * w6n8 = (float *)b_w6n8.p;
    uint32_t * p6r = (uint32_t *)b_p6r.p; float * w6r = (float *)b_w6r.p;

    uint32_t ref_p[9]; float ref_w[9];
    ref_route_pr55(logs, 6, 8, ref_p, ref_w);
    float sum6n8 = 0.0f, sum6r = 0.0f;
    for (uint32_t i = 0; i < 6; ++i) {
        if (p6n8[i] != p8[i] || p6n8[i] != ref_p[i] || p6r[i] != p8[i]) {
            fprintf(stderr, "route_topk pick mismatch at %u: p8=%u p6n8=%u ref=%u\n", i, p8[i], p6n8[i], ref_p[i]);
            return 1;
        }
        if (w6n8[i] != w8[i]) {
            fprintf(stderr, "route_topk top6/norm8 weight != top8 weight at %u: %.8f vs %.8f\n", i, w6n8[i], w8[i]);
            return 1;
        }
        if (fabsf(w6n8[i] - ref_w[i]) > 1e-6f) {
            fprintf(stderr, "route_topk top6/norm8 vs PR55 ref mismatch at %u: %.8f vs %.8f\n", i, w6n8[i], ref_w[i]);
            return 1;
        }
        sum6n8 += w6n8[i];
        sum6r += w6r[i];
    }
    if (p6n8[6] != N_EXP || w6n8[6] != w8[8] || w6n8[6] != ref_w[6]) {
        fprintf(stderr, "route_topk shared sentinel/weight mismatch\n");
        return 1;
    }
    if (!(sum6n8 < 0.99f && fabsf(sum6r - 1.0f) < 0.02f)) {
        fprintf(stderr, "route_topk unexpected sums: sum6n8=%.4f sum6r=%.4f\n", sum6n8, sum6r);
        return 1;
    }
    printf("route_topk.comp    (top6/norm8 == top8[0..5] bit-exact, sum=%.4f vs renorm %.4f) OK\n", sum6n8, sum6r);

    // 2. Test route_topk_mb.comp (batched tokens 1..4 with tok_off=1, including exact tie on token 2)
    memset(b_p8.p, 0, b_p8.n); memset(b_w8.p, 0, b_w8.n);
    memset(b_p6n8.p, 0, b_p6n8.n); memset(b_w6n8.p, 0, b_w6n8.n);
    memset(b_p6r.p, 0, b_p6r.n); memset(b_w6r.p, 0, b_w6r.n);

    struct { uint32_t experts, topk, log_stride, pick_stride, n_tok, tok_off, norm_k; } pcmb;
    pcmb = (typeof(pcmb)){ N_EXP, 8, LOG_STRIDE, PICK_STRIDE, 4, 1, 0 };
    run_shader(dir, "route_topk_mb.spv", s8, 3, &pcmb, sizeof pcmb, 4);

    pcmb = (typeof(pcmb)){ N_EXP, 6, LOG_STRIDE, PICK_STRIDE, 4, 1, 8 };
    run_shader(dir, "route_topk_mb.spv", s6n8, 3, &pcmb, sizeof pcmb, 4);

    pcmb = (typeof(pcmb)){ N_EXP, 6, LOG_STRIDE, PICK_STRIDE, 4, 1, 0 };
    run_shader(dir, "route_topk_mb.spv", s6r, 3, &pcmb, sizeof pcmb, 4);

    for (uint32_t t = 1; t < N_TOK; ++t) {
        ref_route_pr55(logs + t * LOG_STRIDE, 6, 8, ref_p, ref_w);
        uint32_t pb = t * PICK_STRIDE;
        if (t == 2 && (p6n8[pb + 0] != 19 || p6n8[pb + 1] != 73)) {
            fprintf(stderr, "route_topk_mb tie-break failed: got %u, %u (want 19, 73)\n", p6n8[pb + 0], p6n8[pb + 1]);
            return 1;
        }
        for (uint32_t i = 0; i < 6; ++i) {
            if (p6n8[pb + i] != p8[pb + i] || p6n8[pb + i] != ref_p[i]) {
                fprintf(stderr, "route_topk_mb tok=%u pick mismatch at %u\n", t, i);
                return 1;
            }
            if (w6n8[pb + i] != w8[pb + i] || fabsf(w6n8[pb + i] - ref_w[i]) > 1e-6f) {
                fprintf(stderr, "route_topk_mb tok=%u weight mismatch at %u\n", t, i);
                return 1;
            }
        }
        if (p6n8[pb + 6] != N_EXP || w6n8[pb + 6] != w8[pb + 8] || w6n8[pb + 6] != ref_w[6]) {
            fprintf(stderr, "route_topk_mb tok=%u shared gate mismatch\n", t);
            return 1;
        }
    }
    printf("route_topk_mb.comp (tok_off=1, n=4, tie-break 19<73, top6/norm8 bit-exact) OK\n");
    printf("ROUTE TOPK CHECK OK\n");
    return 0;
}
