// FG-Lab Phase A (Fixed): Standalone headless Vulkan 1.2 compute runner (no display/WSI).
// Executes Gamescope's EXACT production SPIR-V shaders in exact production pass order.
//
// Production Sampler State Table (mirrored from src/rendervulkan.cpp):
//   Pass 1A (cs_framegen_luma):    slot 0 (history)        = LINEAR (UNORM / srgbView raw bytes)
//   Pass 1A-Pyr (cs_framegen_pyr): slot 0 (luma / luma8)   = LINEAR (RG8_UNORM)
//   Pass 1B (cs_framegen_flow):    slots 0..1 (luma 1/4)   = LINEAR (bilinear luma; shader uses texelFetch for Census)
//                                  slot 2 (prevFlow)       = LINEAR (RGBA16F)
//                                  slots 3..4 (luma 1/8)   = LINEAR (RG8_UNORM)
//                                  slots 5..6 (luma 1/16)  = LINEAR (RG8_UNORM)
//   Pass 2 (cs_framegen[_fp16]):   slots 0..1 (prev/curr)  = LINEAR (UNORM raw bytes)
//                                  slot 2 (flowOut)        = LINEAR (RGBA16F; shader uses texelFetch for Best-of-4)
//
// --dump-intermediates <prefix> writes <prefix>_flow_conf_occl.npy (NumPy v1.0, dtype='<f2' float16, shape=(fH, fW, 4)):
//   ch 0: flow_x (full-resolution pixels), ch 1: flow_y (full-resolution pixels),
//   ch 2: confidence [0.0..1.0],           ch 3: occlusion [0.0..1.0].

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "cs_framegen_luma.h"
#include "cs_framegen_pyramid.h"
#include "cs_framegen_flow.h"
#include "cs_framegen.h"
#include "cs_framegen_fp16.h"
#include "shaders/descriptor_set_constants.h"
#include "fg_params.hpp"
#include "fg_telemetry.hpp"

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "Vulkan error %d at %s:%d (%s)\n", int(_r), __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

struct LumaPush_t {
    uint32_t u_lumaWidth, u_lumaHeight, u_fullWidth, u_fullHeight;
    FgTunableParams_t u_p;
};

struct FlowPush_t {
    uint32_t u_flowWidth, u_flowHeight, u_fullWidth, u_fullHeight;
    float    u_sceneCutThresh, u_flowScale;
    uint32_t u_flowDiv, u_hasPrevFlow;
    FgTunableParams_t u_p;
};

struct WarpPush_t {
    uint32_t u_width, u_height, u_mode;
    float    u_alpha, u_sceneCutThresh, u_flowScale;
    uint32_t u_debugMode;
    float    u_sharpness, u_flowMs, u_warpMs;
    float    u_hudMask[4];
    FgTunableParams_t u_p;
};
static_assert(sizeof(LumaPush_t) <= 256, "LumaPush_t exceeds 256-byte UBO");
static_assert(sizeof(FlowPush_t) <= 256, "FlowPush_t exceeds 256-byte UBO");
static_assert(sizeof(WarpPush_t) <= 256, "WarpPush_t exceeds 256-byte UBO");

struct ImageRes {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
};

struct BufRes {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *mapped = nullptr;
    VkDeviceSize size = 0;
};

static uint32_t findMemType(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags req)
{
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & req) == req)
            return i;
    fprintf(stderr, "No matching Vulkan memory type found\n");
    std::exit(1);
}

static BufRes createBuf(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags memFlags)
{
    BufRes b{};
    b.size = sz;
    VkBufferCreateInfo ci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    ci.size = sz; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = findMemType(phys, req.memoryTypeBits, memFlags);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
    return b;
}

static ImageRes createImg(VkDevice dev, VkPhysicalDevice phys, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageType type = VK_IMAGE_TYPE_2D)
{
    ImageRes r{};
    r.w = w; r.h = h; r.fmt = fmt;
    VkImageCreateInfo ci{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ci.imageType = type; ci.format = fmt;
    ci.extent = { w, (type == VK_IMAGE_TYPE_1D) ? 1u : h, 1u };
    ci.mipLevels = 1; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.usage = usage; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev, &ci, nullptr, &r.image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev, r.image, &req);
    VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = findMemType(phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &r.mem));
    VK_CHECK(vkBindImageMemory(dev, r.image, r.mem, 0));
    VkImageViewCreateInfo vi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vi.image = r.image;
    vi.viewType = (type == VK_IMAGE_TYPE_1D) ? VK_IMAGE_VIEW_TYPE_1D : (type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D);
    vi.format = fmt;
    vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    VK_CHECK(vkCreateImageView(dev, &vi, nullptr, &r.view));
    return r;
}

static void barrierImg(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL, VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS)
{
    VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    b.oldLayout = oldL; b.newLayout = newL;
    b.srcAccessMask = srcA; b.dstAccessMask = dstA;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static VkPipeline makeComputePipeline(VkDevice dev, VkPipelineLayout layout, const uint32_t *spirv, size_t bytes)
{
    VkShaderModuleCreateInfo smci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = bytes; smci.pCode = spirv;
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &mod));
    VkComputePipelineCreateInfo pci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pci.layout = layout;
    pci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));
    vkDestroyShaderModule(dev, mod, nullptr);
    return pipe;
}

static void writeNpyFloat16RGBA(const std::string &path, uint32_t h, uint32_t w, const void *rgba16fData, size_t dataBytes)
{
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "Failed to write %s\n", path.c_str()); return; }
    std::string dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (" + std::to_string(h) + ", " + std::to_string(w) + ", 4), }";
    while ((10 + dict.size() + 1) % 64 != 0) dict.push_back(' ');
    dict.push_back('\n');
    uint16_t hlen = uint16_t(dict.size());
    const uint8_t magic[8] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
    fwrite(magic, 1, 8, f);
    fwrite(&hlen, 2, 1, f);
    fwrite(dict.data(), 1, dict.size(), f);
    fwrite(rgba16fData, 1, dataBytes, f);
    fclose(f);
}

static uint32_t divUp(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

int main(int argc, char **argv)
{
    std::vector<std::string> frames;
    const char *prevPath = nullptr, *currPath = nullptr, *outPath = nullptr;
    const char *outDir = nullptr, *dumpPrefix = nullptr, *paramsPath = nullptr;
    FgTunableParams_t fgParams{};
    float alpha = 0.5f, sceneCut = 0.18f, flowScale = 1.0f, sharpness = 0.0f;
    bool cliSceneCut = false, cliFlowScale = false, cliSharpness = false;
    uint32_t mode = 3u, flowDiv = 4u, debugMode = 0u;
    int warmup = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--prev") == 0 && i + 1 < argc) prevPath = argv[++i];
        else if (strcmp(argv[i], "--curr") == 0 && i + 1 < argc) currPath = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outPath = argv[++i];
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) outDir = argv[++i];
        else if (strcmp(argv[i], "--dump-intermediates") == 0 && i + 1 < argc) dumpPrefix = argv[++i];
        else if (strcmp(argv[i], "--frame-gen-params") == 0 && i + 1 < argc) paramsPath = argv[++i];
        else if (strcmp(argv[i], "--frames") == 0) {
            while (i + 1 < argc && argv[i + 1][0] != '-') frames.emplace_back(argv[++i]);
        }
        else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) alpha = std::strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = uint32_t(std::atoi(argv[++i]));
        else if (strcmp(argv[i], "--flow-div") == 0 && i + 1 < argc) flowDiv = (std::atoi(argv[++i]) >= 4) ? 4u : 2u;
        else if (strcmp(argv[i], "--scene-cut") == 0 && i + 1 < argc) { sceneCut = std::strtof(argv[++i], nullptr); cliSceneCut = true; }
        else if (strcmp(argv[i], "--flow-scale") == 0 && i + 1 < argc) { flowScale = std::strtof(argv[++i], nullptr); cliFlowScale = true; }
        else if (strcmp(argv[i], "--sharpness") == 0 && i + 1 < argc) { sharpness = std::strtof(argv[++i], nullptr); cliSharpness = true; }
        else if (strcmp(argv[i], "--debug") == 0 && i + 1 < argc) debugMode = uint32_t(std::atoi(argv[++i]));
        else if (strcmp(argv[i], "--debug-param-echo") == 0) debugMode = 5u;
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    // Precedence rule: built-in defaults < --frame-gen-params < explicit CLI flags
    if (paramsPath) {
        std::string err;
        if (!LoadFgParamsFromJsonFile(paramsPath, fgParams, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    }
    if (cliSceneCut)  fgParams.scene_cut_thresh = sceneCut;
    if (cliFlowScale) fgParams.flow_scale = flowScale;
    if (cliSharpness) fgParams.sharpness = sharpness;
    sceneCut = fgParams.scene_cut_thresh;
    flowScale = fgParams.flow_scale;
    sharpness = fgParams.sharpness;
    if (frames.empty() && prevPath && currPath) {
        frames.emplace_back(prevPath);
        frames.emplace_back(currPath);
    }
    if (frames.size() < 2 || (!outPath && !outDir)) {
        fprintf(stderr, "Usage: %s --prev p.png --curr c.png --out o.png | --frames f0.png f1.png ... --out-dir dir [--dump-intermediates prefix]\n", argv[0]);
        return 2;
    }

    int w0 = 0, h0 = 0, c0 = 0;
    uint8_t *firstPx = stbi_load(frames[0].c_str(), &w0, &h0, &c0, 4);
    if (!firstPx) { fprintf(stderr, "Failed to load %s\n", frames[0].c_str()); return 1; }
    const uint32_t W = uint32_t(w0), H = uint32_t(h0);
    const uint32_t fW = std::max(1u, divUp(W, flowDiv)), fH = std::max(1u, divUp(H, flowDiv));
    const uint32_t l8W = std::max(1u, divUp(fW, 2u)), l8H = std::max(1u, divUp(fH, 2u));
    const uint32_t l16W = std::max(1u, divUp(l8W, 2u)), l16H = std::max(1u, divUp(l8H, 2u));

    VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "fg_headless_runner", 1, nullptr, 0, VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &appInfo };
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t devCount = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &devCount, nullptr));
    std::vector<VkPhysicalDevice> devs(devCount);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &devCount, devs.data()));
    VkPhysicalDevice phys = devs[0];
    VkPhysicalDeviceProperties devProps{};
    vkGetPhysicalDeviceProperties(phys, &devProps);

    VkPhysicalDeviceVulkan12Features feat12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceFeatures2 feat2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &feat12 };
    vkGetPhysicalDeviceFeatures2(phys, &feat2);
    const bool bFp16 = feat12.shaderFloat16 && feat2.features.shaderInt16;

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qProps(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qProps.data());
    uint32_t qFam = 0;
    for (uint32_t i = 0; i < qCount; i++)
        if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qFam = i; break; }

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qFam, 1, &qPrio };
    VkPhysicalDeviceVulkan12Features en12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    en12.shaderFloat16 = bFp16; en12.scalarBlockLayout = VK_TRUE;
    VkPhysicalDeviceFeatures2 en2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &en12 };
    en2.features.shaderInt16 = bFp16; en2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &en2, 0, 1, &qci };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qFam, 0, &queue);

    VkDescriptorSetLayoutBinding bindings[7]{};
    bindings[0] = { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    bindings[1] = { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    bindings[2] = { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    bindings[3] = { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VKR_SAMPLER_SLOTS, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    bindings[4] = { 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VKR_SAMPLER_SLOTS, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    bindings[5] = { 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VKR_LUT3D_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    bindings[6] = { 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VKR_LUT3D_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo dslci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 7, bindings };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl };
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipeLayout));

    VkPipeline pLuma = makeComputePipeline(dev, pipeLayout, cs_framegen_luma, sizeof(cs_framegen_luma));
    VkPipeline pPyr  = makeComputePipeline(dev, pipeLayout, cs_framegen_pyramid, sizeof(cs_framegen_pyramid));
    VkPipeline pFlow = makeComputePipeline(dev, pipeLayout, cs_framegen_flow, sizeof(cs_framegen_flow));
    VkPipeline pWarp = bFp16
        ? makeComputePipeline(dev, pipeLayout, cs_framegen_fp16, sizeof(cs_framegen_fp16))
        : makeComputePipeline(dev, pipeLayout, cs_framegen, sizeof(cs_framegen));

    const VkImageUsageFlags rwUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ImageRes imgHist[3]   = { createImg(dev, phys, W, H, VK_FORMAT_R8G8B8A8_UNORM, rwUsage), createImg(dev, phys, W, H, VK_FORMAT_R8G8B8A8_UNORM, rwUsage), createImg(dev, phys, W, H, VK_FORMAT_R8G8B8A8_UNORM, rwUsage) };
    ImageRes imgOut       = createImg(dev, phys, W, H, VK_FORMAT_R8G8B8A8_UNORM, rwUsage);
    ImageRes imgLuma[3]   = { createImg(dev, phys, fW, fH, VK_FORMAT_R8G8_UNORM, rwUsage), createImg(dev, phys, fW, fH, VK_FORMAT_R8G8_UNORM, rwUsage), createImg(dev, phys, fW, fH, VK_FORMAT_R8G8_UNORM, rwUsage) };
    ImageRes imgLuma8[3]  = { createImg(dev, phys, l8W, l8H, VK_FORMAT_R8G8_UNORM, rwUsage), createImg(dev, phys, l8W, l8H, VK_FORMAT_R8G8_UNORM, rwUsage), createImg(dev, phys, l8W, l8H, VK_FORMAT_R8G8_UNORM, rwUsage) };
    ImageRes imgLuma16[3] = { createImg(dev, phys, l16W, l16H, VK_FORMAT_R8G8_UNORM, rwUsage), createImg(dev, phys, l16W, l16H, VK_FORMAT_R8G8_UNORM, rwUsage), createImg(dev, phys, l16W, l16H, VK_FORMAT_R8G8_UNORM, rwUsage) };
    ImageRes imgFlow[2]   = { createImg(dev, phys, fW, fH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage), createImg(dev, phys, fW, fH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage) };
    ImageRes imgMeta      = createImg(dev, phys, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    ImageRes dummyZero    = createImg(dev, phys, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    ImageRes dummy1D      = createImg(dev, phys, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_TYPE_1D);
    ImageRes dummy3D      = createImg(dev, phys, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_TYPE_3D);

    const VkDeviceSize frameBytes = VkDeviceSize(W) * H * 4;
    const VkDeviceSize flowBytes  = VkDeviceSize(fW) * fH * 8; // RGBA16F = 8 B/px
    BufRes stgIn   = createBuf(dev, phys, frameBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    BufRes stgOut  = createBuf(dev, phys, frameBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const VkMemoryPropertyFlags rbFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags fbFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    bool bHasCachedCoherent = false;
    for (uint32_t m = 0; m < mp.memoryTypeCount; m++) if ((mp.memoryTypes[m].propertyFlags & rbFlags) == rbFlags) bHasCachedCoherent = true;
    BufRes stgFlow = createBuf(dev, phys, flowBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, bHasCachedCoherent ? rbFlags : fbFlags);
    BufRes stgMeta = createBuf(dev, phys, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, bHasCachedCoherent ? rbFlags : fbFlags);

    constexpr uint32_t kSlots = 5; // luma, pyr8, pyr16, flow, warp (updated per pair)
    BufRes ubos[kSlots];
    for (uint32_t i = 0; i < kSlots; i++)
        ubos[i] = createBuf(dev, phys, 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampLinear = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampLinear));

    VkDescriptorPoolSize poolSizes[3] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSlots },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlots * 2 },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlots * (VKR_SAMPLER_SLOTS * 2 + VKR_LUT3D_COUNT * 2) },
    };
    VkDescriptorPoolCreateInfo dpci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, kSlots, 3, poolSizes };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
    std::vector<VkDescriptorSetLayout> dsls(kSlots, dsl);
    VkDescriptorSetAllocateInfo dsai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, kSlots, dsls.data() };
    VkDescriptorSet dsets[kSlots];
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, dsets));

    auto writeSet = [&](uint32_t idx, VkImageView dstView, const std::vector<VkImageView> &samplers, VkImageView auxView = VK_NULL_HANDLE) {
        VkDescriptorBufferInfo bi{ ubos[idx].buf, 0, 256 };
        VkDescriptorImageInfo dstInfo{ VK_NULL_HANDLE, dstView, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo auxInfo{ VK_NULL_HANDLE, auxView ? auxView : dstView, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo sampInfos[VKR_SAMPLER_SLOTS]{};
        for (uint32_t i = 0; i < VKR_SAMPLER_SLOTS; i++) {
            VkImageView v = (i < samplers.size() && samplers[i] != VK_NULL_HANDLE) ? samplers[i] : dummyZero.view;
            sampInfos[i] = { sampLinear, v, VK_IMAGE_LAYOUT_GENERAL };
        }
        VkDescriptorImageInfo lut1[VKR_LUT3D_COUNT] = { { sampLinear, dummy1D.view, VK_IMAGE_LAYOUT_GENERAL }, { sampLinear, dummy1D.view, VK_IMAGE_LAYOUT_GENERAL } };
        VkDescriptorImageInfo lut3[VKR_LUT3D_COUNT] = { { sampLinear, dummy3D.view, VK_IMAGE_LAYOUT_GENERAL }, { sampLinear, dummy3D.view, VK_IMAGE_LAYOUT_GENERAL } };
        VkWriteDescriptorSet w[7]{};
        w[0] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[idx], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bi, nullptr };
        w[1] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[idx], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dstInfo, nullptr, nullptr };
        w[2] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[idx], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &auxInfo, nullptr, nullptr };
        w[3] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[idx], 3, 0, VKR_SAMPLER_SLOTS, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampInfos, nullptr, nullptr };
        w[4] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[idx], 4, 0, VKR_SAMPLER_SLOTS, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampInfos, nullptr, nullptr };
        w[5] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[idx], 5, 0, VKR_LUT3D_COUNT, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, lut1, nullptr, nullptr };
        w[6] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[idx], 6, 0, VKR_LUT3D_COUNT, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, lut3, nullptr, nullptr };
        vkUpdateDescriptorSets(dev, 7, w, 0, nullptr);
    };

    VkQueryPoolCreateInfo qpci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 5, 0 };
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));

    VkCommandPoolCreateInfo cpci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qFam };
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cpool));
    VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    auto submitCmd = [&]() {
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd };
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    };

    auto memBarrier = [&]() {
        VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    // Phase A Fix #2: Transition and vkCmdClearColorImage ALL intermediate images to 0 before first run!
    {
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkImage allImgs[] = { imgHist[0].image, imgHist[1].image, imgHist[2].image, imgOut.image,
            imgLuma[0].image, imgLuma[1].image, imgLuma[2].image,
            imgLuma8[0].image, imgLuma8[1].image, imgLuma8[2].image,
            imgLuma16[0].image, imgLuma16[1].image, imgLuma16[2].image,
            imgFlow[0].image, imgFlow[1].image, imgMeta.image,
            dummyZero.image, dummy1D.image, dummy3D.image };
        VkClearColorValue zero{{ 0.0f, 0.0f, 0.0f, 0.0f }};
        VkImageSubresourceRange rng{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        for (VkImage im : allImgs) {
            barrierImg(cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            vkCmdClearColorImage(cmd, im, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
            barrierImg(cmd, im, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
        submitCmd();
    }

    LumaPush_t lp0{ fW, fH, W, H, fgParams }, lp8{ l8W, l8H, fW, fH, fgParams }, lp16{ l16W, l16H, l8W, l8H, fgParams };
    std::memcpy(ubos[0].mapped, &lp0, sizeof(lp0));
    std::memcpy(ubos[1].mapped, &lp8, sizeof(lp8));
    std::memcpy(ubos[2].mapped, &lp16, sizeof(lp16));

    // Helper: upload a frame to slot `hIdx` and build its 3-level pyramid (1/4 -> 1/8 -> 1/16)
    auto ingestFrame = [&](uint32_t hIdx, const uint8_t *rgba) -> double {
        std::memcpy(stgIn.mapped, rgba, frameBytes);
        writeSet(0, imgLuma[hIdx].view,   { imgHist[hIdx].view });
        writeSet(1, imgLuma8[hIdx].view,  { imgLuma[hIdx].view });
        writeSet(2, imgLuma16[hIdx].view, { imgLuma8[hIdx].view });

        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferImageCopy reg{ 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, {0,0,0}, { W, H, 1 } };
        vkCmdCopyBufferToImage(cmd, stgIn.buf, imgHist[hIdx].image, VK_IMAGE_LAYOUT_GENERAL, 1, &reg);
        barrierImg(cmd, imgHist[hIdx].image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pLuma);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &dsets[0], 0, nullptr);
        vkCmdDispatch(cmd, divUp(fW, 8), divUp(fH, 8), 1); memBarrier();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pPyr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &dsets[1], 0, nullptr);
        vkCmdDispatch(cmd, divUp(l8W, 8), divUp(l8H, 8), 1); memBarrier();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &dsets[2], 0, nullptr);
        vkCmdDispatch(cmd, divUp(l16W, 8), divUp(l16H, 8), 1); memBarrier();
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        submitCmd();

        uint64_t ts[2]{};
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double(ts[1] - ts[0]) * double(devProps.limits.timestampPeriod) / 1e6;
    };

    // Ingest frame 0 into history[0]
    double prevPyrMs = ingestFrame(0, firstPx);
    stbi_image_free(firstPx);

    uint32_t currHistIdx = 0;
    uint32_t currFlowIdx = 0;
    bool hasPrevFlow = false;

    // Phase A Fix #1: Sequence mode carrying previous pyramid & flow across pairs!
    for (size_t fi = 1; fi < frames.size(); fi++) {
        int fw = 0, fh = 0, fc = 0;
        uint8_t *px = stbi_load(frames[fi].c_str(), &fw, &fh, &fc, 4);
        if (!px || uint32_t(fw) != W || uint32_t(fh) != H) {
            fprintf(stderr, "Frame size mismatch at %s\n", frames[fi].c_str());
            return 1;
        }
        uint32_t prevHistIdx  = currHistIdx;
        uint32_t nextHistIdx  = (currHistIdx + 1u) % 3u;
        uint32_t prev2HistIdx = (currHistIdx + 2u) % 3u;
        double currPyrMs = ingestFrame(nextHistIdx, px);
        stbi_image_free(px);
        currHistIdx = nextHistIdx;

        uint32_t prevFlowIdx = currFlowIdx;
        uint32_t dstFlowIdx  = currFlowIdx ^ 1u;

        FlowPush_t fp{ fW, fH, W, H, sceneCut, flowScale, flowDiv, hasPrevFlow ? 1u : 0u, fgParams };
        WarpPush_t wp{ W, H, mode, alpha, sceneCut, flowScale, debugMode, sharpness, 0.0f, 0.0f, {0,0,0,0}, fgParams };
        std::memcpy(ubos[3].mapped, &fp, sizeof(fp));
        std::memcpy(ubos[4].mapped, &wp, sizeof(wp));

        writeSet(3, imgFlow[dstFlowIdx].view, { imgLuma[prevHistIdx].view, imgLuma[currHistIdx].view, imgFlow[prevFlowIdx].view,
            imgLuma8[prevHistIdx].view, imgLuma8[currHistIdx].view, imgLuma16[prevHistIdx].view, imgLuma16[currHistIdx].view }, imgMeta.view);
        writeSet(4, imgOut.view, { imgHist[prevHistIdx].view, imgHist[currHistIdx].view, imgFlow[dstFlowIdx].view,
            VK_NULL_HANDLE, hasPrevFlow ? imgFlow[prevFlowIdx].view : VK_NULL_HANDLE,
            (fi >= 2 && hasPrevFlow) ? imgHist[prev2HistIdx].view : VK_NULL_HANDLE });

        int runs = (fi == 1 ? warmup : 0) + 1;
        uint64_t ts[3]{};
        for (int r = 0; r < runs; r++) {
            bool isFinal = (r == runs - 1);
            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qpool, 0, 3);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pFlow);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &dsets[3], 0, nullptr);
            vkCmdDispatch(cmd, divUp(fW, 8), divUp(fH, 8), 1); memBarrier();
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &dsets[4], 0, nullptr);
            vkCmdDispatch(cmd, divUp(W, 8), divUp(H, 8), 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 2);

            if (isFinal) {
                barrierImg(cmd, imgOut.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy regOut{ 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, {0,0,0}, { W, H, 1 } };
                vkCmdCopyImageToBuffer(cmd, imgOut.image, VK_IMAGE_LAYOUT_GENERAL, stgOut.buf, 1, &regOut);
                barrierImg(cmd, imgFlow[dstFlowIdx].image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy regFlow{ 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, {0,0,0}, { fW, fH, 1 } };
                vkCmdCopyImageToBuffer(cmd, imgFlow[dstFlowIdx].image, VK_IMAGE_LAYOUT_GENERAL, stgFlow.buf, 1, &regFlow);
                barrierImg(cmd, imgMeta.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy regMeta{ 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, {0,0,0}, { 1, 1, 1 } };
                vkCmdCopyImageToBuffer(cmd, imgMeta.image, VK_IMAGE_LAYOUT_GENERAL, stgMeta.buf, 1, &regMeta);
            }
            submitCmd();
        }
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 3, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        const double ns = double(devProps.limits.timestampPeriod);
        double flowMs = double(ts[1] - ts[0]) * ns / 1e6;
        double warpMs = double(ts[2] - ts[1]) * ns / 1e6;

        currFlowIdx = dstFlowIdx;
        hasPrevFlow = true;

        std::string frameOutPng;
        if (outDir) {
            char buf[512];
            snprintf(buf, sizeof(buf), "%s/out_%04zu.png", outDir, fi - 1);
            frameOutPng = buf;
        } else {
            frameOutPng = outPath;
        }
        stbi_write_png(frameOutPng.c_str(), int(W), int(H), 4, stgOut.mapped, int(W * 4));

        if (dumpPrefix) {
            char npyBuf[512];
            if (frames.size() > 2) snprintf(npyBuf, sizeof(npyBuf), "%s_%04zu_flow_conf_occl.npy", dumpPrefix, fi - 1);
            else snprintf(npyBuf, sizeof(npyBuf), "%s_flow_conf_occl.npy", dumpPrefix);
            writeNpyFloat16RGBA(npyBuf, fH, fW, stgFlow.mapped, size_t(flowBytes));
        }

        const FgFlowFrameStats_t fst = ComputeFgFlowStatsFromRgba16f(
            reinterpret_cast<const uint16_t *>(stgFlow.mapped), fW, fH, 0.25f, fgParams.occl_safe_occl_thresh,
            reinterpret_cast<const uint16_t *>(stgMeta.mapped), bHasCachedCoherent, uint32_t(fi - 1));
        char jsonLine[1536];
        snprintf(jsonLine, sizeof(jsonLine),
            "{\"pair_idx\":%zu,\"device\":\"%s\",\"width\":%u,\"height\":%u,\"alpha\":%.4f,\"mode\":%u,\"flow_div\":%u,\"has_prev_flow\":%s,\"fp16\":%s,\"pass_ms\":{\"luma_pyr\":%.4f,\"flow\":%.4f,\"warp\":%.4f,\"total\":%.4f},\"flow_stats\":{\"scene_cut\":%s,\"scene_cut_from_shader\":%s,\"scene_cut_diff\":%.5f,\"fallback_frac\":%.4f,\"mean_conf\":%.4f,\"flow_mag_p50\":%.3f,\"flow_mag_p95\":%.3f,\"flow_mag_p99\":%.3f,\"flow_sampled_pixels\":%u,\"flow_mag_saturated\":%u,\"flow_nonfinite\":%u,\"stats_cpu_us\":%.2f}}",
            fi - 1, devProps.deviceName, W, H, alpha, mode, flowDiv, (fi > 1) ? "true" : "false", bFp16 ? "true" : "false",
            currPyrMs, flowMs, warpMs, currPyrMs + flowMs + warpMs,
            fst.scene_cut_triggered ? "true" : "false", fst.scene_cut_from_shader ? "true" : "false", fst.scene_cut_diff, fst.fallback_frac, fst.mean_conf, fst.flow_mag_p50, fst.flow_mag_p95, fst.flow_mag_p99, fst.flow_sampled_pixels, fst.flow_mag_saturated, fst.flow_nonfinite, fst.cpu_us);
        printf("%s\n", jsonLine);
        if (outDir) {
            char jpath[512];
            snprintf(jpath, sizeof(jpath), "%s/out_%04zu.json", outDir, fi - 1);
            if (FILE *jf = fopen(jpath, "w")) { fprintf(jf, "%s\n", jsonLine); fclose(jf); }
        }
        (void)prevPyrMs;
    }

    vkDeviceWaitIdle(dev);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
