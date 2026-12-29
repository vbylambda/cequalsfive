#pragma once
// Optional GPU backend (gpu=1): Vulkan 1.2 compute with ray queries. The scene, sky, colour and lamp tables
// are made by the same code as for the CPU and copied to the GPU once; only the light transport
// (render.slang) runs there. Vulkan is loaded at run time, so the CPU version needs none of it.
#define VK_NO_PROTOTYPES
#include "vulkan/vulkan_core.h"
#include "shared.h"
#include "spv.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif
namespace gpu {
#define VKF(X)                                                                                               \
  X(vkDestroyInstance)                                                                                       \
  X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2)            \
      X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties)                     \
          X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice) X(vkGetDeviceQueue) X(vkCreateBuffer)    \
              X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(     \
                  vkBindBufferMemory) X(vkMapMemory) X(vkGetBufferDeviceAddress) X(vkCreateCommandPool)      \
                  X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkQueueSubmit) \
                      X(vkQueueWaitIdle) X(vkDeviceWaitIdle) X(vkCreateFence) X(vkWaitForFences)             \
                          X(vkResetFences) X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdPipelineBarrier)     \
                              X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdDispatch)                    \
                                  X(vkCmdDispatchIndirect) X(vkCreateShaderModule) X(vkCreatePipelineLayout) \
                                      X(vkCreateComputePipelines) X(vkCreatePipelineCache) X(                \
                                          vkGetPipelineCacheData) X(vkGetAccelerationStructureBuildSizesKHR) \
                                          X(vkCreateAccelerationStructureKHR)                                \
                                              X(vkCmdBuildAccelerationStructuresKHR)                         \
                                                  X(vkGetAccelerationStructureDeviceAddressKHR)              \
                                                      X(vkCmdWriteAccelerationStructuresPropertiesKHR)       \
                                                          X(vkCmdCopyAccelerationStructureKHR)               \
                                                              X(vkDestroyAccelerationStructureKHR)           \
                                                                  X(vkCreateQueryPool)                       \
                                                                      X(vkCmdResetQueryPool)                 \
                                                                          X(vkCmdWriteTimestamp)             \
                                                                              X(vkGetQueryPoolResults)
#define X(f) static PFN_##f f;
VKF(X)
#undef X
[[noreturn]] static void die(const string &s) {
  fprintf(stderr, "gpu: %s\n", s.c_str());
  exit(1);
}
static void ck(VkResult r, const char *w) {
  if (r == VK_SUCCESS)
    return;
  die(string(w) + " failed with Vulkan error " + to_string((int)r) +
      (r == VK_ERROR_DEVICE_LOST ? " (the driver reset the GPU: try a smaller gpums)"
       : r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY ? " (out of memory)"
                                                                                : ""));
}
static uint32_t arcN = 65536; // light paths per batch with gravity
static VkInstance inst;
static VkPhysicalDevice pd;
static VkDevice dv;
static VkQueue qu;
static uint32_t qf;
static VkPhysicalDeviceMemoryProperties mp;
static VkCommandPool pool;
static VkPipelineLayout pl;
enum {
  GEN,
  PREP,
  TRACE,
  TBODY,
  TSPLIT,
  TSEG,
  TNEAR,
  TSORT,
  MISS,
  GLAZE,
  SOLID,
  INDOOR,
  SHADOW,
  SBODY,
  SSPLIT,
  SSEG,
  SDONE,
  RESOLVE,
  CHANGE,
  PROBE,
  PANE,
  GANIM,
  GRIGID,
  GSANIM,
  GSRIGID,
  GNEAR,
  NP,
  CSTART = TSPLIT,
  CSTEP = TSEG,
  CSUM = SSEG
};
static const char *PNAME[NP] = {
    "camera",        "bookkeeping",  "trace street", "trace rigid",     "split",      "trace animated",
    "nearest",       "sort",         "sky",          "glass",           "surfaces",   "indoor surfaces",
    "shadow street", "shadow rigid", "shadow split", "shadow animated", "shadow sum", "sum",
    "change mask",   "probe",        "window light", "arcs animated",   "arcs rigid", "shadow animated",
    "shadow rigid",  "nearest"};
static VkPipeline P[NP];
static double tick = 1, stageMs[NP];
static uint64_t allocated = 0, asBytes = 0, asPrims = 0;
static double targetMs = 60;
static uint32_t poolN = 1u << 19;
static bool prof = false;
static uint32_t wave = 0;
static bool waveOk = false;
static VkDeviceSize asAlign = 256;
struct Buf {
  VkBuffer b = 0;
  VkDeviceMemory m = 0;
  VkDeviceAddress a = 0;
  void *p = nullptr;
  size_t n = 0;
};
static uint32_t pick(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) {
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if (bits >> i & 1 && (mp.memoryTypes[i].propertyFlags & want) == want &&
        !(mp.memoryTypes[i].propertyFlags &
          (avoid | VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD)))
      return i;
  return ~0u;
}
static Buf mkbuf(size_t n, bool host) {
  Buf B;
  B.n = n;
  VkBufferCreateInfo c{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  c.size = n;
  c.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  ck(vkCreateBuffer(dv, &c, 0, &B.b), "buffer");
  VkMemoryRequirements r;
  vkGetBufferMemoryRequirements(dv, B.b, &r);
  VkMemoryAllocateFlagsInfo f{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  f.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &f};
  ai.allocationSize = r.size;
  const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              HC = VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                              DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  uint32_t t[3] = {host ? pick(r.memoryTypeBits, HV | HC) : pick(r.memoryTypeBits, DL, HV),
                   host ? pick(r.memoryTypeBits, HV) : pick(r.memoryTypeBits, DL),
                   pick(r.memoryTypeBits, host ? HV : 0)};
  VkResult e = VK_ERROR_OUT_OF_DEVICE_MEMORY; // integrated GPUs may have little memory of their own: fall
                                              // back to shared memory
  for (int k = 0; k < 3 && e != VK_SUCCESS; k++)
    if (t[k] != ~0u) {
      ai.memoryTypeIndex = t[k];
      e = vkAllocateMemory(dv, &ai, 0, &B.m);
    }
  ck(e, "memory allocation");
  ck(vkBindBufferMemory(dv, B.b, B.m, 0), "bind");
  if (host)
    ck(vkMapMemory(dv, B.m, 0, VK_WHOLE_SIZE, 0, &B.p), "map");
  VkBufferDeviceAddressInfo ba{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ba.buffer = B.b;
  B.a = vkGetBufferDeviceAddress(dv, &ba);
  allocated += r.size;
  return B;
}
static void freebuf(Buf &b) {
  if (b.b)
    vkDestroyBuffer(dv, b.b, 0);
  if (b.m)
    vkFreeMemory(dv, b.m, 0);
  allocated -= b.n;
  b = Buf();
}
struct Sub {
  Buf *b;
  size_t off;
  VkDeviceAddress a;
};
static vector<Buf *> blocks;
static size_t blockUsed = 0;
static Sub alloc(size_t n) {
  n = (n + 255) & ~size_t(255);
  const size_t BL = 64u << 20;
  if (n > BL / 4) {
    Buf *b = new Buf(mkbuf(n, false));
    return {b, 0, b->a};
  }
  if (blocks.empty() || blockUsed + n > blocks.back()->n) {
    blocks.push_back(new Buf(mkbuf(max(n, BL), false)));
    blockUsed = 0;
  }
  Sub s{blocks.back(), blockUsed, blocks.back()->a + blockUsed};
  blockUsed += n;
  return s;
}
struct Cmd {
  VkCommandBuffer c;
  VkFence f;
  bool busy = false;
};
static Cmd mkcmd() {
  Cmd k;
  VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  a.commandPool = pool;
  a.commandBufferCount = 1;
  ck(vkAllocateCommandBuffers(dv, &a, &k.c), "command buffer");
  VkFenceCreateInfo f{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  ck(vkCreateFence(dv, &f, 0, &k.f), "fence");
  return k;
}
static void begin(Cmd &k) {
  VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  ck(vkBeginCommandBuffer(k.c, &b), "begin");
}
static void submit(Cmd &k) {
  ck(vkEndCommandBuffer(k.c), "end");
  VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  s.commandBufferCount = 1;
  s.pCommandBuffers = &k.c;
  ck(vkQueueSubmit(qu, 1, &s, k.f), "submit");
  k.busy = true;
}
static void wait(Cmd &k) {
  if (!k.busy)
    return;
  ck(vkWaitForFences(dv, 1, &k.f, 1, UINT64_MAX), "wait");
  vkResetFences(dv, 1, &k.f);
  k.busy = false;
}
static void barrier(Cmd &k) {
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(k.c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b,
                       0, 0, 0, 0);
}
static Cmd one;
static Buf stage;
static void upload(Sub s, const void *d, size_t n) {
  const char *p = (const char *)d;
  for (size_t o = 0; o < n;) {
    size_t k = min(n - o, stage.n);
    memcpy(stage.p, p + o, k);
    begin(one);
    VkBufferCopy c{0, s.off + o, k};
    vkCmdCopyBuffer(one.c, stage.b, s.b->b, 1, &c);
    barrier(one);
    submit(one);
    wait(one);
    o += k;
  }
}
template <class T> static VkDeviceAddress put(const vector<T> &v) {
  if (v.empty())
    return 0;
  Sub s = alloc(v.size() * sizeof(T));
  upload(s, v.data(), v.size() * sizeof(T));
  return s.a;
}
// ---- device
// Finds a GPU with ray queries. want >= 0 names one, -1 takes the best and fails if there is none, -2 takes
// the best real one (not a software driver) or returns false.
static bool find(int want) {
  if (pd)
    return true;
  const bool soft = want == -2;
#ifdef _WIN32
  HMODULE L = LoadLibraryA("vulkan-1.dll");
  auto gip = L ? (PFN_vkGetInstanceProcAddr)GetProcAddress(L, "vkGetInstanceProcAddr") : nullptr;
#else
  void *L = dlopen("libvulkan.so.1", RTLD_NOW);
  auto gip = L ? (PFN_vkGetInstanceProcAddr)dlsym(L, "vkGetInstanceProcAddr") : nullptr;
#endif
  if (!gip) {
    if (soft)
      return false;
    die("no Vulkan driver found");
  }
  auto ci = (PFN_vkCreateInstance)gip(nullptr, "vkCreateInstance");
  VkApplicationInfo ap{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ap.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ic.pApplicationInfo = &ap;
  VkResult ir = ci(&ic, 0, &inst);
  if (soft && ir != VK_SUCCESS)
    return false;
  ck(ir, "instance");
#define X(f) f = (PFN_##f)gip(inst, #f);
  VKF(X)
#undef X
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, 0);
  vector<VkPhysicalDevice> ds(n);
  vkEnumeratePhysicalDevices(inst, &n, ds.data());
  int best = -1;
  string names;
  for (uint32_t i = 0; i < n; i++) {
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    vkGetPhysicalDeviceProperties2(ds[i], &p);
    uint32_t m = 0;
    vkEnumerateDeviceExtensionProperties(ds[i], 0, &m, 0);
    vector<VkExtensionProperties> x(m);
    vkEnumerateDeviceExtensionProperties(ds[i], 0, &m, x.data());
    bool rq = false, as = false;
    for (auto &e : x) {
      rq |= !strcmp(e.extensionName, "VK_KHR_ray_query");
      as |= !strcmp(e.extensionName, "VK_KHR_acceleration_structure");
    }
    names += string("\n  ") + to_string(i) + ": " + p.properties.deviceName +
             (rq && as ? "" : " (no ray queries)");
    if (!(rq && as) || p.properties.apiVersion < VK_API_VERSION_1_2)
      continue;
    auto rank = [&](VkPhysicalDevice d) {
      VkPhysicalDeviceProperties2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      vkGetPhysicalDeviceProperties2(d, &q);
      auto t = q.properties.deviceType;
      return t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 3
             : t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                                                           : 1;
    };
    if (soft && rank(ds[i]) < 2)
      continue;
    if (want >= 0 ? (int)i == want : best < 0 || rank(ds[i]) > rank(ds[best]))
      best = i;
  }
  if (best < 0) {
    if (soft)
      return false;
    die("no usable GPU with ray queries. Found:" + (names.empty() ? string(" none") : names));
  }
  pd = ds[best];
  return true;
}
static void open() {
  VkPhysicalDeviceAccelerationStructurePropertiesKHR ap2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
  VkPhysicalDeviceDriverProperties dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &ap2};
  VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dr};
  vkGetPhysicalDeviceProperties2(pd, &p);
  tick = p.properties.limits.timestampPeriod * 1e-6;
  asAlign = max<VkDeviceSize>(256, ap2.minAccelerationStructureScratchOffsetAlignment);
  fprintf(stderr, "gpu: %s, driver %s\n", p.properties.deviceName, dr.driverInfo);
  {
    uint32_t m = 0;
    vkEnumerateDeviceExtensionProperties(pd, 0, &m, 0);
    vector<VkExtensionProperties> x(m);
    vkEnumerateDeviceExtensionProperties(pd, 0, &m, x.data());
    for (auto &e : x)
      waveOk |= !strcmp(e.extensionName, "VK_EXT_subgroup_size_control");
  }
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  uint32_t m = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &m, 0);
  vector<VkQueueFamilyProperties> q(m);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &m, q.data());
  qf = ~0u;
  for (uint32_t i = 0; i < m; i++)
    if (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT && (qf == ~0u || !(q[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)))
      qf = i; // a compute-only queue leaves the desktop responsive
  if (qf == ~0u)
    die("no compute queue");
  float pr = 1;
  VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qc.queueFamilyIndex = qf;
  qc.queueCount = 1;
  qc.pQueuePriorities = &pr;
  VkPhysicalDeviceRayQueryFeaturesKHR rf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR af{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rf};
  VkPhysicalDeviceVulkan12Features v2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &af};
  VkPhysicalDeviceVulkan11Features v1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v2};
  VkPhysicalDeviceFeatures2 ft{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v1};
  vkGetPhysicalDeviceFeatures2(pd, &ft);
  if (!rf.rayQuery || !af.accelerationStructure || !v2.bufferDeviceAddress || !ft.features.shaderInt64)
    die("the driver lacks a needed feature (ray query, device addresses or 64-bit integers)");
  bool ii = v1.variablePointers, ib = v1.variablePointersStorageBuffer, sc = v2.scalarBlockLayout;
  rf.pNext = nullptr;
  af = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rf};
  af.accelerationStructure = 1;
  v2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &af};
  v2.bufferDeviceAddress = 1;
  v2.scalarBlockLayout = sc;
  v1 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v2};
  v1.variablePointers = ii;
  v1.variablePointersStorageBuffer = ib;
  ft = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v1};
  ft.features.shaderInt64 = 1;
  VkPhysicalDeviceSubgroupSizeControlFeaturesEXT wf{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
  if (waveOk) {
    VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &wf};
    vkGetPhysicalDeviceFeatures2(pd, &q);
    waveOk = wf.subgroupSizeControl;
    wf.pNext = nullptr;
    if (waveOk)
      rf.pNext = &wf;
  }
  const char *ex[] = {"VK_KHR_acceleration_structure", "VK_KHR_ray_query", "VK_KHR_deferred_host_operations",
                      "VK_EXT_subgroup_size_control"};
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &ft};
  dc.queueCreateInfoCount = 1;
  dc.pQueueCreateInfos = &qc;
  dc.enabledExtensionCount = waveOk ? 4 : 3;
  dc.ppEnabledExtensionNames = ex;
  ck(vkCreateDevice(pd, &dc, 0, &dv), "device");
  vkGetDeviceQueue(dv, qf, 0, &qu);
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cp.queueFamilyIndex = qf;
  ck(vkCreateCommandPool(dv, &cp, 0, &pool), "command pool");
  one = mkcmd();
  stage = mkbuf(32u << 20, true);
}
static VkPipeline pipe(VkPipelineCache pc, const uint32_t *s, size_t n, const char *) {
  VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  m.codeSize = n;
  m.pCode = s;
  VkShaderModule sm;
  ck(vkCreateShaderModule(dv, &m, 0, &sm), "shader");
  VkComputePipelineCreateInfo c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  c.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  c.stage.module = sm;
  c.stage.pName = "main";
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT ws{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
  ws.requiredSubgroupSize = wave;
  if (wave && waveOk)
    c.stage.pNext = &ws;
  c.layout = pl;
  VkPipeline p;
  ck(vkCreateComputePipelines(dv, pc, 1, &c, 0, &p), "pipeline");
  return p;
}
static void pipelines(bool probe, bool aov, const string &cache) {
  auto T = chrono::steady_clock::now();
  VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GPush)};
  VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  l.pushConstantRangeCount = 1;
  l.pPushConstantRanges = &r;
  ck(vkCreatePipelineLayout(dv, &l, 0, &pl), "layout");
  vector<char> d;
  if (FILE *f = fopen(cache.c_str(), "rb")) {
    char b[65536];
    size_t k;
    while ((k = fread(b, 1, sizeof b, f)) > 0)
      d.insert(d.end(), b, b + k);
    fclose(f);
  }
  VkPipelineCacheCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  pi.initialDataSize = d.size();
  pi.pInitialData = d.data();
  VkPipelineCache pc;
  ck(vkCreatePipelineCache(dv, &pi, 0, &pc), "pipeline cache");
  struct Sh {
    const uint32_t *c;
    size_t n;
  } sh[NP] = {
#define X(e) {SPV_##e, sizeof SPV_##e},
      X(gen) X(prep) X(ptrace) X(pbody) X(psplit) X(pseg) X(pnear) X(psort) X(miss) X(glass) X(solid)
          X(indoor) X(shadow) X(sbody) X(psplit) X(sseg) X(sdone) X(resolve) X(change) X(probe) X(pane)
#undef X
  };
  if (grav) { // light in arcs: other shaders in the same places
#define X(k, e) sh[k] = {SPV_g_##e, sizeof SPV_g_##e};
    X(TRACE, gstart)
    X(TNEAR, gnext) X(TBODY, gtrace) X(TSORT, psort) X(MISS, miss) X(GLAZE, glass) X(SOLID, solid)
        X(SHADOW, gstarts) X(SBODY, gshadow) X(PROBE, probe) X(CSTART, cstart) X(CSTEP, cstep) X(CSUM, csum)
            X(GANIM, ganim) X(GRIGID, grigid) X(GSANIM, gsanim) X(GSRIGID, gsrigid) X(GNEAR, gnear)
#undef X
                PNAME[TRACE] = "path start";
    PNAME[TNEAR] = "queues";
    PNAME[TBODY] = "trace arcs";
    PNAME[SHADOW] = "shadow start";
    PNAME[SBODY] = "shadow arcs";
  }
  vector<thread> th;
  for (int i = 0; i < NP; i++)
    if (i == PROBE ? probe
                   : !probe && (i != CHANGE || aov && !grav) && (i != INDOOR && i != PANE || !grav) &&
                         (grav || i < GANIM) &&
                         (!grav || i != TSPLIT && i != TSEG && i != SSPLIT && i != SSEG || aov) &&
                         (!grav || aov || i != CSTART && i != CSTEP && i != CSUM))
      th.emplace_back([&, i] { P[i] = pipe(pc, sh[i].c, sh[i].n, PNAME[i]); });
  for (auto &t : th)
    t.join();
  size_t n = 0;
  vkGetPipelineCacheData(dv, pc, &n, 0);
  if (n > d.size()) {
    d.resize(n);
    vkGetPipelineCacheData(dv, pc, &n, d.data());
    if (FILE *f = fopen(cache.c_str(), "wb")) {
      fwrite(d.data(), 1, n, f);
      fclose(f);
    }
  }
  fprintf(stderr, "gpu: shaders ready in %.1f s\n",
          chrono::duration<double>(chrono::steady_clock::now() - T).count());
}
// ---- acceleration structures
static Buf scratch, instBuf, roomy; // roomy: trees are built here, then copied to a snug place
static VkAccelerationStructureKHR mkAS(VkAccelerationStructureTypeKHR ty, VkBuffer b, size_t off, size_t n) {
  VkAccelerationStructureCreateInfoKHR c{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  c.buffer = b;
  c.offset = off;
  c.size = n;
  c.type = ty;
  VkAccelerationStructureKHR a;
  ck(vkCreateAccelerationStructureKHR(dv, &c, 0, &a), "acceleration structure");
  return a;
}
static void room(Buf &b, size_t n) {
  if (b.n < n) {
    freebuf(b);
    b = mkbuf(n, false);
  }
}
static VkDeviceAddress buildAS(VkAccelerationStructureTypeKHR ty,
                               const vector<VkAccelerationStructureGeometryKHR> &g,
                               const vector<VkAccelerationStructureBuildRangeInfoKHR> &r) {
  const bool snug = ty == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  VkAccelerationStructureBuildGeometryInfoKHR b{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  b.type = ty;
  b.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
            (snug ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR : 0);
  b.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  b.geometryCount = g.size();
  b.pGeometries = g.data();
  vector<uint32_t> n;
  for (auto &x : r)
    n.push_back(x.primitiveCount);
  VkAccelerationStructureBuildSizesInfoKHR z{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetAccelerationStructureBuildSizesKHR(dv, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b, n.data(),
                                          &z);
  room(scratch, z.buildScratchSize + asAlign);
  VkAccelerationStructureKHR a;
  if (snug) {
    room(roomy, z.accelerationStructureSize);
    a = mkAS(ty, roomy.b, 0, z.accelerationStructureSize);
  } else {
    Sub s = alloc(z.accelerationStructureSize);
    a = mkAS(ty, s.b->b, s.off, z.accelerationStructureSize);
  }
  b.dstAccelerationStructure = a;
  b.scratchData.deviceAddress = (scratch.a + asAlign - 1) / asAlign * asAlign;
  const VkAccelerationStructureBuildRangeInfoKHR *rp = r.data();
  static VkQueryPool qp = 0;
  if (!qp) {
    VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    q.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    q.queryCount = 1;
    ck(vkCreateQueryPool(dv, &q, 0, &qp), "query pool");
  }
  begin(one);
  if (snug)
    vkCmdResetQueryPool(one.c, qp, 0, 1);
  vkCmdBuildAccelerationStructuresKHR(one.c, 1, &b, &rp);
  barrier(one);
  if (snug)
    vkCmdWriteAccelerationStructuresPropertiesKHR(
        one.c, 1, &a, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qp, 0);
  submit(one);
  wait(one);
  if (snug) {
    uint64_t k = 0;
    ck(vkGetQueryPoolResults(dv, qp, 0, 1, 8, &k, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
       "compacted size");
    asBytes += k;
    for (auto &x : n)
      asPrims += x;
    Sub s = alloc(k);
    VkAccelerationStructureKHR c = mkAS(ty, s.b->b, s.off, k);
    begin(one);
    VkCopyAccelerationStructureInfoKHR ci{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
    ci.src = a;
    ci.dst = c;
    ci.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
    vkCmdCopyAccelerationStructureKHR(one.c, &ci);
    barrier(one);
    submit(one);
    wait(one);
    vkDestroyAccelerationStructureKHR(dv, a, 0);
    a = c;
  }
  VkAccelerationStructureDeviceAddressInfoKHR d{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
  d.accelerationStructure = a;
  return vkGetAccelerationStructureDeviceAddressKHR(dv, &d);
}
static VkAccelerationStructureInstanceKHR place(VkDeviceAddress blas, int id = 0, const Mover *m = nullptr) {
  VkAccelerationStructureInstanceKHR i{};
  auto &t = i.transform.matrix;
  t[0][0] = t[1][1] = t[2][2] = 1;
  if (m) {
    t[0][0] = t[1][1] = m->cy;
    t[0][1] = -m->sy;
    t[1][0] = m->sy;
    t[0][3] = m->p.x;
    t[1][3] = m->p.y;
    t[2][3] = m->p.z;
  }
  i.instanceCustomIndex = id;
  i.mask = 0xff;
  i.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
  i.accelerationStructureReference = blas;
  return i;
}
static VkDeviceAddress top(const vector<VkAccelerationStructureInstanceKHR> &v) {
  if (!instBuf.b)
    instBuf = mkbuf(256 * sizeof v[0], true);
  if (v.size() > 256)
    die("too many bodies at rest");
  memcpy(instBuf.p, v.data(), v.size() * sizeof v[0]);
  VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  g.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
  g.geometry.instances.data.deviceAddress = instBuf.a;
  return buildAS(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, {g}, {{(uint32_t)v.size(), 0, 0, 0}});
}
static vector<VkDeviceAddress> rigid; // bottom-level tree of each rigid mesh, 0 for animated ones
static bool special(const Mat &m) {
  return m.type == GLASS || m.tex == T_SPOKES;
}                         // needs a look at the material before a hit counts
static vector<int> newOf; // static mesh: old triangle number -> new
static int CL = 4;
const float PAD = 2e-5f;
static bool oneTree = false;
// gpuwhole=1: a body that moves slowly and little (foliage, people standing) gets one tree over its whole
// cycle instead of one per pose interval.
static bool whole(const Mesh &M, int id) {
  if (M.nT < 2)
    return false;
  for (auto &m : movers)
    if (m.mesh == id && m.slow >= .1)
      return false;
  for (int i = 0; i < M.nV; i += 37)
    for (int k = 0; k < 3; k++) {
      float a = 1e9, b = -1e9;
      for (int t = 0; t < M.nT; t++) {
        float x = M.v[((size_t)t * M.nV + i) * 3 + k];
        a = min(a, x);
        b = max(b, x);
      }
      if (b - a > .25f)
        return false;
    }
  return true;
}
static GMesh addMesh(const Mesh &M, vector<int> *map = nullptr, bool wh = false) {
  GMesh g{};
  g.whole = wh;
  g.nT = M.nT;
  g.nV = M.nV;
  for (int k = 0; k < 3; k++) {
    g.lo[k] = (&M.lo.x)[k];
    g.hi[k] = (&M.hi.x)[k];
  }
  vector<int> o(M.nF);
  vector<uint32_t> cl;
  vector<vector<float>> boxes;
  const int K = M.nT - 1;
  if (K < 1) {
    int a = 0, b = M.nF;
    for (int i = 0; i < M.nF; i++)
      if (special(mats[M.m[i]]))
        o[--b] = i;
      else
        o[a++] = i;
    g.nO = a;
  } else { // group neighbouring triangles, judged at two poses so that a cluster stays together
    vector<float> c((size_t)M.nF * 6);
    for (int i = 0; i < M.nF; i++) {
      o[i] = i;
      for (int q = 0; q < 2; q++)
        for (int k = 0; k < 3; k++) {
          float s = 0;
          for (int j = 0; j < 3; j++)
            s += M.v[((size_t)(q * K / 3) * M.nV + M.f[i * 3 + j]) * 3 + k];
          c[(size_t)i * 6 + q * 3 + k] = s / 3;
        }
    }
    vector<pair<int, int>> st{{0, M.nF}}, leaf;
    while (!st.empty()) {
      auto [a, b] = st.back();
      st.pop_back();
      if (b - a <= CL) {
        leaf.push_back({a, b});
        continue;
      }
      float lo[6], hi[6];
      for (int k = 0; k < 6; k++)
        lo[k] = 1e9, hi[k] = -1e9;
      for (int i = a; i < b; i++)
        for (int k = 0; k < 6; k++) {
          float x = c[(size_t)o[i] * 6 + k];
          lo[k] = min(lo[k], x);
          hi[k] = max(hi[k], x);
        }
      int ax = 0;
      for (int k = 1; k < 6; k++)
        if (hi[k] - lo[k] > hi[ax] - lo[ax])
          ax = k;
      int m = a + max(CL, ((b - a) / 2 + CL / 2) / CL * CL);
      if (m >= b)
        m = a + CL;
      nth_element(o.begin() + a, o.begin() + m, o.begin() + b,
                  [&](int x, int y) { return c[(size_t)x * 6 + ax] < c[(size_t)y * 6 + ax]; });
      st.push_back({m, b});
      st.push_back({a, m});
    }
    for (auto &l : leaf)
      cl.push_back(l.first);
    cl.push_back(M.nF);
    int nC = leaf.size();
    boxes.assign(K, {});
    atomic<int> nx(0);
    auto job = [&] {
      int t;
      while ((t = nx++) < K) {
        auto &B = boxes[t];
        B.resize((size_t)nC * 6);
        const float *v0 = &M.v[(size_t)t * M.nV * 3], *v1 = v0 + (size_t)M.nV * 3;
        for (int i = 0; i < nC; i++) {
          float *q = &B[(size_t)i * 6];
          for (int k = 0; k < 3; k++)
            q[k] = 1e9, q[k + 3] = -1e9;
          for (int j = leaf[i].first; j < leaf[i].second; j++)
            for (int c = 0; c < 3; c++) {
              int a = M.f[o[j] * 3 + c] * 3;
              for (int k = 0; k < 3; k++) {
                float x = v0[a + k], y = v1[a + k];
                q[k] = min(q[k], min(x, y));
                q[k + 3] = max(q[k + 3], max(x, y));
              }
            }
          for (int k = 0; k < 3; k++) {
            q[k] -= PAD;
            q[k + 3] += PAD;
          }
        }
      }
    };
    vector<thread> th;
    for (unsigned i = 0; i < max(1u, thread::hardware_concurrency()); i++)
      th.emplace_back(job);
    for (auto &t : th)
      t.join();
    if (wh) {
      for (int t = 1; t < K; t++)
        for (size_t i = 0; i < boxes[0].size(); i++)
          boxes[0][i] = i % 6 < 3 ? min(boxes[0][i], boxes[t][i]) : max(boxes[0][i], boxes[t][i]);
      boxes.resize(1);
    }
    vector<float> sb;
    for (auto &B : boxes) {
      float q[6] = {1e9, 1e9, 1e9, -1e9, -1e9, -1e9};
      for (size_t i = 0; i < B.size(); i++)
        q[i % 6] = i % 6 < 3 ? min(q[i % 6], B[i]) : max(q[i % 6], B[i]);
      sb.insert(sb.end(), q, q + 6);
    }
    // each interval's box again in NSLAB layers from bottom to top, with the ground plan (x and y range) of
    // what is in each layer: most rays through the box of a walker meet nothing
    for (size_t t = 0; t < boxes.size(); t++) {
      const float z0 = sb[t * 6 + 2], dz = (sb[t * 6 + 5] - z0) / NSLAB;
      vector<float> L(NSLAB * 4);
      for (int i = 0; i < NSLAB * 4; i++)
        L[i] = i % 4 < 2 ? 1e9 : -1e9;
      const auto &B = boxes[t];
      for (size_t i = 0; i < B.size(); i += 6) {
        int a = clamp((int)floor((B[i + 2] - z0) / dz - 1e-3f), 0, NSLAB - 1),
            b = clamp((int)floor((B[i + 5] - z0) / dz + 1e-3f), 0, NSLAB - 1);
        for (int k = a; k <= b; k++) {
          float *q = &L[k * 4];
          q[0] = min(q[0], B[i]);
          q[1] = min(q[1], B[i + 1]);
          q[2] = max(q[2], B[i + 3]);
          q[3] = max(q[3], B[i + 4]);
        }
      }
      sb.insert(sb.end(), L.begin(), L.end());
    }
    g.segBox = put(sb);
  }
  vector<uint32_t> ix((size_t)M.nF * 3), mt(M.nF);
  if (map)
    map->resize(M.nF);
  for (int i = 0; i < M.nF; i++) {
    for (int k = 0; k < 3; k++)
      ix[(size_t)i * 3 + k] = M.f[(size_t)o[i] * 3 + k];
    mt[i] = M.m[o[i]];
    if (map)
      (*map)[o[i]] = i;
  }
  size_t nv = (size_t)M.nT * M.nV * 12;
  Sub v = alloc(nv), n = alloc(nv);
  upload(v, M.v.data(), nv);
  upload(n, M.n.data(), nv);
  g.v = v.a;
  g.n = n.a;
  Sub uv = alloc((size_t)M.nV * 8);
  upload(uv, M.uv.data(), (size_t)M.nV * 8);
  g.uv = uv.a;
  g.idx = put(ix);
  g.mat = put(mt);
  g.clus = put(cl);
  vector<uint64_t> tl;
  if (K < 1) {
    vector<VkAccelerationStructureGeometryKHR> gs;
    vector<VkAccelerationStructureBuildRangeInfoKHR> rs;
    for (int q = 0; q < 2; q++) {
      uint32_t c = q ? M.nF - g.nO : g.nO;
      if (!c)
        continue;
      VkAccelerationStructureGeometryKHR x{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
      x.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      x.flags = q ? VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR : VK_GEOMETRY_OPAQUE_BIT_KHR;
      auto &t = x.geometry.triangles;
      t = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
      t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
      t.vertexData.deviceAddress = g.v;
      t.vertexStride = 12;
      t.maxVertex = M.nV - 1;
      t.indexType = VK_INDEX_TYPE_UINT32;
      t.indexData.deviceAddress = g.idx + (q ? (size_t)g.nO * 12 : 0);
      gs.push_back(x);
      rs.push_back({c, 0, 0, 0});
    }
    rigid.push_back(gs.empty() ? 0 : buildAS(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, gs, rs));
    if (rigid.back())
      tl.push_back(top({place(rigid.back())}));
  } else {
    rigid.push_back(0);
    size_t nb = boxes[0].size() * 4;
    Buf bb = mkbuf(nb, false);
    Sub bs{&bb, 0, bb.a};
    for (auto &B : boxes) {
      upload(bs, B.data(), nb);
      VkAccelerationStructureGeometryKHR x{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
      x.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
      x.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
      x.geometry.aabbs = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR};
      x.geometry.aabbs.data.deviceAddress = bb.a;
      x.geometry.aabbs.stride = 24;
      tl.push_back(top({place(
          buildAS(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, {x}, {{(uint32_t)(nb / 24), 0, 0, 0}}))}));
    }
    freebuf(bb);
  }
  g.tlas = put(tl);
  return g;
}
// ---- scene
static GScene sc;
static Sub scBuf, moBuf, cuBuf;
static vector<uint32_t> goList;
static Buf rb, acc;
static vector<int> brights;
static void f3(float *o, V v) {
  o[0] = v.x;
  o[1] = v.y;
  o[2] = v.z;
}
static void init(bool probe, bool aov, const string &cache, double ms, uint32_t pool, bool pr, int cl, int wv,
                 bool wh, uint32_t ar) {
  oneTree = wh;
  arcN = max(1024u, ar);
  CL = max(1, cl);
  auto T = chrono::steady_clock::now();
  targetMs = ms;
  poolN = pool;
  prof = pr;
  wave = wv;
  open();
  if (!probe) {
    float l[N], o[N];
    for (int i = 0; i < N; i++)
      l[i] = .5f;
    sky(norm(V(.3, .2, .8)), l, o);
  } // makes the sky and cloud tables
  sc = GScene();
  vector<GMat> gm;
  for (auto &m : mats) {
    GMat g{};
    g.type = m.type;
    g.cls = m.cls;
    g.tex = m.tex;
    g.led = m.led;
    Rgb c[2] = {m.c, m.c2};
    float *q[2] = {g.c, g.c2};
    for (int i = 0; i < 2; i++) {
      q[i][0] = c[i].r;
      q[i][1] = c[i].g;
      q[i][2] = c[i].b;
    }
#define F(k) g.k = m.k;
    F(rough)
    F(ior) F(T) F(scale) F(amp) F(emT) F(power) F(exp_) F(ledL) F(ledW) F(sw) F(hub) F(rim) F(trans)
        F(clockOff) F(sss) F(thin) F(sheen) F(flake) F(dirt) F(wavy) F(relief) F(from) F(until) F(wheel)
            F(nsp)
#undef F
                if (m.tex == T_IMG) {
      const Img &I = imgs[m.img];
      vector<uint32_t> t((size_t)I.w * I.h);
      for (size_t i = 0; i < t.size(); i++)
        t[i] = I.d[i * 3] | I.d[i * 3 + 1] << 8 | I.d[i * 3 + 2] << 16;
      g.img = put(t);
      g.imgW = I.w;
      g.imgH = I.h;
    }
    gm.push_back(g);
  }
  sc.mats = put(gm);
  vector<GMesh> gs;
  if (statMesh)
    gs.push_back(addMesh(*statMesh, &newOf));
  else {
    gs.push_back(GMesh{});
    rigid.push_back(0);
  }
  sc.haveStatic = statMesh != nullptr;
  for (size_t i = 0; i < meshes.size(); i++)
    gs.push_back(addMesh(*meshes[i], nullptr, oneTree && whole(*meshes[i], i)));
  sc.meshes = put(gs);
  {
    vector<VkAccelerationStructureInstanceKHR> v;
    if (rigid[0])
      v.push_back(place(rigid[0]));
    vector<uint32_t> go;
    for (size_t i = 0; i < movers.size(); i++) {
      const Mover &m = movers[i];
      if (m.v == 0 && rigid[m.mesh + 1])
        v.push_back(place(rigid[m.mesh + 1], i + 1, &m));
      else
        go.push_back(i);
    }
    sc.street = v.empty() ? 0 : top(v);
    sc.nGo = go.size();
    goList = go;
    go.resize((go.size() / 32 + 2) * 32, 0);
    sc.going = put(go);
    vector<uint32_t> an(go.size() / 32, 0);
    for (int i = 0; i < sc.nGo; i++)
      if (meshes[movers[go[i]].mesh]->nT > 1)
        an[i / 32] |= 1u << i % 32;
    sc.goAnim = put(an);
  } // bodies at rest join the street; the list is padded because some drivers read ahead of the loop
  freebuf(scratch);
  freebuf(roomy);
  vector<float> t;
  for (auto T : {&REF_A, &REF_M, &REF_C})
    t.insert(t.end(), &(*T)[0][0], &(*T)[0][0] + NCLS * MGN);
  for (auto T : {TH_PLANT, GL_T, SSS_L})
    t.insert(t.end(), T, T + MGN);
  sc.cls = put(t);
  if (SK.ready) {
    t.assign((float *)SK.q.data(), (float *)(SK.q.data() + SK.q.size()));
    for (size_t i = 3; i < t.size(); i += 4)
      t[i] = SUN_R[i / 4 % SKL];
    sc.skq = put(t);
    sc.skms = put(SK.ms);
    t.assign((float *)SK.l1.data(), (float *)(SK.l1.data() + SK.l1.size()));
    sc.skl1 = put(t);
  }
  if (SK.cready)
    sc.skcm = put(SK.cm);
  sc.skcn = SK.cn;
  sc.sF = SK.sF;
  sc.sC = SK.sC;
  sc.lF0 = SK.lF0;
  sc.lC0 = SK.lC0;
  sc.noSky = NOSKY;
  sc.cloudAmt = cloudAmt;
  t.assign(&ETB.F[0][0], &ETB.F[0][0] + 512);
  t.insert(t.end(), &ETB.G[0][0], &ETB.G[0][0] + 512);
  t.insert(t.end(), ETB.Fa, ETB.Fa + 16);
  t.insert(t.end(), ETB.Sh, ETB.Sh + 32);
  sc.etab = put(t);
  Glow gl;
  t.assign(gl.amb, gl.amb + GLN);
  for (auto &c : gl.car)
    t.insert(t.end(), c.begin(), c.end());
  sc.glow = put(t);
  const int TN = 8192;
  t.resize(TN);
  for (int i = 0; i < TN; i++) {
    float r, a, b;
    tauAtm(.01 * pow(1e4, i / (TN - 1.)), r, a, b);
    D l = .01 * pow(1e4, i / (TN - 1.));
    t[i] = min(1e4, (r + a + b) / max(.05, sunDir.z) - log(max(1e-30, double(sunTop(l) / bb(l, 5778)))));
  }
  sc.tau = put(t);
  // lamps: the cells of Lamps as a plain grid
  Lamps L;
  vector<int> id;
  if (!L.v.empty()) {
    vector<GLamp> gl2;
    vector<GLampGroup> gg;
    id.assign(statMesh->nF, -1);
    for (auto &l : L.v) {
      GLamp g{};
      f3(g.p, l.p);
      f3(g.a, l.a);
      f3(g.b, l.b);
      f3(g.n, l.n);
      g.cum = l.cum;
      g.grp = l.grp;
      const Mat &m = mats[statMesh->m[l.prim]];
      g.power = m.power;
      g.emT = m.emT;
      id[newOf[l.prim]] = gl2.size();
      gl2.push_back(g);
    }
    int lo[3] = {1 << 30, 1 << 30, 1 << 30}, hi[3] = {-(1 << 30), -(1 << 30), -(1 << 30)};
    struct R {
      int a[3], b[3];
    };
    vector<R> rs;
    for (auto &q : L.g) {
      GLampGroup g{};
      f3(g.c, q.c);
      g.R = q.R;
      for (int k = 0; k < 6; k++)
        g.nn[k] = q.nn[k];
      g.ea = q.e * q.area;
      g.area = q.area;
      g.a = q.a;
      g.b = q.b;
      gg.push_back(g);
      R r;
      Lamps::reach(q, r.a, r.b);
      for (int k = 0; k < 3; k++) {
        lo[k] = min(lo[k], r.a[k]);
        hi[k] = max(hi[k], r.b[k]);
      }
      rs.push_back(r);
    }
    int n[3];
    for (int k = 0; k < 3; k++) {
      n[k] = hi[k] - lo[k] + 1;
      sc.lampLo[k] = lo[k];
      sc.lampN[k] = n[k];
    }
    vector<vector<uint32_t>> ce((size_t)n[0] * n[1] * n[2]);
    for (size_t i = 0; i < rs.size(); i++)
      for (int z = rs[i].a[2]; z <= rs[i].b[2]; z++)
        for (int y = rs[i].a[1]; y <= rs[i].b[1]; y++)
          for (int x = rs[i].a[0]; x <= rs[i].b[0]; x++)
            ce[((size_t)(z - lo[2]) * n[1] + y - lo[1]) * n[0] + x - lo[0]].push_back(i);
    vector<uint32_t> st{0}, li;
    size_t mx = 0, ne = 0;
    for (auto &c : ce) {
      li.insert(li.end(), c.begin(), c.end());
      st.push_back(li.size());
      mx = max(mx, c.size());
      ne += !c.empty();
    }
    fprintf(stderr,
            "gpu: %zu lamp triangles in %zu groups, up to %zu and on average %.0f groups near a point\n",
            gl2.size(), gg.size(), mx, (double)li.size() / max<size_t>(1, ne));
    sc.lamps = put(gl2);
    sc.lampGroups = put(gg);
    sc.lampStart = put(st);
    sc.lampList = put(li);
    sc.lampId = put(id);
  }
  brights.clear();
  for (size_t i = 0; i < movers.size(); i++)
    if (movers[i].bright && movers[i].beta >= .3)
      brights.push_back(i);
  if (brights.size() > 32)
    die("more than 32 fast vehicles");
  vector<uint32_t> br(brights.begin(), brights.end());
  sc.bright = put(br);
  sc.nBright = br.size();
  sc.nMov = movers.size();
  if (grav) {
    sc.nBright = 0;
    sc.gZ0 = Z0;
    sc.gTop = HZ;
    sc.gEye = ZE;
    sc.gTol = GTOL;
    sc.gTol2 = GTOL2;
    sc.gCap = GCAP;
    sc.mTol = MTOL;
    sc.upK = UPK;
    sc.gNoShift = noDopplerG;
    sc.gSky = noDopplerG ? 1 : HZ / Z0;
  }
  moBuf = alloc(max<size_t>(1, movers.size()) * sizeof(GMover));
  sc.movers = moBuf.a;
  cuBuf = alloc(max<size_t>(1, goList.size()) * sizeof(GCull));
  sc.cull = cuBuf.a;
  scBuf = alloc(sizeof(GScene));
  sc.C = C;
  sc.maxDepth = maxDepth;
  sc.clampInd = clampInd;
  sc.whiteY = whiteY;
  sc.aimK = AIMK;
  sc.headW = HW;
  sc.headP = HP;
  sc.rrK = 683 * LK * (LMAX - LMIN) / N / whiteY * RRK;
  f3(sc.sun, sunDir);
  for (int i = 0; i < 9; i++)
    sc.R2S[i] = R2S[i / 3][i % 3];
  double el = chrono::duration<double>(chrono::steady_clock::now() - T).count();
  fprintf(stderr,
          "gpu: scene loaded in %.1f s, %.2f GB (%.2f GB in trees over %.1f million boxes and triangles)\n",
          el, allocated / 1073741824., asBytes / 1073741824., asPrims * 1e-6);
  pipelines(probe, aov, cache);
}
// Frame time w0 = c t. Positions and clocks are worked out here in double precision, relative to that moment.
static void setTime(D w0) {
  vector<GMover> g;
  for (auto &m : movers) {
    GMover q{};
    const Mesh &M = *meshes[m.mesh];
    q.mesh = m.mesh + 1;
    q.px = m.p.x + m.cy * m.beta * w0;
    q.py = m.p.y + m.sy * m.beta * w0;
    q.pz = m.p.z;
    q.cy = m.cy;
    q.sy = m.sy;
    q.beta = m.beta;
    q.gam = m.gam;
    D ta = m.tau0 + w0 / (m.gam * C);
    q.tauA = M.nT > 1 ? ta - floor(ta / m.period) * m.period : ta;
    q.period = m.period;
    q.om = m.v / m.Rw;
    q.fr = m.fr;
    f3(q.front, m.front);
    q.anim = M.nT > 1;
    f3(q.blo, M.lo - V(.01, .01, .01));
    f3(q.bhi, M.hi + V(.01, .01, .01));
    if (grav) {
      D bc = m.beta * zf(0), ga = zf(0) / m.gam;
      q.px = m.p.x + m.cy * bc * w0;
      q.py = m.p.y + m.sy * bc * w0;
      q.beta = bc;
      q.gam = ga;
      ta = m.tau0 + w0 * ga / C;
      q.tauA = M.nT > 1 ? ta - floor(ta / m.period) * m.period : ta;
    } // here beta: coordinate speed, gam: clock rate
    g.push_back(q);
  }
  if (!g.empty())
    upload(moBuf, g.data(), g.size() * sizeof(GMover));
  if (grav && !goList.empty()) {
    vector<GCull> u;
    for (uint32_t i : goList) {
      const GMover &m = g[i];
      GCull c{};
      c.px = m.px;
      c.py = m.py;
      c.pz = m.pz;
      c.cy = m.cy;
      c.sy = m.sy;
      c.beta = m.beta;
      memcpy(c.blo, m.blo, sizeof c.blo);
      memcpy(c.bhi, m.bhi, sizeof c.bhi);
      u.push_back(c);
    }
    upload(cuBuf, u.data(), u.size() * sizeof(GCull));
  }
  sc.tau0Static = w0 / C;
  upload(scBuf, &sc, sizeof sc);
}
static void tiles(VkPipeline p, int W, int H, int spp, double &busy,
                  double cost) { // tiles sized so that no single job holds the GPU for long
  static Cmd k[2];
  static VkQueryPool qp = 0;
  if (!qp) {
    for (auto &c : k)
      c = mkcmd();
    VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    q.queryType = VK_QUERY_TYPE_TIMESTAMP;
    q.queryCount = 4;
    ck(vkCreateQueryPool(dv, &q, 0, &qp), "query pool");
  }
  double per = cost;
  double units[2] = {0, 0};
  auto fin = [&](int i) {
    if (!k[i].busy)
      return;
    wait(k[i]);
    uint64_t t[2] = {0, 0};
    vkGetQueryPoolResults(dv, qp, i * 2, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT);
    double ms = (t[1] - t[0]) * tick;
    busy += ms * 1e-3;
    double x = ms / units[i];
    per = x > per ? x : .7 * per + .3 * x;
  };
  int i = 0;
  const int S = min(spp, 16);
  for (int s = 0; s < spp; s += S) {
    int s1 = min(spp, s + S);
    for (int y = 0; y < H;) {
      int w = W, h = 1;
      double px = targetMs / (per * (s1 - s));
      h = max(8, (int)(px / W) / 8 * 8);
      h = min(h, H - y);
      if (px < W * 8)
        w = max(64, (int)(px / 8) / 8 * 8);
      for (int x = 0; x < W; x += w) {
        fin(i);
        begin(k[i]);
        vkCmdResetQueryPool(k[i].c, qp, i * 2, 2);
        barrier(k[i]);
        vkCmdWriteTimestamp(k[i].c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, i * 2);
        vkCmdBindPipeline(k[i].c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        GPush q{scBuf.a, x, y, min(W, x + w), y + h, s, s1};
        vkCmdPushConstants(k[i].c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof q, &q);
        vkCmdDispatch(k[i].c, (q.x1 - x + 7) / 8, (h + 7) / 8, 1);
        vkCmdWriteTimestamp(k[i].c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, i * 2 + 1);
        units[i] = (double)(q.x1 - x) * h * (s1 - s);
        submit(k[i]);
        i ^= 1;
      }
      y += h;
    }
  }
  fin(i);
  fin(i ^ 1);
}
enum { QANIM = 8, QSEG = 9, QPANE = 10 }; // the animated pairs and the pose intervals of the list of pairs
static Buf pathB, resB, hitB, shB, quB, cntB, cntH, paB, maB, keB, arB;
static double pairs = 0;
static int share =
    1; // share: 1/share of the pool is used per batch, raised if the list of (ray, body) pairs overflows
static void pools() {
  size_t n = poolN;
  if (pathB.n)
    return;
  pathB = mkbuf(n * sizeof(GPath), false);
  resB = mkbuf(n * sizeof(GRes), false);
  hitB = mkbuf(n * sizeof(GHit), false);
  shB = mkbuf(n * 4 * sizeof(GShadow), false);
  quB = mkbuf(n * 7 * 4, false);
  cntB = mkbuf(256, false);
  cntH = mkbuf(256, true);
  sc.pairN = n * 2;
  paB = mkbuf((size_t)sc.pairN * 5 * sizeof(GPair), false);
  sc.pairs = paB.a;
  if (grav) {
    sc.pairN = n / 2;
    maB = mkbuf(n * 2 * sizeof(GMarch), false);
    sc.march = maB.a;
    keB = mkbuf(n * 2 * 4, false);
    sc.keys = keB.a;
    arB = mkbuf(n * 2 * sizeof(GArcPair), false);
    sc.arcs = arB.a;
    share = max(share, (int)(poolN / arcN));
  } // arcs cost far more than straight rays: smaller batches keep each job short
  sc.paths = pathB.a;
  sc.res = resB.a;
  sc.hits = hitB.a;
  sc.shadows = shB.a;
  sc.queues = quB.a;
  sc.counts = cntB.a;
}
// Batches of up to poolN light paths; every path of a batch takes its n-th step together, so the GPU is never
// left waiting for a few long paths. mask: the change mask of a picture with gravity instead; spp is then the
// number of probing samples, and each needs three places.
static void render(int W, int H, int spp, double &busy, bool mask = false) {
  static constexpr int QN = 512;
  static Cmd k[2];
  static VkQueryPool qp = 0;
  static int nq[2];
  static int who[2][QN];
  if (!qp) {
    for (auto &c : k)
      c = mkcmd();
    VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    q.queryType = VK_QUERY_TYPE_TIMESTAMP;
    q.queryCount = QN * 2;
    ck(vkCreateQueryPool(dv, &q, 0, &qp), "query pool");
  }
  auto fin = [&](int i) {
    if (!k[i].busy)
      return;
    wait(k[i]);
    uint64_t t[QN];
    vkGetQueryPoolResults(dv, qp, i * QN, nq[i], sizeof t, t, 8, VK_QUERY_RESULT_64_BIT);
    busy += (t[nq[i] - 1] - t[0]) * tick * 1e-3;
    for (int j = 1; j < nq[i]; j++)
      stageMs[who[i][j]] += (t[j] - t[j - 1]) * tick;
  };
  int i = 0;
  const uint32_t room = mask ? poolN / max(1, share / 4) / 3 : poolN / share;
  if ((uint32_t)W > room)
    die("gpupool is too small for the picture's width");
  const int S = min({spp, 16, (int)(room / W)});
  for (int y = 0; y < H;) {
    const int h = min<int>(H - y, max<int>(1, room / ((size_t)W * S)));
    for (int s = 0; s < spp; s += S) {
      fin(i);
      Cmd &c = k[i];
      begin(c);
      vkCmdResetQueryPool(c.c, qp, i * QN, QN);
      barrier(c);
      nq[i] = 0;
      auto stamp = [&](int w) {
        if (mask)
          w = CHANGE;
        if (nq[i] >= QN - 1 && w != (mask ? CHANGE : RESOLVE))
          return;
        who[i][nq[i]] = w;
        vkCmdWriteTimestamp(c.c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, i * QN + nq[i]++);
      };
      stamp(0);
      GPush q{scBuf.a, 0, y, W, y + h, s, min(spp, s + S), 0, (int)poolN};
      const uint32_t n = (uint32_t)W * h * (q.s1 - q.s0);
      auto go = [&](int p, int queue, uint32_t gx = 1, uint32_t gy = 1, bool sync = true, bool st = true) {
        vkCmdBindPipeline(c.c, VK_PIPELINE_BIND_POINT_COMPUTE, P[p]);
        vkCmdPushConstants(c.c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof q, &q);
        if (queue < 0)
          vkCmdDispatch(c.c, gx, gy, 1);
        else
          vkCmdDispatchIndirect(c.c, cntB.b,
                                queue == QANIM   ? 180
                                : queue == QSEG  ? 164
                                : queue == QPANE ? 196
                                                 : 32 + queue * 12);
        if (sync || prof) {
          barrier(c);
          if (prof && st)
            stamp(p);
        }
      };
      auto prep = [&](int clear) {
        GPush o = q;
        q.s0 = clear;
        go(PREP, -1);
        q = o;
      };
      go(mask ? CSTART : GEN, -1, (n + 63) / 64);
      prep(0);
      for (int d = 0; d < (mask ? 18 : maxDepth); d++) {
        q.dep = d;
        const int a = d & 1;
        if (grav) { // follow the arcs in rounds of 8 chords; a round with nothing left to do costs next to
                    // nothing
          auto arcs = [&](int p) {
            go(TNEAR, -1, 1, 1, true, false);
            const GPush o = q;
            const int n = (int)(M_PI * sqrt(HZ / (8 * GTOL))) / 8 + 3;
            for (int r = 0; r < n; r++) {
              q.s0 = r;
              q.s1 = r == n - 1;
              go(p, 7, 1, 1, true, false);
              go(TNEAR, -1, 1, 1, true, false);
            }
            q = o;
            if (prof)
              stamp(p);
            prep(0x600);
            if (p == TBODY) {
              go(GRIGID, QSEG);
              go(GANIM, QANIM);
              const GPush e = q;
              q.s0 = 0;
              go(GNEAR, QANIM);
              q.s0 = 1;
              go(GNEAR, QSEG);
              q = e;
            } else {
              go(GSRIGID, QSEG);
              go(GSANIM, QANIM);
            }
            prep(1 << 7);
          };
          go(TRACE, a);
          arcs(TBODY);
          if (mask) {
            go(CSTEP, a);
            prep(1 << a | 1 << 7);
            continue;
          }
          go(TSORT, a);
          prep(1 << a | 1 << 6 | 1 << 7);
          go(MISS, 2, 1, 1, false);
          go(GLAZE, 3, 1, 1, false);
          go(SOLID, 4);
          prep(0x3c);
          go(SHADOW, 6);
          arcs(SBODY);
          go(SDONE, 6);
          prep(1 << 7);
          continue;
        }
        q.s0 = q.s1 = 0;
        go(TRACE, a);
        prep(0x300);
        go(TBODY, 7);
        go(TSPLIT, QANIM);
        prep(0x400);
        go(TSEG, QSEG);
        go(TNEAR, 7);
        q.s0 = 1;
        go(TNEAR, QSEG);
        q.s0 = s;
        q.s1 = min(spp, s + S);
        go(TSORT, a);
        prep(1 << a | 1 << 6 | 1 << 7);
        go(MISS, 2, 1, 1, false);
        go(GLAZE, 3, 1, 1, false);
        go(SOLID, 4, 1, 1, false);
        go(INDOOR, 5);
        prep(0x3c);
        go(PANE, QPANE);
        go(SHADOW, 6);
        prep(0x300);
        go(SBODY, 7);
        {
          const GPush o = q;
          q.s1 = 1;
          go(SSPLIT, QANIM);
          q = o;
        }
        prep(0x400);
        go(SSEG, QSEG);
        go(SDONE, 6);
        prep(1 << 7 | 0x800);
      }
      go(mask ? CSUM : RESOLVE, -1, (W + 7) / 8, (h + 7) / 8);
      stamp(RESOLVE);
      submit(c);
      i ^= 1;
    }
    y += h;
  }
  fin(i);
  fin(i ^ 1);
}
struct Cam {
  V p, fw, rt, up;
  D tx, ty, shy, fov, lensR, focus, shut;
  bool fish;
};
// One frame: fills the same sums as the CPU loop (xyz and squared luminance, albedo and movers seen, normal
// and sun blocked by movers), 12 floats a pixel.
static const float *frame(const Cam &c, D w0, int W, int H, int spp, bool aov, int seed, uint64_t idBase,
                          double &busy) {
  size_t n = (size_t)W * H * 48;
  if (acc.n < n) {
    freebuf(acc);
    freebuf(rb);
    acc = mkbuf(n, false);
    rb = mkbuf(n, true);
  }
  pools();
  sc.accum = acc.a;
  sc.W = W;
  sc.H = H;
  sc.fish = c.fish;
  sc.seed = seed;
  sc.idBase = idBase;
  sc.aov = aov;
  sc.ps = max(1, spp / 4);
  sc.pixA = PIXA;
  sc.shutW = c.shut * C;
  sc.lensR = c.lensR;
  sc.focus = c.focus;
  sc.tx = c.tx;
  sc.ty = c.ty;
  sc.shy = c.shy;
  sc.fov = c.fov;
  f3(sc.cam, c.p);
  f3(sc.fw, c.fw);
  f3(sc.rt, c.rt);
  f3(sc.up, c.up);
  setTime(w0);
  busy = 0;
  for (;;) {
    begin(one);
    vkCmdFillBuffer(one.c, acc.b, 0, VK_WHOLE_SIZE, 0);
    vkCmdFillBuffer(one.c, cntB.b, 0, VK_WHOLE_SIZE, 0);
    barrier(one);
    submit(one);
    wait(one);
    render(W, H, spp, busy);
    if (aov && grav)
      render(W, H, (spp + sc.ps - 1) / sc.ps, busy, true);
    begin(one);
    barrier(one);
    VkBufferCopy z{0, 0, 256};
    vkCmdCopyBuffer(one.c, cntB.b, cntH.b, 1, &z);
    barrier(one);
    submit(one);
    wait(one);
    const uint32_t *u = (const uint32_t *)cntH.p;
    if (prof)
      fprintf(stderr, "  million pairs: rigid %.1f, animated %.1f, pose intervals %.1f\n", u[33] * 1e-6,
              u[37] * 1e-6, u[36] * 1e-6);
    if (u[35])
      fprintf(stderr, "gpu: %u light paths were too long and were dropped\n", u[35]);
    if (!u[32])
      break;
    share *= 2;
    fprintf(stderr,
            "gpu: too many moving bodies per ray for one batch, repeating the frame in smaller batches\n");
  }
  if (aov) {
    double b = busy;
    if (!grav)
      tiles(P[CHANGE], W, H, spp, busy, 5e-4);
    stageMs[CHANGE] += (busy - b) * 1e3;
  }
  if (prof) {
    for (int i = 0; i < NP; i++)
      if (stageMs[i] > 0)
        fprintf(stderr, "  %s %.0f ms", PNAME[i], stageMs[i]);
    fprintf(stderr, "\n");
    memset(stageMs, 0, sizeof stageMs);
  }
  begin(one);
  barrier(one);
  VkBufferCopy q{0, 0, n};
  vkCmdCopyBuffer(one.c, acc.b, rb.b, 1, &q);
  barrier(one);
  submit(one);
  wait(one);
  return (const float *)rb.p;
}
// rays: x,y,z,dw,dx,dy,dz,0 ; answers: 16 floats each
static vector<float> probe(const vector<float> &in, D w0) {
  int n = in.size() / 8;
  Buf a = mkbuf(max<size_t>(64, in.size() * 4), true), b = mkbuf(max(1, n) * 64, true);
  memcpy(a.p, in.data(), in.size() * 4);
  sc.probeIn = a.a;
  sc.probeOut = b.a;
  setTime(w0);
  begin(one);
  barrier(one);
  vkCmdBindPipeline(one.c, VK_PIPELINE_BIND_POINT_COMPUTE, P[PROBE]);
  GPush q{scBuf.a, 0, 0, n, 1, 0, 0};
  vkCmdPushConstants(one.c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof q, &q);
  vkCmdDispatch(one.c, (n + 63) / 64, 1, 1);
  barrier(one);
  submit(one);
  wait(one);
  vector<float> o((float *)b.p, (float *)b.p + n * 16);
  freebuf(a);
  freebuf(b);
  return o;
}
} // namespace gpu
