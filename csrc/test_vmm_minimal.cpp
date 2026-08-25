// 最小验证：CANN ACL VMM 接口 (aclrtReserveMemAddress / aclrtMallocPhysical /
// aclrtMapMem / aclrtUnmapMem / aclrtFreePhysical / aclrtReleaseMemAddress)
// 在当前设备上是否可用，以及映射后的显存能否正常读写。
//
// 同时验证 aclrtMemcpyAsync 的 H2D / D2H 数据正确性（SmartSwap 中
// memory_swap 的替代路径）。
//
// 编译:
//   g++ -std=c++17 test_vmm_minimal.cpp -o test_vmm_minimal \
//       -I$ASCEND_TOOLKIT_HOME/include \
//       -L$ASCEND_TOOLKIT_HOME/lib64 -lascendcl
// 运行:
//   ./test_vmm_minimal
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#include <acl/acl.h>

#define ACL_CHECK(expr)                                                          \
    do {                                                                         \
        aclError _e = (expr);                                                    \
        if (_e != ACL_SUCCESS) {                                                 \
            printf("[FAIL] %s -> aclError %d (line %d)\n", #expr, (int)_e,       \
                   __LINE__);                                                    \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static const size_t kGranul = 2 * 1024 * 1024; // 2MB，与 SmartSwap granularitySize 一致

int main() {
    int device = 0;
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(device));

    size_t free_b = 0, total_b = 0;
    ACL_CHECK(aclrtGetMemInfo(ACL_HBM_MEM_HUGE, &free_b, &total_b));
    printf("[INFO] HBM free=%.2f GiB total=%.2f GiB\n", free_b / 1073741824.0,
           total_b / 1073741824.0);

    // ---- 1. 保留一段 4 个 chunk 的虚拟地址空间 ----
    const size_t kChunks = 4;
    const size_t kSegSize = kChunks * kGranul;
    void *va = nullptr;
    ACL_CHECK(aclrtReserveMemAddress(&va, kSegSize, 0, nullptr, 1));
    printf("[OK] aclrtReserveMemAddress: va=%p size=%zu MB\n", va,
           kSegSize / 1048576);

    // ---- 2. 申请 2 个 2MB 物理块 ----
    aclrtPhysicalMemProp prop = {};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.reserve = 0;

    aclrtDrvMemHandle phy0 = nullptr, phy1 = nullptr;
    ACL_CHECK(aclrtMallocPhysical(&phy0, kGranul, &prop, 0));
    ACL_CHECK(aclrtMallocPhysical(&phy1, kGranul, &prop, 0));
    printf("[OK] aclrtMallocPhysical x2 (2MB each)\n");

    // ---- 3. 映射到 va+0 和 va+2MB ----
    char *base = static_cast<char *>(va);
    ACL_CHECK(aclrtMapMem(base + 0 * kGranul, kGranul, 0, phy0, 0));
    ACL_CHECK(aclrtMapMem(base + 1 * kGranul, kGranul, 0, phy1, 0));
    printf("[OK] aclrtMapMem: phy0->va+0, phy1->va+2MB\n");

    // ---- 4. H2D 写入不同 pattern，D2H 读回校验 ----
    void *host_w = nullptr, *host_r = nullptr;
    ACL_CHECK(aclrtMallocHost(&host_w, kGranul));
    ACL_CHECK(aclrtMallocHost(&host_r, kGranul));

    memset(host_w, 0x5A, kGranul);
    ACL_CHECK(aclrtMemcpy(base + 0 * kGranul, kGranul, host_w, kGranul,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    memset(host_w, 0xA5, kGranul);
    ACL_CHECK(aclrtMemcpy(base + 1 * kGranul, kGranul, host_w, kGranul,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    memset(host_r, 0, kGranul);
    ACL_CHECK(aclrtMemcpy(host_r, kGranul, base + 0 * kGranul, kGranul,
                          ACL_MEMCPY_DEVICE_TO_HOST));
    if (static_cast<unsigned char *>(host_r)[0] != 0x5A ||
        static_cast<unsigned char *>(host_r)[kGranul - 1] != 0x5A) {
        printf("[FAIL] chunk0 data mismatch\n");
        return 1;
    }
    ACL_CHECK(aclrtMemcpy(host_r, kGranul, base + 1 * kGranul, kGranul,
                          ACL_MEMCPY_DEVICE_TO_HOST));
    if (static_cast<unsigned char *>(host_r)[0] != 0xA5 ||
        static_cast<unsigned char *>(host_r)[kGranul - 1] != 0xA5) {
        printf("[FAIL] chunk1 data mismatch\n");
        return 1;
    }
    printf("[OK] mapped memory read/write correct (two chunks independent)\n");

    // ---- 5. VMM 关键特性：物理块重映射到另一段 VA（抗碎片基础）----
    ACL_CHECK(aclrtUnmapMem(base + 1 * kGranul));
    ACL_CHECK(aclrtMapMem(base + 3 * kGranul, kGranul, 0, phy1, 0));
    memset(host_r, 0, kGranul);
    ACL_CHECK(aclrtMemcpy(host_r, kGranul, base + 3 * kGranul, kGranul,
                          ACL_MEMCPY_DEVICE_TO_HOST));
    if (static_cast<unsigned char *>(host_r)[0] != 0xA5) {
        printf("[FAIL] remapped chunk data mismatch\n");
        return 1;
    }
    printf("[OK] phy1 remapped va+2MB -> va+6MB, data preserved\n");

    // ---- 6. aclrtMemcpyAsync H2D/D2H on stream（替代 memory_swap）----
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    memset(host_w, 0x3C, kGranul);
    ACL_CHECK(aclrtMemcpyAsync(base + 0 * kGranul, kGranul, host_w, kGranul,
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));

    memset(host_r, 0, kGranul);
    ACL_CHECK(aclrtMemcpyAsync(host_r, kGranul, base + 0 * kGranul, kGranul,
                               ACL_MEMCPY_DEVICE_TO_HOST, stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));
    if (static_cast<unsigned char *>(host_r)[0] != 0x3C ||
        static_cast<unsigned char *>(host_r)[kGranul - 1] != 0x3C) {
        printf("[FAIL] async memcpy data mismatch\n");
        return 1;
    }
    printf("[OK] aclrtMemcpyAsync H2D/D2H on stream correct\n");

    // ---- 7. 清理 ----
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtFreeHost(host_w));
    ACL_CHECK(aclrtFreeHost(host_r));
    ACL_CHECK(aclrtUnmapMem(base + 0 * kGranul));
    ACL_CHECK(aclrtUnmapMem(base + 3 * kGranul));
    ACL_CHECK(aclrtFreePhysical(phy0));
    ACL_CHECK(aclrtFreePhysical(phy1));
    ACL_CHECK(aclrtReleaseMemAddress(va));
    ACL_CHECK(aclrtResetDevice(device));
    aclFinalize();

    printf("[PASS] all VMM minimal tests passed\n");
    return 0;
}
