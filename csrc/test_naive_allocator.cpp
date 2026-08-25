// 最小验证：NPUPluggableAllocator 自定义分配器注册路径是否可用。
// 朴素实现：malloc 直接 aclrtMalloc，free 直接 aclrtFree（无缓存）。
// 正确性优先，性能不管 —— 仅用于验证 change_current_allocator 机制。
//
// 编译:
//   g++ -shared -fPIC -std=c++17 test_naive_allocator.cpp -o libnaive_alloc.so \
//       -I$ASCEND_TOOLKIT_HOME/include \
//       -L$ASCEND_TOOLKIT_HOME/lib64 -lascendcl
#include <cstdio>
#include <mutex>
#include <unordered_map>

#include <acl/acl_base.h>
#include <acl/acl_rt.h>

namespace {
std::mutex g_mtx;
std::unordered_map<void *, size_t> g_alloc_map;
size_t g_total_alloc = 0;
} // namespace

extern "C" {

void *gmlake_malloc(size_t size, int device, aclrtStream stream) {
    (void)stream;
    if (size == 0) return nullptr;
    aclrtSetDevice(device);
    void *ptr = nullptr;
    aclError err = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        printf("[NAIVE-ALLOC] aclrtMalloc(%zu) failed, err=%d\n", size, (int)err);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_alloc_map[ptr] = size;
        g_total_alloc += size;
    }
    return ptr;
}

void gmlake_free(void *ptr, size_t size, int device, aclrtStream stream) {
    (void)size; (void)device; (void)stream;
    if (!ptr) return;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_alloc_map.find(ptr);
        if (it != g_alloc_map.end()) {
            g_total_alloc -= it->second;
            g_alloc_map.erase(it);
        }
    }
    aclrtFree(ptr);
}

void gmlake_init(int device_count) {
    printf("[NAIVE-ALLOC] init, device_count=%d\n", device_count);
}

void gmlake_empty_cache(bool check_error) {
    (void)check_error; // 无缓存，无需操作
}

void gmlake_memory_fraction(double fraction, int device) {
    (void)fraction; (void)device;
}

} // extern "C"
