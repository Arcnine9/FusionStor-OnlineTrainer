// Bridge replacing NPUSwapManager dependencies of the SmartSwap VMM allocator.
// The swap manager is not ported (torch_npu 2.1.0.post8 lacks the required
// headers), so swap paths are stubbed out here; swap_oom can be toggled from
// Python via vmm_set_swap_oom_enable() for future use.
#pragma once

#include <atomic>

namespace vmm_bridge {
inline std::atomic<bool> &swap_oom_enabled_flag()
{
    static std::atomic<bool> f{ false };
    return f;
}

inline bool swap_enable()
{
    return false;
}

inline bool swap_oom_enable()
{
    return swap_oom_enabled_flag().load();
}

inline bool ProcessMallocEvent()
{
    return false;
}
} // namespace vmm_bridge

extern "C" void vmm_set_swap_oom_enable(int v); // implemented in VmmAllocBindings.cpp
