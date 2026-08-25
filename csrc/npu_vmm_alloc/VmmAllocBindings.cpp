// Copyright (c) 2024 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// extern "C" entry points only (adapted from SmartSwap SwapBindings.cpp,
// pybind11 parts dropped). Loaded from Python via
// torch_npu.npu.memory.NPUPluggableAllocator + ctypes.
#include "PluggableAllocator.h"
#include "VmmSwapBridge.h"

extern "C" {
void *gmlake_malloc(size_t size, int device, aclrtStream stream)
{
    void *ptr = PluggableAllocator::getInstance().malloc(device, size, stream);
    return ptr;
}

void gmlake_free(void *ptr, size_t size, int device, aclrtStream stream)
{
    PluggableAllocator::getInstance().free(ptr);
}

void gmlake_init(int device_count)
{
    PluggableAllocator::getInstance().init(device_count);
}

void gmlake_empty_cache(bool check_error)
{
    PluggableAllocator::getInstance().emptyCache(true);
}

void gmlake_memory_fraction(double fraction, int device)
{
    PluggableAllocator::getInstance().setMemoryFraction(fraction, device);
}

DeviceStats gmlake_get_device_stats(int device)
{
    return PluggableAllocator::getInstance().getDeviceStats(device);
}

void gmlake_reset_peak_stats(int device)
{
    return PluggableAllocator::getInstance().resetPeakStats(device);
}

void gmlake_record_stream(void *ptr, aclrtStream stream)
{
    PluggableAllocator::getInstance().recordStream(ptr, stream);
}

void gmlake_erase_stream(void *ptr, aclrtStream stream)
{
    PluggableAllocator::getInstance().eraseStream(ptr, stream);
}

void vmm_set_swap_oom_enable(int v)
{
    vmm_bridge::swap_oom_enabled_flag().store(v != 0);
}
}
