// Copyright (c) 2024 Huawei Technologies Co., Ltd
// Copyright 2022 The GLake Authors. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Adapted for FusionStor: pool raw aclrtEvent instead of c10_npu::NPUEvent.
// torch_npu 2.1.0.post8 的 NPUPluggableAllocator 的 recordStream 回调只提供
// 裸 aclrtStream，无法还原 NPUStream 去调 NPUEvent::record()，因此这里直接
// 用 ACL 原生 event API。
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include <third_party/acl/inc/acl/acl_base.h>
#include <third_party/acl/inc/acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>

struct AclEvent {
    aclrtEvent handle = nullptr;

    AclEvent()
    {
        aclrtCreateEventWithFlag(&handle, ACL_EVENT_CAPTURE_STREAM_PROGRESS);
    }

    ~AclEvent()
    {
        if (handle) {
            aclrtDestroyEvent(handle);
        }
    }

    AclEvent(const AclEvent &) = delete;
    AclEvent &operator=(const AclEvent &) = delete;

    void record(aclrtStream stream) const
    {
        aclrtRecordEvent(handle, stream);
    }

    bool query() const
    {
        aclrtEventStatus status = ACL_EVENT_STATUS_RESERVED;
        if (aclrtQueryEvent(handle, &status) != ACL_SUCCESS) {
            return false;
        }
        return status == ACL_EVENT_STATUS_COMPLETE;
    }

    aclError synchronize() const
    {
        return aclrtSynchronizeEvent(handle);
    }
};

class EventPool {
public:
    using Event = std::unique_ptr<AclEvent, std::function<void(AclEvent *)>>;
    // Explicit device count
    EventPool() : pools_(c10_npu::device_count()) {}

    Event get(int device);

    void empty_cache();

private:
    struct PerDevicePool {
        alignas(64) std::mutex mutex_;
        std::vector<std::unique_ptr<AclEvent>> event_pool_;
    };
    std::vector<PerDevicePool> pools_;
};
