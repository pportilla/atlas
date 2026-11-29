// The device runtime: buffers and kernel launches for native algorithms.
//
// Python installs one runtime per request (engine/gpu_runtime.py) when the
// compute policy allows a device. Native algorithms then allocate device
// buffers, move data and launch kernels emitted by atlas_triton_ir, while
// every mathematical decision stays in C++. Without a runtime, or after any
// device failure, the algorithms compute the same result on the CPU.
// See native/DEVICE.md for the layers built on this interface.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" {
// Every callback returns 0 on success. Buffer handles are positive.
struct AtlasDeviceRuntime {
    int32_t version;  // 1
    int32_t mode;     // 1: automatic (large work only), 2: explicit GPU request
    int64_t (*allocate)(int64_t bytes);
    int32_t (*release)(int64_t handle);
    int32_t (*upload)(int64_t handle, int64_t offset, const void* source, int64_t bytes);
    int32_t (*download)(int64_t handle, int64_t offset, void* target, int64_t bytes);
    // Arguments are pairs of words: (handle, byte offset) for kind 1, a
    // value for kind 2 (i32) and kind 3 (i64).
    int32_t (*launch)(const char* kernel, const int32_t* parameters, int32_t parameter_count,
                      const int32_t* grid, int32_t warps, const int64_t* arguments,
                      const int32_t* kinds, int32_t argument_count);
    // One completed device stage, with JSON details for the execution record.
    int32_t (*stage)(const char* operation, const char* details);
};

// Exchange the calling thread's runtime with *runtime (swap twice to restore).
void atlas_device_swap_runtime(AtlasDeviceRuntime** runtime) noexcept;
}

namespace atlas::device {

// A device step failed. Callers recompute the whole operation on the host.
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class Mode { off = 0, automatic = 1, explicit_gpu = 2 };

AtlasDeviceRuntime* runtime() noexcept;
Mode mode() noexcept;
// Whether an operation of `work` elementary modular products should be
// offered to the device. An explicit request moves work from `minimum`,
// the size at which the algorithm's device version overtakes the host on
// the profiled devices (native/DEVICE.md). The automatic policy also
// covers first-use initialization, so it only moves very large work.
// ATLAS_DEVICE_MIN_WORK replaces the minimum under both policies; parity runs
// set it to 0 so that every eligible operation runs on the device.
bool worthwhile(double work, double minimum = 1 << 20) noexcept;

// Propagate the calling thread's runtime into a worker thread.
class Scope {
    AtlasDeviceRuntime* saved_;
public:
    explicit Scope(AtlasDeviceRuntime* runtime) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

class Buffer {
    AtlasDeviceRuntime* runtime_ = nullptr;
    int64_t handle_ = 0;
    int64_t bytes_ = 0;
public:
    Buffer() = default;
    explicit Buffer(int64_t bytes);
    ~Buffer();
    Buffer(Buffer&& other) noexcept { *this = std::move(other); }
    Buffer& operator=(Buffer&& other) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    int64_t handle() const { return handle_; }
    int64_t bytes() const { return bytes_; }
    void upload(const void* source, int64_t bytes, int64_t offset = 0);
    void download(void* target, int64_t bytes, int64_t offset = 0) const;
    template <class T> void upload(const std::vector<T>& values, int64_t offset = 0) {
        upload(values.data(), static_cast<int64_t>(values.size() * sizeof(T)), offset);
    }
    template <class T> void download(std::vector<T>& values, int64_t offset = 0) const {
        download(values.data(), static_cast<int64_t>(values.size() * sizeof(T)), offset);
    }
};

struct Argument {
    int32_t kind;
    int64_t first, second;
    static Argument buffer(const Buffer& b, int64_t byte_offset = 0) { return {1, b.handle(), byte_offset}; }
    static Argument i32(int64_t value);
    static Argument i64(int64_t value) { return {3, value, 0}; }
};

void launch(const std::string& kernel, const std::vector<int32_t>& parameters, std::array<int64_t, 3> grid,
            const std::vector<Argument>& arguments, int32_t warps = 4);
// Report a device stage. Details are a JSON object text.
void stage(const std::string& operation, const std::string& details);

}  // namespace atlas::device
