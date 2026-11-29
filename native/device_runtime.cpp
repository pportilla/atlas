#include "device_runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>

namespace atlas::device {
namespace {

thread_local AtlasDeviceRuntime* current = nullptr;

void check(int32_t status, const char* what) {
    if (status != 0) throw Unavailable(what);
}

}  // namespace

AtlasDeviceRuntime* runtime() noexcept {
    return current && current->version >= 1 ? current : nullptr;
}

Mode mode() noexcept {
    auto* r = runtime();
    if (!r) return Mode::off;
    return r->mode == 2 ? Mode::explicit_gpu : r->mode == 1 ? Mode::automatic : Mode::off;
}

bool worthwhile(double work, double minimum) noexcept {
    const auto current = mode();
    if (current == Mode::off) return false;
    // A parity run sends all eligible work to the device under either policy.
    if (const char* text = std::getenv("ATLAS_DEVICE_MIN_WORK")) return work >= std::strtod(text, nullptr);
    switch (current) {
    case Mode::explicit_gpu:
        return work >= minimum;
    case Mode::automatic:
        // Automatic requests keep the CPU unless the device clearly wins,
        // including first-use initialization of the device.
        return work >= std::max(minimum, 4.0e9);
    default:
        return false;
    }
}

Scope::Scope(AtlasDeviceRuntime* runtime) noexcept : saved_(current) { current = runtime; }
Scope::~Scope() { current = saved_; }

Buffer::Buffer(int64_t bytes) : runtime_(runtime()), bytes_(bytes) {
    if (!runtime_) throw Unavailable("No device runtime is installed.");
    handle_ = runtime_->allocate(bytes > 0 ? bytes : 1);
    if (handle_ <= 0) throw Unavailable("Device allocation failed.");
}

Buffer::~Buffer() {
    if (runtime_ && handle_ > 0) runtime_->release(handle_);
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        if (runtime_ && handle_ > 0) runtime_->release(handle_);
        runtime_ = std::exchange(other.runtime_, nullptr);
        handle_ = std::exchange(other.handle_, 0);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

void Buffer::upload(const void* source, int64_t bytes, int64_t offset) {
    if (offset < 0 || bytes < 0 || offset + bytes > bytes_) throw std::out_of_range("Device upload outside its buffer.");
    if (bytes) check(runtime_->upload(handle_, offset, source, bytes), "Device upload failed.");
}

void Buffer::download(void* target, int64_t bytes, int64_t offset) const {
    if (offset < 0 || bytes < 0 || offset + bytes > bytes_) throw std::out_of_range("Device download outside its buffer.");
    if (bytes) check(runtime_->download(handle_, offset, target, bytes), "Device download failed.");
}

Argument Argument::i32(int64_t value) {
    if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())
        throw Unavailable("A kernel argument exceeds 32 bits.");
    return {2, value, 0};
}

void launch(const std::string& kernel, const std::vector<int32_t>& parameters, std::array<int64_t, 3> grid,
            const std::vector<Argument>& arguments, int32_t warps) {
    auto* r = runtime();
    if (!r) throw Unavailable("No device runtime is installed.");
    std::array<int32_t, 3> extent{};
    for (int axis = 0; axis < 3; ++axis) {
        // CUDA limits the second and third grid axes to 65535 programs.
        const int64_t limit = axis ? 65535 : std::numeric_limits<int32_t>::max();
        if (grid[axis] < 0 || grid[axis] > limit) throw Unavailable("The kernel grid exceeds the device limits.");
        extent[axis] = static_cast<int32_t>(grid[axis]);
    }
    if (!extent[0] || !extent[1] || !extent[2]) return;
    std::vector<int64_t> words;
    std::vector<int32_t> kinds;
    for (const auto& argument : arguments) {
        kinds.push_back(argument.kind);
        words.push_back(argument.first);
        words.push_back(argument.second);
    }
    check(r->launch(kernel.c_str(), parameters.data(), static_cast<int32_t>(parameters.size()), extent.data(), warps,
                    words.data(), kinds.data(), static_cast<int32_t>(arguments.size())),
          "A device kernel launch failed.");
}

void stage(const std::string& operation, const std::string& details) {
    if (auto* r = runtime(); r && r->stage) r->stage(operation.c_str(), details.c_str());
}

}  // namespace atlas::device

extern "C" void atlas_device_swap_runtime(AtlasDeviceRuntime** runtime) noexcept {
    std::swap(atlas::device::current, *runtime);
}
