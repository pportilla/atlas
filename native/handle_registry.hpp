// Opaque handles for native objects that a caller across the C ABI owns.
//
// A handle is a token, not an address. Its top byte names the kind of object
// and its low 56 bits are a serial number that the registry never issues
// twice. Lookup compares tokens and never dereferences one, so a null,
// foreign, wrong-kind or closed handle fails safely, and a closed handle
// cannot name a later object even if that object reuses an address. A token
// with a nonzero top byte is never a user-space address on the supported
// 64-bit platforms.
//
// acquire() returns a strong reference: the caller computes with the object
// after the registry lock is released, and the object outlives close() until
// every admitted caller has dropped its reference. close() erases the entry,
// so later acquisitions fail at once; it destroys the object itself only when
// no admitted caller still holds it, and always outside the lock.
//
// Lock order: the registry lock is a leaf. It is held only to find, insert or
// erase one entry and to copy or move its shared pointer. No other lock is
// taken, no object is used and no object is destroyed while it is held, so
// callers may hold other locks when they enter the registry.
#ifndef ATLAS_HANDLE_REGISTRY_HPP
#define ATLAS_HANDLE_REGISTRY_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace atlas {

static_assert(sizeof(void*) == sizeof(std::uint64_t), "Handles are 64-bit tokens.");

template<class T>
class HandleRegistry {
public:
    enum class Lookup { found, null, wrong_kind, closed };

    explicit HandleRegistry(std::uint8_t kind) : kind_(kind) {
        if (kind == 0) throw std::invalid_argument("A handle kind is nonzero.");
    }
    HandleRegistry(const HandleRegistry&) = delete;
    HandleRegistry& operator=(const HandleRegistry&) = delete;

    // Register an object and return its new handle.
    void* add(std::shared_ptr<T> object) {
        if (!object) throw std::invalid_argument("A handle names an object.");
        std::lock_guard<std::mutex> hold(lock_);
        if (next_ > SERIALS) throw std::length_error("The handle serial numbers are exhausted.");
        const std::uint64_t token = (static_cast<std::uint64_t>(kind_) << SHIFT) | next_;
        objects_.emplace(token, std::move(object));
        ++next_;  // only after the entry exists: a failed insertion issues nothing
        return reinterpret_cast<void*>(static_cast<std::uintptr_t>(token));
    }

    // A strong reference to the object of an open handle, or null with the reason.
    std::shared_ptr<T> acquire(const void* handle, Lookup* why = nullptr) const {
        const std::uint64_t token = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
        Lookup reason = Lookup::found;
        std::shared_ptr<T> object;
        if (!token) {
            reason = Lookup::null;
        } else if ((token >> SHIFT) != kind_) {
            reason = Lookup::wrong_kind;
        } else {
            std::lock_guard<std::mutex> hold(lock_);
            const auto it = objects_.find(token);
            if (it == objects_.end()) reason = Lookup::closed;
            else object = it->second;
        }
        if (why) *why = reason;
        return object;
    }

    // Close an open handle. False when it was not open; repeating a close is harmless.
    bool close(const void* handle) {
        const std::uint64_t token = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
        if (!token || (token >> SHIFT) != kind_) return false;
        std::shared_ptr<T> last;
        {
            std::lock_guard<std::mutex> hold(lock_);
            const auto it = objects_.find(token);
            if (it == objects_.end()) return false;
            last = std::move(it->second);
            objects_.erase(it);
        }
        return true;  // `last` is dropped here, outside the lock
    }

    // The number of open handles.
    size_t open() const {
        std::lock_guard<std::mutex> hold(lock_);
        return objects_.size();
    }

    // Hold the lock across fork() so that a child never inherits it locked.
    void lock_for_fork() { lock_.lock(); }
    void unlock_after_fork() { lock_.unlock(); }

private:
    static constexpr int SHIFT = 56;
    static constexpr std::uint64_t SERIALS = (std::uint64_t(1) << SHIFT) - 1;
    mutable std::mutex lock_;
    std::unordered_map<std::uint64_t, std::shared_ptr<T>> objects_;
    std::uint64_t next_ = 1;
    const std::uint8_t kind_;
};

}  // namespace atlas

#endif
