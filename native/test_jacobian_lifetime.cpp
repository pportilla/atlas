// Lifetime of Jacobian ring contexts across the C ABI, and lossless indexing
// of the standard monomials of a graded piece.
//
// 1. The monomial index: exponent vectors that agree in their low 16 bits keep
//    distinct entries, even when every key shares one hash bucket.
// 2. The handle registry with a stand-in object: null, foreign, wrong-kind and
//    closed handles, serial numbers that are never reissued, and a close that
//    happens while an admitted caller still uses the object, made
//    deterministic with explicit signals.
// 3. The exported entry points on real contexts: the same invalid handles,
//    double close, use after close, and a close while two calls are in flight.
#include "handle_registry.hpp"
#include "monomial_index.hpp"

#include <json/json.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void* atlas_jacobian_open(const char* input) noexcept;
const char* atlas_jacobian_error() noexcept;
const char* atlas_jacobian_call(void* handle, const char* input) noexcept;
void atlas_jacobian_close(void* handle) noexcept;
int atlas_jacobian_release(void* handle, const char* input) noexcept;
void* atlas_ideal_ring(size_t width) noexcept;
void atlas_ideal_ring_release(void* ring) noexcept;
}

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

Json::Value parse(const char* text) {
    Json::Value value;
    Json::CharReaderBuilder reader;
    std::istringstream stream(text ? text : "");
    std::string error;
    if (!Json::parseFromStream(reader, stream, &value, &error)) {
        std::fprintf(stderr, "Unparsable reply: %s\n", text ? text : "(null)");
        std::exit(2);
    }
    return value;
}

Json::Value call(void* handle, const std::string& request) { return parse(atlas_jacobian_call(handle, request.c_str())); }

std::string code(const Json::Value& reply) { return reply.isMember("error") ? reply["error"]["code"].asString() : ""; }

// ---------------------------------------------------------------------------
// 1. Lossless monomial keys.

// The key of the audit baseline: two bytes per exponent.
std::string two_byte_key(const std::vector<ulong>& e) {
    std::string k(e.size() * 2, '\0');
    for (size_t i = 0; i < e.size(); ++i) {
        k[2 * i] = static_cast<char>(e[i] & 0xff);
        k[2 * i + 1] = static_cast<char>((e[i] >> 8) & 0xff);
    }
    return k;
}

void test_monomial_index() {
    using atlas::jacobian::exponent_key;
    using atlas::jacobian::index_monomials;
    using atlas::jacobian::MonomialIndex;
    const std::vector<std::vector<ulong>> wide = {{0, 0, 98301}, {0, 65536, 32765}, {0, 0, 65536}, {0, 65536, 0}};
    check(two_byte_key(wide[0]) == two_byte_key(wide[1]) && two_byte_key(wide[2]) == two_byte_key(wide[3]),
          "the baseline key confuses the regression vectors");
    check(exponent_key(wide[0]) != exponent_key(wide[1]), "(0,0,98301) and (0,65536,32765) have distinct keys");
    check(exponent_key(wide[2]) != exponent_key(wide[3]), "(0,0,65536) and (0,65536,0) have distinct keys");
    for (int buckets : {0, 1}) {
        MonomialIndex index;
        if (buckets) {
            // One bucket for every key: all hashes collide, lookups compare whole keys.
            index.max_load_factor(1e9f);
            index.rehash(1);
        }
        check(index_monomials(wide, index), "four distinct vectors are indexed");
        check(index.size() == 4, "the index keeps four entries");
        for (size_t i = 0; i < wide.size(); ++i) {
            const auto it = index.find(exponent_key(wide[i]));
            check(it != index.end() && it->second == i, "lookup of vector " + std::to_string(i));
        }
        check(index.find(exponent_key({0, 0, 32765})) == index.end(), "an absent vector is absent");
    }
    // The 98,302 monomials of degree 98,301 in y and z, in decreasing grevlex order.
    std::vector<std::vector<ulong>> piece;
    for (ulong c = 0; c <= 98301; ++c) piece.push_back({0, 98301 - c, c});
    MonomialIndex index;
    check(index_monomials(piece, index) && index.size() == 98302, "the degree 98301 piece is indexed losslessly");
    check(index.at(exponent_key({0, 0, 98301})) == 98301 && index.at(exponent_key({0, 65536, 32765})) == 32765,
          "z^98301 has index 98301 and y^65536 z^32765 has index 32765");
    std::vector<std::vector<ulong>> repeated = {{1, 2}, {2, 1}, {1, 2}};
    MonomialIndex again;
    check(!index_monomials(repeated, again), "a repeated vector is reported");
}

// ---------------------------------------------------------------------------
// 2. The registry with a stand-in object.

std::atomic<int> destroyed{0};
struct Probe {
    std::atomic<bool> alive{true};
    ~Probe() {
        alive = false;
        ++destroyed;
    }
};

struct Signal {
    std::mutex m;
    std::condition_variable cv;
    bool on = false;
    void raise() {
        std::lock_guard<std::mutex> hold(m);
        on = true;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> hold(m);
        cv.wait(hold, [&] { return on; });
    }
};

void test_registry() {
    using Registry = atlas::HandleRegistry<Probe>;
    Registry registry(0x51);
    Registry::Lookup why;
    check(!registry.acquire(nullptr, &why) && why == Registry::Lookup::null, "null handle");
    int local = 0;
    check(!registry.acquire(&local, &why) && why == Registry::Lookup::wrong_kind, "foreign address");
    void* h = registry.add(std::make_shared<Probe>());
    check(registry.acquire(h, &why) && why == Registry::Lookup::found, "open handle");
    const auto token = reinterpret_cast<std::uintptr_t>(h);
    void* other_kind = reinterpret_cast<void*>(token ^ (std::uintptr_t(0x01) << 56));
    check(!registry.acquire(other_kind, &why) && why == Registry::Lookup::wrong_kind, "wrong kind");
    void* unissued = reinterpret_cast<void*>(token + 1000);
    check(!registry.acquire(unissued, &why) && why == Registry::Lookup::closed, "a serial never issued");
    const int before = destroyed;
    check(registry.close(h), "first close");
    check(destroyed == before + 1, "an unused object dies at close");
    check(!registry.close(h), "second close is refused harmlessly");
    check(!registry.close(nullptr) && !registry.close(&local) && !registry.close(other_kind), "closing invalid handles");
    check(!registry.acquire(h, &why) && why == Registry::Lookup::closed, "stale handle");
    // Serial numbers are never reissued: no later handle revives a closed one.
    std::set<std::uintptr_t> seen{token};
    for (int i = 0; i < 1000; ++i) {
        void* next = registry.add(std::make_shared<Probe>());
        check(seen.insert(reinterpret_cast<std::uintptr_t>(next)).second, "a fresh token");
        check(!registry.acquire(h), "the stale handle stays closed");
        registry.close(next);
    }
    check(registry.open() == 0, "every handle is closed");

    // Close while an admitted caller works: the caller finishes with a live
    // object, new acquisitions fail at once, and the object dies with the caller.
    void* busy = registry.add(std::make_shared<Probe>());
    Signal admitted, closed;
    bool alive_after_close = false;
    const int baseline = destroyed;
    std::thread caller([&] {
        std::shared_ptr<Probe> held = registry.acquire(busy);
        admitted.raise();
        closed.wait();
        alive_after_close = held && held->alive;
    });
    admitted.wait();
    check(registry.close(busy), "close with a caller admitted");
    check(!registry.acquire(busy), "a call after close is refused");
    check(destroyed == baseline, "the admitted caller keeps the object alive");
    closed.raise();
    caller.join();
    check(alive_after_close, "the admitted caller finished on a live object");
    check(destroyed == baseline + 1, "the object died with its last caller");

    // Many callers against one close: no crash, every acquisition either
    // succeeds with a live object or fails, and nothing outlives the callers.
    void* shared = registry.add(std::make_shared<Probe>());
    std::atomic<bool> stop{false};
    std::atomic<int> bad{0};
    std::vector<std::thread> callers;
    for (int t = 0; t < 4; ++t)
        callers.emplace_back([&] {
            while (!stop) {
                if (auto p = registry.acquire(shared))
                    if (!p->alive) ++bad;
            }
        });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const int last = destroyed;
    registry.close(shared);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    stop = true;
    for (auto& t : callers) t.join();
    check(bad == 0, "no caller saw a destroyed object");
    check(destroyed == last + 1, "the shared object died exactly once");
}

// ---------------------------------------------------------------------------
// 3. The exported entry points.

const char* QUARTIC = R"({"variables": 4, "polynomial": "1 4 0 0 0;1 0 4 0 0;1 0 0 4 0;1 0 0 0 4"})";
// x^2 y^2 in x, y, z: listing the piece of degree 9500 visits about 4.5e7 exponent vectors.
const char* SLOW = R"({"variables": 3, "polynomial": "1 2 2 0"})";
const char* SLOW_CALL = R"({"action": "piece", "degree": 9500, "basis": true, "limit": 1000000})";

Json::Value contexts_of(void* probe) {
    const Json::Value reply = call(probe, R"({"action": "resources"})");
    return reply["result"]["contexts"];
}

void test_entry_points() {
    void* A = atlas_jacobian_open(QUARTIC);
    check(A != nullptr, "open a context");
    check(call(A, R"({"action": "summary"})")["result"]["smooth"].asBool(), "summary on an open handle");

    const std::string summary = R"({"action": "summary"})";
    const Json::Value null_reply = call(nullptr, summary);
    check(code(null_reply) == "invalid_handle", "null handle on call");
    int local = 0;
    check(code(call(&local, summary)) == "invalid_handle", "foreign address on call");
    void* ring = atlas_ideal_ring(1);
    check(code(call(ring, summary)) == "invalid_handle", "another ABI's handle on call");
    void* other_kind = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(A) ^ (std::uintptr_t(0x01) << 56));
    const Json::Value wrong = call(other_kind, summary);
    check(code(wrong) == "invalid_handle" && wrong["error"]["message"].asString().find("does not name") != std::string::npos,
          "wrong-kind handle on call");
    check(atlas_jacobian_release(nullptr, R"({"operator_ids": [0]})") == -1, "null handle on release");
    check(atlas_jacobian_release(&local, R"({"operator_ids": [0]})") == -1, "foreign address on release");
    check(atlas_jacobian_release(A, "not json") == -1, "malformed release");
    check(atlas_jacobian_release(A, R"({"operator_ids": [-1]})") == -1, "negative id on release");
    atlas_jacobian_close(nullptr);
    atlas_jacobian_close(&local);
    atlas_jacobian_close(ring);
    atlas_jacobian_close(other_kind);
    atlas_ideal_ring_release(ring);
    check(code(call(A, summary)).empty(), "invalid closes leave the context open");

    // Queued releases apply at the next call; unknown ids are ignored.
    const Json::Value op = call(A, R"({"action": "multiplication", "polynomial": "1 2 2 0 0", "source_degree": 2})");
    check(op["result"]["operator"].asUInt64() == 0, "an operator");
    check(atlas_jacobian_release(A, R"({"operator_ids": [0, 7]})") == 2, "two ids queued");
    const Json::Value resources = call(A, R"({"action": "resources"})")["result"];
    check(resources["operators"]["live"].asUInt64() == 0 && resources["operators"]["issued"].asUInt64() == 1,
          "the queued release was applied");
    check(code(call(A, R"({"action": "operator_rank", "operator": 0})")) == "invalid_input", "a released operator");

    atlas_jacobian_close(A);
    const Json::Value stale = call(A, summary);
    check(code(stale) == "invalid_handle" && stale["error"]["message"].asString().find("closed") != std::string::npos,
          "use after close");
    atlas_jacobian_close(A);  // double close
    check(atlas_jacobian_release(A, R"({"operator_ids": [0]})") == -1, "release after close");
    for (int i = 0; i < 20; ++i) {
        void* fresh = atlas_jacobian_open(QUARTIC);
        check(fresh != nullptr && fresh != A, "a new context never reuses a closed handle");
        check(code(call(A, summary)) == "invalid_handle", "the closed handle stays closed");
        atlas_jacobian_close(fresh);
    }
    check(atlas_jacobian_open("{") == nullptr && parse(atlas_jacobian_error())["error"]["code"] == "invalid_input",
          "a failed open reports its error");

    // Close while two calls are admitted: one computing, one waiting for the context lock.
    void* busy = atlas_jacobian_open(SLOW);
    void* probe = atlas_jacobian_open(QUARTIC);
    check(busy && probe, "open the race contexts");
    const Json::Value before = contexts_of(probe);
    const auto base_calls = before["calls"].asUInt64();  // the probe's own call
    Json::Value slow_reply, queued_reply;
    std::thread slow([&] { slow_reply = call(busy, SLOW_CALL); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (contexts_of(probe)["calls"].asUInt64() < base_calls + 1 && std::chrono::steady_clock::now() < deadline) {}
    std::thread queued([&] { queued_reply = call(busy, summary); });
    bool both = false;
    while (std::chrono::steady_clock::now() < deadline)
        if (contexts_of(probe)["calls"].asUInt64() >= base_calls + 2) {
            both = true;
            break;
        }
    check(both, "two calls were admitted before the close");
    atlas_jacobian_close(busy);
    check(code(call(busy, summary)) == "invalid_handle", "a call after close is refused while others run");
    slow.join();
    queued.join();
    check(both && slow_reply["result"]["dimension"].asString() == "19002", "the computing call finished after close");
    check(both && queued_reply["result"]["smooth"].isBool(), "the waiting call ran after close");
    const Json::Value after = contexts_of(probe);
    check(after["open"].asUInt64() == 1 && after["live"].asUInt64() == 1 && after["calls"].asUInt64() == base_calls,
          "the closed context was destroyed with its last call");
    atlas_jacobian_close(probe);
}

}  // namespace

int main() {
    test_monomial_index();
    test_registry();
    test_entry_points();
    if (failures) {
        std::fprintf(stderr, "%d lifetime checks failed\n", failures);
        return 1;
    }
    std::printf("Jacobian ring lifetime and monomial index checks passed\n");
    return 0;
}
