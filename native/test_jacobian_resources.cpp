// The Jacobian ring C interface under injected budgets and expiries. A refused
// budget allocates nothing, an expiry after any dense allocation releases every
// dense matrix, a partial lifting basis is never reused, and every reply is
// JSON. Run it under valgrind or a sanitizer to check that nothing leaks.
#include <json/json.h>

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

extern "C" {
void* atlas_jacobian_open(const char* input) noexcept;
const char* atlas_jacobian_error() noexcept;
const char* atlas_jacobian_call(void* handle, const char* input) noexcept;
void atlas_jacobian_close(void* handle) noexcept;
const char* atlas_jacobian_verify(const char* input) noexcept;
const char* atlas_jacobian_testing(const char* input) noexcept;
}

namespace {

void check(bool ok, const std::string& what) {
    if (!ok) throw std::logic_error(what);
}

Json::Value parse(const char* text) {
    Json::Value value;
    Json::CharReaderBuilder reader;
    std::istringstream stream(text ? text : "");
    std::string error;
    check(Json::parseFromStream(reader, stream, &value, &error), "A reply is not JSON: " + error);
    return value;
}

std::string text(const Json::Value& value) {
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    return Json::writeString(writer, value);
}

Json::Value testing(const std::string& request) {
    const Json::Value reply = parse(atlas_jacobian_testing(request.c_str()));
    check(reply.isMember("result"), "The testing hook failed: " + text(reply));
    return reply["result"];
}

Json::Value call(void* context, const std::string& request) { return parse(atlas_jacobian_call(context, request.c_str())); }

Json::Value result(void* context, const std::string& request) {
    const Json::Value reply = call(context, request);
    check(reply.isMember("result"), request + " failed: " + text(reply));
    return reply["result"];
}

bool expired(const Json::Value& reply) {
    return reply.isMember("error") && reply["error"]["code"].asString() == "resource_exhausted" &&
           reply["error"]["message"].asString().find("time allowed") != std::string::npos;
}

void* open_ring(const char* request) {
    void* context = atlas_jacobian_open(request);
    check(context != nullptr, std::string("open failed: ") + atlas_jacobian_error());
    return context;
}

bool verified(const Json::Value& certificate) {
    Json::Value request;
    request["certificate"] = certificate;
    const Json::Value reply = parse(atlas_jacobian_verify(text(request).c_str()));
    return reply["result"]["valid"].asBool();
}

void guard() {
    Json::Value g = testing(R"({"guard": {"rows": 4294967296, "columns": 4294967296}})")["guard"];
    check(!g["allowed"].asBool() && g["details"]["entries"].asString() == "18446744073709551616",
          "A product that wraps a word passed the guard.");
    g = testing(R"({"guard": {"rows": 4000, "columns": 4000, "copies": 4}})")["guard"];
    check(g["allowed"].asBool(), "Four matrices at the entry limit fit the byte budget.");
    g = testing(R"({"guard": {"rows": 4000, "columns": 4000, "copies": 5}})")["guard"];
    check(g["details"]["resource"].asString() == "dense_bytes", "Five matrices at the entry limit exceed the byte budget.");
    g = testing(R"({"guard": {"rows": 0, "columns": 9223372036854775807}})")["guard"];
    check(g["allowed"].asBool(), "A matrix without rows has no entries.");
}

// x^10 + y^10: multiplication by 1 on degree 8 is the 9 by 9 identity, and by
// x^5 from degree 4 an 8 by 5 matrix of rank 4 that needs the exact echelon form.
void dense_paths() {
    void* J = open_ring(R"({"variables": 2, "polynomial": "1 10 0;1 0 10"})");
    result(J, R"({"action": "multiplication", "polynomial": "1 0 0", "source_degree": 8})");
    testing(R"({"limits": {"dense_entries": 64, "dense_export_entries": 64}})");
    const Json::UInt64 before = testing("{}")["dense_allocations"].asUInt64();
    Json::Value reply = call(J, R"({"action": "operator_rank", "operator": 0})");
    check(reply["error"]["details"]["resource"].asString() == "dense_entries" &&
          reply["error"]["details"]["entries"].asString() == "81", "The modular rank was not refused: " + text(reply));
    reply = call(J, R"({"action": "operator_matrix", "operator": 0, "dense": true})");
    check(reply["error"]["details"]["resource"].asString() == "dense_export_entries", "A dense export was not refused.");
    check(result(J, R"({"action": "operator_matrix", "operator": 0})")["entries"].size() == 9, "The sparse export failed.");
    check(testing("{}")["dense_allocations"].asUInt64() == before, "A refused request allocated a dense matrix.");
    testing(R"({"reset": true})");
    check(result(J, R"({"action": "operator_rank", "operator": 0})")["rank"].asUInt64() == 9, "The identity has rank 9.");

    const std::string kernel = R"({"action": "operator_rank", "kernel": true, "certificate": true, "operator": )";
    for (int k = 1;; ++k) {
        const Json::Value op = result(J, R"({"action": "multiplication", "polynomial": "1 5 0", "source_degree": 4})");
        const std::string id = std::to_string(op["operator"].asUInt64());
        testing(R"({"expire_after_dense_allocations": )" + std::to_string(k) + "}");
        reply = call(J, kernel + id + "}");
        const Json::Value state = testing("{}");
        check(state["live_dense"].asInt64() == 0, "Dense matrices outlived an expiry at allocation " + std::to_string(k));
        if (reply.isMember("result")) {
            check(k > 5, "The certified kernel needs at least five dense matrices.");
            testing(R"({"reset": true})");
            break;
        }
        check(expired(reply), "Allocation " + std::to_string(k) + " did not expire: " + text(reply));
        check(!state["armed"]["pending_expiry"].asBool(), "An injected expiry stayed pending.");
        const Json::Value retry = result(J, kernel + id + "}");
        check(retry["rank"].asUInt64() == 4 && retry["kernel"].size() == 1, "The retry lost the kernel.");
        check(verified(retry["certificate"]), "The retried kernel certificate failed its check.");
    }
    atlas_jacobian_close(J);
}

// x^3 + y^3 + z^3 and the membership certificate of y^2 = (1/3) dF/dy.
void lift() {
    void* K = open_ring(R"({"variables": 3, "polynomial": "1 3 0 0;1 0 3 0;1 0 0 3"})");
    const std::string request = R"({"action": "element", "polynomial": "1 0 2 0", "certificate": true})";
    for (int k = 1; k <= 3; ++k) {
        testing(R"({"expire_in_lift_after": )" + std::to_string(k) + "}");
        check(expired(call(K, request)), "The lift did not expire at step " + std::to_string(k));
        check(result(K, R"({"action": "element", "polynomial": "1 1 1 0"})")["coordinates"].size() == 1,
              "An expired lift damaged the context.");
    }
    const Json::Value done = result(K, request);
    const Json::Value& cofactors = done["certificate"]["cofactors"];
    check(cofactors.size() == 3 && cofactors[0].asString().empty() && cofactors[1].asString() == "1/3 0 0 0" &&
          cofactors[2].asString().empty(), "Unexpected cofactors " + text(cofactors));
    check(verified(done["certificate"]), "The retried membership certificate failed its check.");
    atlas_jacobian_close(K);
}

}  // namespace

int main() {
    setenv("ATLAS_JACOBIAN_TESTING", "1", 1);
    try {
        testing(R"({"reset": true})");
        guard();
        dense_paths();
        lift();
        check(testing("{}")["live_dense"].asInt64() == 0, "Dense matrices are still live.");
        testing(R"({"reset": true})");
    } catch (const std::exception& e) {
        std::cerr << "test_jacobian_resources: " << e.what() << '\n';
        return 1;
    }
    std::cout << "test_jacobian_resources: ok\n";
    return 0;
}
