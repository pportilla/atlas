// Kernel timing on pre-parsed polynomials. Report the actual basis for the Singular comparison.
#include "affine_ideal_resolution.hpp"
#include <chrono>
#include <iostream>

int main() {
    using namespace atlas::prime;
    Json::Value q, out;
    std::cin >> q;
    auto d = finite_field_declaration(q["order"], "a", q["modulus"]);
    Field p(d["characteristic"].asString());
    Names names;
    for (const auto &name : q["variables"])
        names.push_back(name.asString());
    AffineRing ring(p, names, read_extension(d, p));
    auto input = read_basis(ring, q["generators"]);
    auto start = std::chrono::steady_clock::now();
    auto basis = ring.basis(input);
    out["first_us"] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    out["basis"] = texts(ring, basis);
    int batch = q["batch"].asInt();
    auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(q["warmup"].asDouble());
    while (std::chrono::steady_clock::now() < until)
        ring.basis(input);
    for (int trial = 0; trial < q["trials"].asInt(); ++trial) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < batch; ++i)
            ring.basis(input);
        auto elapsed = std::chrono::steady_clock::now() - start;
        out["microseconds"].append(std::chrono::duration<double, std::micro>(elapsed).count() / batch);
    }
    std::cout << out << '\n';
}
