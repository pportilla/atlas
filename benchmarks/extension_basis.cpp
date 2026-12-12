// Kernel timing on pre-parsed polynomials. Report the actual basis for the Singular comparison.
#include "affine_ideal_resolution.hpp"
#include "finite_f4.hpp"
#include "ring_presentation.hpp"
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
    const bool lex = q["monomial_order"] != "grevlex";
    auto start = std::chrono::steady_clock::now();
    auto basis = ordered_basis(ring, input, lex);
    out["first_us"] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    out["basis"] = texts(ring, basis);
    const auto &stats = finite_f4::stats;
    out["f4"]["batches"] = Json::UInt64(stats.batches);
    out["f4"]["pairs"] = Json::UInt64(stats.pairs);
    out["f4"]["columns"] = Json::UInt64(stats.columns);
    out["f4"]["residual_matrices"] = Json::UInt64(stats.residual_matrices);
    out["f4"]["completed_bases"] = Json::UInt64(stats.completed_bases);
    out["f4"]["order_changes"] = Json::UInt64(stats.order_changes);
    int batch = q["batch"].asInt();
    auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(q["warmup"].asDouble());
    while (std::chrono::steady_clock::now() < until)
        ordered_basis(ring, input, lex);
    for (int trial = 0; trial < q["trials"].asInt(); ++trial) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < batch; ++i)
            ordered_basis(ring, input, lex);
        auto elapsed = std::chrono::steady_clock::now() - start;
        out["microseconds"].append(std::chrono::duration<double, std::micro>(elapsed).count() / batch);
    }
    std::cout << out << '\n';
}
