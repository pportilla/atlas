#include "prime_witness_enumeration.hpp"
#include <iostream>

using namespace atlas::prime;

int main() {
    Field field("2");
    AffineRing line{field, {"x"}};
    const auto x = line.variable(0);
    const auto chart = rees_chart(line, x, {line.one()}, 0);
    // Exercise the exhaustive witness stream without the identity shortcut.
    bool found = false;
    for (mpz_class i = 0; i < 2048; ++i) {
        const auto patch = patch_number(line, i);
        if (patch.open == line.one() && verify_patch(chart, patch, line.names, false)) {
            found = true;
            break;
        }
    }
    if (!found) {
        std::cerr << "The normal crossing witness was never enumerated.\n";
        return 1;
    }
    auto declaration = finite_field_declaration(4, "a", Json::Value());
    AffineRing extension_line{field, {"x"}, read_extension(declaration, field)};
    const auto ax = extension_line.read("a*x");
    bool found_extension = false;
    for (mpz_class i = 0; i < 2048 && !found_extension; ++i)
        found_extension = polynomial_number(extension_line, i) == ax;
    if (!found_extension) {
        std::cerr << "The extension coefficient was never enumerated.\n";
        return 1;
    }
    AffineRing plane{field, {"x", "y"}};
    const Basis origin{plane.variable(0), plane.variable(1)};
    found = false;
    for (mpz_class i = 0; i < 16384; ++i) {
        const auto entries = natural_list(i);
        if (entries.size() == 2 && polynomial_number(plane, entries[0]) == origin[0] &&
            polynomial_number(plane, entries[1]) == origin[1]) {
            found = true;
            break;
        }
    }
    if (!found) {
        std::cerr << "The centre (x,y) was never enumerated.\n";
        return 1;
    }
    // A common factor in the centre gives an actual vertical graph component.
    // Saturation by x^2 must recover y=x*ratio1, including where x vanishes.
    const auto graph = rees_chart(plane, plane.read("x*y"), {plane.read("x^2"), plane.read("x*y")}, 0);
    if (!graph.ring.remainder(graph.ring.read("y-x*ratio1"), graph.relations).empty()) {
        std::cerr << "Rees chart retained an extraneous vertical component.\n";
        return 1;
    }
}
