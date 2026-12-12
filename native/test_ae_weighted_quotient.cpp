#include "ae_graded.hpp"
#include "ae_codimension.hpp"
#include "ae_filtered_surface.hpp"
#include "ae_projection.hpp"
#include "ae_weighted_quotient.hpp"
#include "ae_weighted_ranks.hpp"
#include "local_io.hpp"
#include <iostream>

// Each matrix has one free column. Only the second has a high minor
// bound: its diagonal has 65 large entries instead of one.
static bool check_height_budget(bool single_large_column) {
    using namespace atlas::local;
    size_t cells = 130000, updates = 100000;
    WeightedQuotient quotient(cells,updates);
    quotient.begin(65,66);
    const mpz_class large = mpz_class(1) << 1000;
    for (int i = 0; i < 65; ++i)
        quotient.add(i,i,single_large_column && i > 0 ? mpz_class(1) : large);
    try {
        return quotient.finish() == 1 && single_large_column;
    } catch (const WeightedRankLimit&) {
        return !single_large_column;
    }
}

int main() {
    using namespace atlas::local;
    // Compare the split presentation with the independent exact jet path.
    // Reorder outputs and rescale a parameter by a wide rational.
    const std::vector<std::string> split_names{"a","b","x","y"};
    for (const auto& components : std::vector<std::vector<std::string>>{
             {"a","b","x^2+a*y","y^2+b*x","x*y+a*x+b*y"},
             {"y^2+b*x","-1844674407370955161987/3*a","b","x*y+a*x+b*y","x^2+a*y"}}) {
        Basis input;
        for (const auto& f : components) input.push_back(parse_expression(split_names,f));
        auto graded = ae_quadratic(input,split_names.size());
        auto jets = ae_codimension(input,split_names);
        if (!graded || (*graded)["finite"] != true || (*graded)["value"].asInt() != 3 ||
            jets["method"] != "extended_tangent_jets" || jets["value"].asString() != "3") {
            std::cerr << "Unexpected quadratic module certificate\n";
            return 1;
        }
    }
    // These degenerate maps have non-isolated instability. A nonzero tail must
    // not be reported as a finite length. High exponents bypass this path.
    for (const char* last : {"0","x^2","x^18446744073709551618"}) {
        Basis input;
        for (const char* g : {"a","b","x^2","y^2",last})
            input.push_back(parse_expression(split_names,g));
        if (ae_quadratic(input,split_names.size())) {
            std::cerr << "Unexpected finite answer for a degenerate map\n";
            return 1;
        }
    }
    if (!check_height_budget(true) || !check_height_budget(false)) {
        std::cerr << "Unexpected exact minor budget decision\n";
        return 1;
    }
    // A one-layer plateau of source jets would be unsafe. For this
    // curve k=2, the target length first stabilizes at t=5.
    const Basis curve{parse_expression({"t"},"(t+t^2)^2"),
                      parse_expression({"t"},"(t+t^2)^11")};
    const auto stable = ae_target_adic(curve,1,2,5);
    if (ae_target_adic(curve,1,2,4) || !stable || (*stable)["value"].asString() != "5" ||
        ae_target_adic(curve,1,2,1000)) {
        std::cerr << "Unexpected target-adic length certificate\n";
        return 1;
    }
    const std::vector<std::string> variables{"x","y"};
    // Compare the filtered projection directly with the older independent
    // exact jet computation, including maps with no common gradient factor.
    const std::vector<std::pair<std::vector<std::string>,int>> mixed{
        {{"x^3*(1+y)", "y^4*(1+3*x^2)", "(x+y)^5*(1+x^2+2*x*y)"},300},
        {{"x^3+2*x*y^2+3*y^3", "x^4+x*y^3-2*y^4", "x^5+y^5+3*x^4*y+x^7"},307},
        {{"x^2", "y^4", "(x+y)^3"},-1},
        {{"x^2", "y^3", "(x+y)^5+(x+y)^7"},-2}
    };
    for (const auto& [components,expected] : mixed) {
        Basis surface;
        for (const auto& g : components) surface.push_back(parse_expression(variables,g));
        const auto certified = ae_filtered_surface(surface);
        const auto previous = ae_codimension(surface,variables);
        if (expected >= 0 ? (!certified || certified->get("value","").asString()!=std::to_string(expected) ||
                             previous["method"]!="extended_tangent_jets" || previous["value"]!=(*certified)["value"])
                          : (certified.has_value() || (expected==-1 && previous["finite"]!=false))) {
            std::cerr << "Unexpected filtered surface certificate on " << components.back() << '\n';
            return 1;
        }
    }
    // Two parameter pairs with identical degrees can have different
    // support off the origin. Both charts must be tested over QQ.
    for (bool finite : {false,true}) {
        Basis surface;
        for (const char* f : {"x^2", "y^4", finite ? "(x+y)^3+2*x*y^2" : "(x+y)^3"})
            surface.push_back(parse_expression(variables,f));
        const auto result = ae_projection(surface,{1,1});
        if (!result || (*result)["finite"].asBool() != finite ||
            (finite && (*result)["value"].asString() != "69")) {
            std::cerr << "Unexpected graded projection support\n";
            return 1;
        }
    }
    // A closed fibre of rank four takes the two exact polynomial
    // charts directly. A shared factor in every pair must be declined.
    Basis fold, line;
    for (const char* f : {"x^2", "y^2", "x^3+x*y^2+x^2*y-y^3"})
        fold.push_back(parse_expression(variables,f));
    for (const char* f : {"x^2", "x*y", "x^3+x*y^2"})
        line.push_back(parse_expression(variables,f));
    const auto both = ae_projection(fold,{1,1});
    if (!both || (*both)["method"].asString() != "graded_finite_projection" ||
        (*both)["value"].asString() != "12" || ae_projection(line,{1,1})) {
        std::cerr << "Unexpected free projection test\n";
        return 1;
    }
    // A linear source change removes every monomial component. Calling
    // the rank engine directly bypasses coordinate exposure and exercises
    // polynomial division, including a non-unit leading coefficient.
    Basis shifted;
    for (const char* f : {"x+2*y", "y^2+(x+2*y)*z", "z^2-(x+2*y)*y", "y^3+y^2*z+y*z^2-z^3"})
        shifted.push_back(parse_expression({"x","y","z"},f));
    const auto lifted = ae_weighted_ranks(shifted,{1,1,1},3);
    if (!lifted || (*lifted)["value"].asString() != "33") {
        std::cerr << "Unexpected polynomial shift quotient\n";
        return 1;
    }
    // The first modular shift would vanish before primitive normalization.
    // The result must remain exact for coefficients wider than a machine word.
    Basis bad;
    for (const char* f : {"1152921504606847009/18446744073709551617*x", "y^2+x*z",
                          "z^2-x*y", "y^3+y^2*z+y*z^2-z^3"})
        bad.push_back(parse_expression({"x","y","z"},f));
    const auto fallback = ae_weighted_ranks(bad,{1,1,1},3);
    if (!fallback || (*fallback)["value"].asString() != "33") {
        std::cerr << "An unlucky shift changed the weighted quotient\n";
        return 1;
    }
    // (xy, x²+y²) contains (x,y)^3. Thus k=3 is a valid contact
    // bound. The degree-two shift xy exercises both weight residues.
    for (const char* coefficient : {"1", "-7/3", "65521/18446744073709551617"}) {
        Basis map;
        for (const std::string& f : std::vector<std::string>{
                 std::string(coefficient)+"*x*y", "x^2+y^2", "x^3+y^3+x^2*y"})
            map.push_back(parse_expression(variables,f));
        const auto projected = ae_weighted_ranks(map,{1,1},3);
        const auto graph = ae_graded(map,variables);
        if (!projected || !graph || !(*projected)["finite"].asBool() ||
            (*projected)["value"].asString() != "12" || (*projected)["value"] != (*graph)["value"]) {
            std::cerr << "Weighted quotient disagrees with graph elimination at coefficient "
                      << coefficient << '\n';
            return 1;
        }
    }
}
