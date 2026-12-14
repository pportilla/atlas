// Decide the orbit cuts in a Newton repair and the chart of its separating
// parameter. Face singularity, lattice volume and Euler values come from the
// same certified kernels used to build and independently verify the atlas.
#include "rational_sparse_json.hpp"
#include "local_io.hpp"
#include "primary_decomposition.hpp"
#include "sparse_flint.hpp"
#include <algorithm>
#include <iterator>
#include <numeric>
#include <set>

namespace {
using Value = Json::Value;
using Indices = std::vector<unsigned>;
using atlas::local::Basis;
using atlas::local::Powers;
using atlas::local::Polynomial;

Value array() { return Value(Json::arrayValue); }

Indices indices(const Value& values) {
    Indices result;
    for (const auto& v : values) result.push_back(v.asUInt());
    return result;
}

Value list(const Indices& indices) {
    auto result=array();
    for (auto v : indices) result.append(v);
    return result;
}

Indices common_face(const std::vector<Indices>& minima, const Indices& rays) {
    if (rays.empty()) throw std::invalid_argument("A repair orbit needs a ray.");
    auto face=minima.at(rays.front());
    for (size_t i=1; i<rays.size() && !face.empty(); ++i) {
        Indices next;
        const auto& other=minima.at(rays[i]);
        std::set_intersection(face.begin(),face.end(),other.begin(),other.end(),std::back_inserter(next));
        face=std::move(next);
    }
    return face;
}

Value orbit_faces(const Value& request) {
    const unsigned width=request["width"].asUInt();
    std::vector<std::vector<Indices>> minima;
    for (const auto& factor : request["minima"]) {
        auto& masks=minima.emplace_back();
        for (const auto& row : factor) {
            auto mask=indices(row);
            if (!std::is_sorted(mask.begin(),mask.end())) throw std::invalid_argument("Unordered Newton term indices.");
            masks.push_back(std::move(mask));
        }
    }
    std::map<Indices, unsigned> face_ids;
    Value result, faces=array(), orbits=array();
    bool refines=true;
    for (const auto& row : request["orbits"]) {
        const auto rays=indices(row["rays"]);
        Value orbit;
        orbit["faces"]=array();
        for (size_t i=0; i<minima.size(); ++i) {
            auto face=common_face(minima[i],rays);
            if (i) { orbit["faces"].append(list(face)); continue; }
            const auto [it,inserted]=face_ids.emplace(face,face_ids.size());
            if (inserted) faces.append(list(face));
            orbit["face_id"]=it->second;
            refines &= !face.empty();
        }
        Indices free, fixed, exceptional, exceptional_axes, ordinary_fixed;
        for (unsigned r : rays) if (r>=width) exceptional.push_back(r);
        const auto cone=indices(request["cones"][row["chart"].asUInt()]);
        for (unsigned i=0; i<cone.size(); ++i) {
            const bool vanishes=std::find(rays.begin(),rays.end(),cone[i])!=rays.end();
            (vanishes?fixed:free).push_back(i);
            if (cone[i]>=width) exceptional_axes.push_back(i);
            else if (vanishes) ordinary_fixed.push_back(i);
        }
        orbit["free"]=list(free);
        orbit["fixed"]=list(fixed);
        orbit["exceptional"]=list(exceptional);
        orbit["exceptional_axes"]=list(exceptional_axes);
        orbit["ordinary_fixed"]=list(ordinary_fixed);
        orbits.append(std::move(orbit));
    }
    result["faces"]=std::move(faces);
    result["orbits"]=std::move(orbits);
    result["refines"]=refines;
    return result;
}

Value orbit_plan(const Value& request) {
    const bool count=request["count_strata"].asBool();
    const auto& rows=request["orbits"];
    std::vector<Indices> faces, degenerate;
    for (const auto& face : request["faces"]) faces.push_back(indices(face));
    for (unsigned i : indices(request["degenerate"]))
        if (!faces.at(i).empty()) degenerate.push_back(faces[i]);
    Value plans=array();
    for (const auto& row : rows) {
        const auto& face=faces.at(row["face_id"].asUInt());
        const auto& parts=row["faces"];
        const unsigned dimension=row["free"].size();
        Value plan;
        if (!count && std::find(degenerate.begin(),degenerate.end(),face)==degenerate.end()) {
            plan["action"]="skip";
        } else if (face.empty()) {
            // An orbit inside two distinct strict components, or one cut by
            // another nonmonomial strict factor, requires a different atlas.
            std::vector<unsigned> inside;
            bool meets_other=false;
            for (unsigned j=0; j<parts.size(); ++j) {
                if (parts[j].empty()) inside.push_back(j);
                if (dimension && parts[j].size()>1) meets_other=true;
            }
            if (inside.size()!=1 || meets_other) plan["action"]="inadmissible";
            else {
                plan["action"]="contained";
                plan["part"]=inside[0];
                plan["chi"]=dimension ? 0 : 1;
            }
        } else if (!dimension) {
            plan["action"]="point";
        } else if (count && (request["all_subfaces"].asBool() || face.size()<=2) &&
                   std::none_of(degenerate.begin(),degenerate.end(),[&](const auto& subface){
                       return std::includes(face.begin(),face.end(),subface.begin(),subface.end()); })) {
            plan["action"]="volume";
            plan["volume_parts"]=array();
            for (unsigned j=0; j<parts.size(); ++j) if (parts[j].size()>dimension) plan["volume_parts"].append(j);
            plan["strict_sign"]=dimension%2 ? 1 : -1;
            plan["off_sign"]=-plan["strict_sign"].asInt();
        } else {
            plan["action"]="exact";
        }
        plans.append(std::move(plan));
    }
    return plans;
}

// For a radical zero-dimensional ideal on (x_1,...,x_n,t), t is separating
// iff its reduced lex basis gives a single eliminant and one x_i-q_i(t) per
// original coordinate. Return basis indices so the caller retains its rows.
Value rur_graph(const Value& request) {
    const unsigned n=request["axes"].asUInt(), width=n+1;
    std::vector<unsigned> eliminants;
    Indices solved(n,request["rows"].size());
    for (unsigned i=0; i<request["rows"].size(); ++i) {
        const auto f=atlas::local::decode_row(request["rows"][i].asString(),width);
        std::set<unsigned> used;
        for (const auto& [p,c] : f) for (unsigned j=0; j<n; ++j) if (p[j]!=0) used.insert(j);
        if (used.empty()) { eliminants.push_back(i); continue; }
        if (used.size()!=1) continue;
        const auto j=*used.begin();
        Powers x(width);
        x[j]=1;
        const auto it=f.find(x);
        if (it==f.end() || it->second!=1 || solved[j]!=request["rows"].size()) continue;
        if (std::all_of(f.begin(),f.end(),[&](const auto& t){return t.first==x || t.first[j]==0;})) solved[j]=i;
    }
    if (eliminants.size()!=1 || std::find(solved.begin(),solved.end(),request["rows"].size())!=solved.end()) return {};
    eliminants.insert(eliminants.end(),solved.begin(),solved.end());
    return list(eliminants);
}

Value supported_rows(const Value& request) {
    const unsigned width=request["width"].asUInt();
    const auto permitted=indices(request["columns"]);
    std::set<unsigned> axes(permitted.begin(),permitted.end());
    for (auto j : axes) if (j>=width) throw std::invalid_argument("Invalid repair projection column.");
    auto result=array();
    for (unsigned i=0; i<request["rows"].size(); ++i) {
        const auto f=atlas::local::decode_row(request["rows"][i].asString(),width);
        std::set<unsigned> used;
        for (const auto& [e,c] : f) for (unsigned j=0; j<width; ++j) if (e[j]!=0) used.insert(j);
        if (request["exact"].asBool() ? used==axes : std::includes(axes.begin(),axes.end(),used.begin(),used.end()))
            result.append(i);
    }
    return result;
}

// Coordinate monomials are invertible on the orbit, even at wide exponents.
Polynomial remove_torus_monomial(const Polynomial& original) {
    if (original.empty()) return {};
    Powers minimum=original.begin()->first;
    for (const auto& [exponents,c] : original) for (unsigned i=0; i<minimum.size(); ++i)
        minimum[i]=std::min(minimum[i],exponents[i]);
    Polynomial result;
    for (const auto& [exponents,c] : original) {
        auto e=exponents;
        for (unsigned i=0; i<minimum.size(); ++i) e[i]-=minimum[i];
        result.emplace(std::move(e),c);
    }
    return result;
}

// At a point of the orbit, an ordinary vanishing coordinate remains a
// tangent direction to the intersection of the genuine exceptional divisors.
// Its derivative on the orbit is the linear coefficient in this coordinate
// after setting every other vanishing coordinate to zero.
Basis ordinary_derivatives(const Value& request, unsigned n) {
    const auto& chart=request["chart"];
    if (chart.isNull()) return {};
    const unsigned width=chart["width"].asUInt();
    const auto free=indices(chart["free"]), ordinary=indices(chart["ordinary_fixed"]);
    if (free.size()!=n) throw std::invalid_argument("Wrong number of free Newton coordinates.");
    std::vector<bool> free_axis(width,false);
    for (unsigned i : free) {
        if (i>=width || free_axis[i]) throw std::invalid_argument("Invalid free Newton coordinate.");
        free_axis[i]=true;
    }
    std::vector<bool> ordinary_axis(width,false);
    for (unsigned i : ordinary) {
        if (i>=width || free_axis[i] || ordinary_axis[i]) throw std::invalid_argument("Invalid ordinary Newton coordinate.");
        ordinary_axis[i]=true;
    }
    Basis derivatives(width);
    const auto strict=atlas::local::decode_row(chart["equation"].asString(),width);
    for (const auto& [e,c] : strict) {
        unsigned linear=width;
        bool higher=false;
        for (unsigned i=0; i<width; ++i) if (!free_axis[i] && e[i]!=0) {
            if (linear!=width || !ordinary_axis[i] || e[i]!=1) {higher=true;break;}
            linear=i;
        }
        if (higher || linear==width) continue;
        Powers projected;
        for (unsigned i : free) projected.push_back(e[i]);
        derivatives[linear].emplace(std::move(projected),c);
    }
    Basis result;
    for (auto i : ordinary) if (!derivatives[i].empty())
        result.push_back(remove_torus_monomial(derivatives[i]));
    return result;
}

// The saturated Jacobian ideal records failures of transversality to the
// actual boundary. Its contracted lex basis also gives the repair centres.
Value singular_orbit(const Value& request) {
    const unsigned n=request["width"].asUInt();
    if (!n) throw std::invalid_argument("Expected a positive-dimensional Newton orbit.");
    const auto f=remove_torus_monomial(atlas::local::decode_row(request["equation"].asString(),n));
    atlas::local::SparseLexRing ring(n);
    atlas::PolyValue input(ring.ctx), derivative(ring.ctx);
    ring.write(input.p,f);
    Basis equations=ordinary_derivatives(request,n);
    equations.push_back(f);
    for (unsigned i=0; i<n; ++i) {
        fmpq_mpoly_derivative(derivative.p,input.p,i,ring.ctx);
        equations.push_back(ring.read(derivative.p));
    }
    const Polynomial invert{{Powers(n,1),1}};
    const auto ideal=atlas::primary::saturate_lex(equations,invert,n);
    const auto dim=atlas::primary::dimension_lex(ideal,n);
    Value result;
    result["kind"] = dim<0 ? "empty" : dim==0 ? "points" : "positive_dimension";
    // A repeated facet gives a centre on the exceptional divisor. One
    // interior ray of a regular fan gives the usual point blowup, while
    // several rays can already separate branches. Leave lower-dimensional
    // faces on the usual schedule: a large fan over a repeated edge can
    // require far more work than the first blowups at the origin.
    const unsigned ambient=request["ambient_width"].asUInt(), rays=request["ray_count"].asUInt();
    if (dim>0 && ambient>1 && request["face_dimension"].asUInt()==ambient-1 && rays>ambient)
        result["opening"]=rays>ambient+1 ? "atlas" : "order";
    result["dimension"] = dim;
    result["ideal"] = array();
    for (const auto& g : ideal) result["ideal"].append(atlas::local::encode_row(g));
    return result;
}

Value branch_euler(const Value& request) {
    // Open orbit minus the strict cut (the positive-dimensional orbit has
    // Euler characteristic zero); each strict branch minus its repair points.
    // The shared signed integer accumulator performs all subsequent addition.
    auto result = array();
    const auto& branches=request["branches"];
    const auto& deleted=request["deleted"];
    if (branches.size()!=deleted.size()) throw std::invalid_argument("Inconsistent Newton branch counts.");
    auto add=[&](int branch, const Value& value, int sign) {
        if (value.isNull()) return;
        if (mpz_class(value.asString(),10)==0) return;
        auto row=array();
        row.append(branch); row.append(value); row.append(sign);
        result.append(std::move(row));
    };
    add(-1,request["cut"],-1);
    for (unsigned i=0; i<branches.size(); ++i) {
        add(i,deleted[i],-1);
        add(i,branches[i],1);
    }
    return result;
}

// For isolated defects on the open orbit of a divisor, prefer a chart of
// low multidegree for the Jacobian calculations. Leave lower-dimensional
// orbits in the induced order of the surrounding divisors. Keep the
// charts of curve orbits in place, and never move a point past an earlier
// choice. Only the order of the maximal cones changes.
Value repair_order(const Value& request) {
    std::vector<mpz_class> degree;
    for (const auto& values : request["values"]) {
        mpz_class highest = 0;
        for (const auto& value : values) highest = std::max(highest, mpz_class(value.asString(), 10));
        degree.push_back(highest);
    }
    std::vector<Indices> cones;
    std::vector<mpz_class> cost;
    for (const auto& row : request["cones"]) {
        const auto& cone = cones.emplace_back(indices(row));
        mpz_class sum = 0;
        for (auto ray : cone) sum += degree.at(ray);
        cost.push_back(sum);
    }
    Indices order(cones.size());
    std::iota(order.begin(), order.end(), 0);
    size_t fixed = 0;
    for (const auto& chart : request["curves"])
        fixed = std::max(fixed, size_t(chart.asUInt()) + 1);
    for (const auto& orbit : request["points"]) {
        if (orbit["rays"].size() != 1) continue;
        const auto ray = orbit["rays"][0].asUInt();
        auto covers = [&](unsigned i) {
            const auto& cone = cones.at(i);
            return std::find(cone.begin(), cone.end(), ray) != cone.end();
        };
        auto owner = std::find_if(order.begin(), order.end(), covers);
        if (owner == order.end() || size_t(owner - order.begin()) < fixed) continue;
        auto best = owner;
        for (auto it = owner + 1; it != order.end(); ++it)
            if (cost[*it] < cost[*best] && covers(*it)) best = it;
        std::rotate(owner, best, best + 1);
        fixed = size_t(owner - order.begin()) + 1;
    }
    return list(order);
}

Value repair(const Value& request) {
    const auto name=request["operation"].asString();
    if (name=="singular_orbit") return singular_orbit(request);
    if (name=="branch_euler") return branch_euler(request);
    if (name=="orbit_faces") return orbit_faces(request);
    if (name=="orbit_plan") return orbit_plan(request);
    if (name=="repair_order") return repair_order(request);
    if (name=="rur_graph") return rur_graph(request);
    if (name=="supported_rows") return supported_rows(request);
    if (name=="orders_supported") {
        const auto orders=atlas::sparse_json::read_row(request["orders"]);
        const unsigned n=request["width"].asUInt();
        return orders.size()>n &&
            std::all_of(orders.begin(),orders.begin()+n,[](const auto& d){return d==0;}) &&
            std::all_of(orders.begin()+n,orders.end(),[](const auto& d){return d>=1;});
    }
    throw std::invalid_argument("Unknown Newton repair operation.");
}
}
extern "C" const char* atlas_newton_repair(const char* input) noexcept {
    return atlas::sparse_json::invoke(input, repair);
}
