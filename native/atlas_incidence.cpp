// Incidences of exceptional intersections and compatible branch labels in saved atlases.
#include "rational_sparse_json.hpp"
#include "finite_section.hpp"
#include "groebner.hpp"
#include "local_io.hpp"
#include "local_monomial.hpp"
#include "membership_certificate.hpp"
#include "polynomial_graph.hpp"
#include "primary_decomposition.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <functional>
#include <iterator>
#include <memory>
#include <set>

extern "C" char* atlas_ideal(const char*, size_t) noexcept;
extern "C" void atlas_groebner_release(char*) noexcept;

namespace {
using atlas::sparse_json::Z;
using Names = std::vector<std::string>;
using Key = std::vector<unsigned>;
using Value = Json::Value;

Names names(const Value& row) {
    Names result;
    for (const auto& x : row) result.push_back(x.asString());
    return result;
}
template<class T>
Value array(const std::vector<T>& row) {
    Value result(Json::arrayValue);
    for (const auto& x : row) result.append(x);
    return result;
}
std::string join(const Names& row, const std::string& delimiter) {
    std::string result;
    for (size_t i = 0; i < row.size(); ++i) {
        if (i) result += delimiter;
        result += row[i];
    }
    return result;
}
Value cell(const std::string& id, const Names& vertices, const Names& faces) {
    Value result;
    result["id"] = id;
    result["dimension"] = Json::UInt(vertices.size()-1);
    result["vertices"] = array(vertices);
    result["faces"] = array(faces);
    return result;
}

Key without(Key key, size_t position) {
    key.erase(key.begin() + position);
    return key;
}

struct Intersections {
    Names labels;
    std::vector<Key> ordered;
    std::map<Key,Value> counts;
    std::map<Key,std::string> fixed;
    // An intersection that leaves the fibre and has several components in
    // the germ along it (certify_relative_intersections): for each further
    // divisor k that cuts it, the component (from 1) that contains each
    // component of the intersection with k, in their order.
    std::map<Key,std::map<unsigned,std::vector<unsigned>>> split;
    std::set<Key> transitive, several_orbits;
    std::set<Key> products; // terminal intersections with one cell per pair
    // Number of sheets for each face whose incoming maps are certified.
    std::map<Key, unsigned> matched;
    bool intrinsic;
    explicit Intersections(const Value& request) : labels(names(request["labels"])),
            intrinsic(request["intrinsic"].asBool()) {
        // The gluing route orders labels independently of chart visits.
        // Keep that order when replacing it, including on reversed replay.
        if (request["operation"] == "boundary" && !request["marked"].asBool()) {
            const int ambient = request["dimension"].asInt();
            for (const auto& item : request["counts"]) {
                if (item[1].isNull() || item[1] == "1") continue;
                const int size = item[0].size();
                if ((ambient > 3 && size < ambient - int(intrinsic)) || (!intrinsic && size == 1)) {
                    std::sort(labels.begin(), labels.end());
                    break;
                }
            }
        }
        std::map<std::string,unsigned> indices;
        for (unsigned i = 0; i < labels.size(); ++i) indices.emplace(labels[i],i);
        auto key = [&](const Value& row) {
            Key subset;
            for (const auto& name : row) subset.push_back(indices.at(name.asString()));
            std::sort(subset.begin(),subset.end());
            return subset;
        };
        for (const auto& item : request["counts"]) {
            auto subset = key(item[0]);
            ordered.push_back(subset);
            counts[subset] = item[1];
        }
        for (const auto& item : request["rational_counts"]) {
            if (item[1].isNull()) continue;
            auto subset = key(item[0]);
            auto it = counts.find(subset);
            if (it == counts.end() || it->second.isNull() || it->second == "1") continue;
            if (item[1] == "1") transitive.insert(subset);
            else several_orbits.insert(subset);
        }
        for (const auto& item : request["fixed"]) fixed.emplace(key(item[0]),item[1].asString());
    }
    bool divided(const Key& key) const { return split.count(key) || matched.count(key); }
    std::vector<Key> by_codimension() const {
        auto sorted = ordered;
        std::sort(sorted.begin(), sorted.end(), [](const Key& a, const Key& b) {
            return a.size() != b.size() ? a.size() < b.size() : a < b;
        });
        return sorted;
    }
    Names vertices(const Key& key) const {
        Names result;
        for (auto i : key) result.push_back(labels.at(i));
        return result;
    }
    std::string component_name(const Key& key, unsigned index) const {
        const auto found = fixed.find(key);
        if (found != fixed.end()) return found->second;
        auto list = vertices(key);
        if (list.size() == 1) return divided(key) ? list.front()+"."+std::to_string(index) : list.front();
        // Keep the gluing convention: number parallel cells separately
        // for each tuple of geometric vertices.
        unsigned sheets = 1;
        if (intrinsic && !matched.empty()) for (size_t j = 0; j < key.size(); ++j) {
            auto it = matched.find({key[j]});
            if (it == matched.end()) continue;
            sheets = products.count(key) ? sheets*it->second : it->second;
            list[j] += "." + std::to_string(in_divisor(key, index, key[j]));
        }
        return "C"+join(list,"-")+"."+std::to_string(1 + (index-1)/sheets);
    }
    std::string face_name(const Key& key) const { return component_name(key, 1); }
    // The component of the face without the label at `position` that
    // contains the component `index` of `key`, or 0 when the counts do not
    // say which. A face that leaves the fibre has `key` among the
    // intersections that cut it.
    unsigned in_face(const Key& key, unsigned index, size_t position) const {
        auto face = without(key, position);
        if (fixed.count(face)) return 1;
        if (position==1 && index && products.count(key))
            return 1+(index-1)/matched.at({key[1]});
        if (auto it = matched.find(face); it != matched.end())
            return index ? 1 + (index - 1) % it->second : 0;
        const auto parts = split.find(face);
        if (parts != split.end()) {
            const auto cut = parts->second.find(key[position]);
            return cut != parts->second.end() && index >= 1 && index <= cut->second.size() ? cut->second[index-1] : 0;
        }
        const auto size = counts.find(face);
        return size != counts.end() && !size->second.isNull() && size->second.asString() == "1" ? 1 : 0;
    }
    // The component of the divisor `label` that contains the component
    // `index` of `key`, through a chain of faces; 0 when it is not known.
    unsigned in_divisor(Key key, unsigned index, unsigned label) const {
        while (index && key.size() > 1) {
            const size_t position = key[0] == label ? 1 : 0;
            index = in_face(key, index, position);
            key.erase(key.begin()+position);
        }
        return index;
    }
    Value cells() const {
        Value result;
        result["edges"] = Value(Json::arrayValue);
        result["reason"] = Value();
        for (const auto& key : by_codimension()) {
            if (fixed.count(key)) continue;
            const auto& count = counts.at(key);
            auto labels = vertices(key);
            std::string reason;
            if (count.isNull()) reason = "The number of components of "+join(labels," ∩ ")+" was not determined.";
            else if (key.size()==1 && count.asString()!="1" && !divided(key))
                reason = labels[0]+" has "+count.asString()+" components; the cells are not attached to each of them.";
            if (reason.empty() && key.size()!=1) {
                const Z n(count.asString());
                for (Z i=1; i<=n && reason.empty(); ++i) {
                    // A component beyond the range of the indices is one of
                    // too many to be attached through a split face.
                    const unsigned index = i.fits_uint_p() ? static_cast<unsigned>(i.get_ui()) : 0;
                    Names faces, ends;
                    for (size_t j = 0; j < key.size() && reason.empty(); ++j) {
                        auto face = key;
                        face.erase(face.begin()+j);
                        const unsigned part = in_face(key, index, j);
                        const bool parted = divided(Key{key[j]});
                        const unsigned end = parted ? in_divisor(key, index, key[j]) : 1;
                        if (!part || !end)
                            reason = "An intersection with several components is a face of "+join(labels," ∩ ")+".";
                        else {
                            faces.push_back(component_name(face, part));
                            ends.push_back(parted ? labels[j]+"."+std::to_string(end) : labels[j]);
                        }
                    }
                    if (reason.empty()) {
                        if (!matched.empty() && key.size() == 2) faces = ends;
                        auto id = !intrinsic || matched.empty() ? "C"+join(labels,"-")+"."+i.get_str() : component_name(key,index);
                        result["edges"].append(cell(id,ends,faces));
                    }
                }
            }
            if (!reason.empty()) { result["reason"] = reason; result["edges"] = Value(); return result; }
        }
        return result;
    }
};

// A block of pure leading powers involving only those same coordinates
// proves that the projection has finite image. Each component of a face
// is irreducible on its nonempty intersection with this open, so the
// projected tuple is constant there.
bool finite_coordinates(const atlas::local::Basis& rows, size_t width, unsigned n,
                        std::set<size_t>& axes) {
    // A pure lex head in coordinate j can involve only j and later
    // coordinates. Keep it when all of those later coordinates are
    // already finite. Unrelated equations may still have free parameters.
    std::set<size_t> variables;
    Z bound=1;
    for (size_t j=width; j-- > 0;) {
        for (const auto& f : rows) {
            if (f.empty()) continue;
            const auto& head=f.rbegin()->first;
            if (head[j]<2 || atlas::local::total_degree(head)!=head[j]) continue;
            bool finite=true;
            for (const auto& [e,c] : f)
                for (size_t k=j+1;k<width;++k) if (e[k] && !variables.count(k)) finite=false;
            if (!finite) continue;
            variables.insert(j);
            bound*=head[j];
            break;
        }
    }
    if (bound<n || bound>256) return false;
    axes.insert(variables.begin(),variables.end());
    return true;
}

// Seeing n distinct tuples on an n-component cut certifies a bijection
// to the n-component face. For a terminal pair, project to the combined
// tuples of both faces to certify the full Cartesian product instead.
bool separated_by_projection(const Value& charts, const Names& labels, const Key& face,
                             unsigned extra, unsigned n, unsigned second=1) {
    using namespace atlas::local;
    if (charts.empty() || charts.size()>128 || n>256 || !atlas::certificate::enabled()) return false;
    try {
        for (const auto& chart : charts) {
            atlas::check_deadline();
            const auto width = chart["width"].asUInt();
            if (!width || width>10 || !chart["holes"].empty() || chart["theta"].asInt()>=0) continue;
            std::map<std::string,const Value*> ideals;
            for (const auto& row : chart["components"])
                if (!row[2].asBool()) ideals.emplace(row[0].asString(),&row[1]);
            if (!ideals.count(labels[extra]) ||
                !std::all_of(face.begin(),face.end(),[&](unsigned j){return ideals.count(labels[j]);})) continue;
            Basis rows;
            auto append = [&](const Value& equations) {
                for (const auto& row : equations) {
                    if (rows.size()>=48 || row.asString().size()>65536) return false;
                    auto f = decode_row(row.asString(),width);
                    if (f.size()>2048 || max_total_degree(f)>256) return false;
                    if (!f.empty()) rows.push_back(std::move(f));
                }
                return true;
            };
            if (!append(chart["ambient"])) continue;
            const auto ambient_size=rows.size();
            std::set<size_t> axes;
            if (second>1) {
                if (!append(*ideals.at(labels[extra])) ||
                    !finite_coordinates(atlas::primary::reduced(rows,width,true),width,second,axes)) continue;
                rows.resize(ambient_size);
            }
            if (!std::all_of(face.begin(),face.end(),[&](unsigned j){return append(*ideals.at(labels[j]));})) continue;
            // Ownership restricts witnesses, never the faces.
            rows = atlas::primary::reduced(rows,width,true);
            if (!finite_coordinates(rows,width,n/second,axes)) continue;
            if (!append(*ideals.at(labels[extra])) || !append(chart["owned"])) continue;

            // Eliminate the other variables. The projected cut is finite,
            // hence closed, even when its equations are nonreduced.
            std::vector<size_t> order;
            for (size_t j=0;j<width;++j) if (!axes.count(j)) order.push_back(j);
            const auto drop=order.size();
            order.insert(order.end(),axes.begin(),axes.end());
            const auto permuted=atlas::finite_section::permute(rows,order);
            Basis image;
            for (const auto& f : atlas::primary::reduced(permuted,width,true)) {
                if (f.empty()) continue;
                const auto& head=f.rbegin()->first;
                if (std::any_of(head.begin(),head.begin()+drop,[](const auto& e){return e!=0;})) continue;
                auto& g=image.emplace_back();
                for (const auto& [e,c] : f) g.emplace(Powers(e.begin()+drop,e.end()),c);
            }
            atlas::primary::CertificateBudget work(16384);
            if (atlas::finite_section::geometric_size(image,axes.size())==n) return true;
        }
    } catch (const std::runtime_error&) {
        // A bounded optional elimination may decline. Exact chart gluing
        // remains available with the caller's original budget.
    }
    return false;
}

// In a smooth ambient chart let the face be given by coordinate axes
// u = 0 and a linear factor h of the restricted hypersurface. Its generic
// order on sum u^a c_a is min (|a| + ord_h c_a), since u,h are independent
// parameters. Unlike chart coordinates, pullbacks of the original functions
// have the same generic order in every open meeting this component.
Z face_order(const atlas::local::Polynomial& f, const Key& axes,
             const atlas::local::Polynomial& h, unsigned width) {
    using namespace atlas::local;
    std::map<Powers,Polynomial> coefficients;
    for (const auto& [e,c] : f) {
        Powers a, p=e;
        for (auto j : axes) { a.push_back(p[j]); p[j]=0; }
        coefficients[a].emplace(std::move(p),c);
    }
    Z best=-1;
    for (auto& [a,g] : coefficients) {
        Z order=total_degree(a);
        while (best<0 || order<best) {
            atlas::check_deadline();
            auto quotient=atlas::primary::divides(g,h,width);
            if (!quotient) { best=order; break; }
            g=std::move(*quotient);
            ++order;
        }
    }
    return best;
}

// Two pullbacks can have equal orders while their initial forms cancel.
// Test differences of quadratic monomials only within each order group.
// The first entries fix the groups, so equal vectors always compare the
// very same functions of the original coordinates.
std::vector<Z> face_orders(const atlas::local::Basis& maps, const Key& axes,
                           const atlas::local::Polynomial& branch) {
    using namespace atlas::local;
    const unsigned width=maps.size();
    std::vector<Z> orders;
    for (const auto& f : maps) orders.push_back(face_order(f,axes,branch,width));
    std::map<Z,Basis> groups;
    for (unsigned i=0;i<width;++i) for (unsigned j=0;j<=i;++j) {
        auto& group=groups[orders[i]+orders[j]];
        auto product=atlas::primary::multiply(maps[i],maps[j]);
        for (const auto& previous : group) {
            Polynomial difference=product;
            for (const auto& [e,c] : previous)
                if ((difference[e]-=c)==0) difference.erase(e);
            orders.push_back(face_order(difference,axes,branch,width));
        }
        group.push_back(std::move(product));
    }
    return orders;
}

// Witness the different components of a split face even when no one
// chart owns the whole cut. Only use ordinary ambient opens with a
// rational point of the cut and a unique simple linear branch there.
bool separated_by_orders(const Value& charts, const Names& labels, const Key& face,
                         unsigned extra, unsigned n, unsigned width) {
    using namespace atlas::local;
    namespace ideal = atlas::primary;
    if (charts.empty() || width>8 || !atlas::certificate::enabled()) return false;
    std::set<std::vector<Z>> signatures;
    Names coordinates;
    try {
        ideal::CertificateBudget budget(16384);
        for (const auto& chart : charts) {
            atlas::check_deadline();
            if (chart["width"].asUInt()!=width || chart["maps"].size()!=width || chart["ambient"].size()!=1 ||
                chart["theta"].asInt()>=0 || chart["coordinates"].size()!=width) continue;
            std::map<std::string,const Value*> ideals;
            for (const auto& row : chart["components"])
                if (!row[2].asBool()) ideals.emplace(row[0].asString(),&row[1]);
            if (!ideals.count(labels[extra])) continue;
            Key axes;
            Basis cut;
            for (auto j : face) {
                auto it=ideals.find(labels[j]);
                if (it==ideals.end() || it->second->size()!=1) break;
                auto f=decode_row((*it->second)[0].asString(),width);
                if (f.size()!=1 || max_total_degree(f)!=1) break;
                const auto& e=f.begin()->first;
                const auto axis=std::find(e.begin(),e.end(),1)-e.begin();
                if (std::find(axes.begin(),axes.end(),axis)!=axes.end()) break;
                axes.push_back(axis);
                cut.push_back(std::move(f));
            }
            if (axes.size()!=face.size()) continue;
            auto section=decode_row(chart["ambient"][0].asString(),width);
            for (auto it=section.begin();it!=section.end();) {
                if (std::any_of(axes.begin(),axes.end(),[&](auto j){return it->first[j]!=0;}))
                    it=section.erase(it);
                else ++it;
            }
            if (section.empty() || section.size()>64 || max_total_degree(section)>16) continue;
            for (const auto& row : *ideals.at(labels[extra])) cut.push_back(decode_row(row.asString(),width));
            for (const auto& row : chart["owned"]) cut.push_back(decode_row(row.asString(),width));
            if (coordinates.empty()) coordinates=names(chart["coordinates"]);
            if (coordinates!=names(chart["coordinates"])) continue;
            Basis maps;
            for (const auto& row : chart["maps"]) {
                auto f=decode_row(row.asString(),width);
                if (f.empty() || f.size()>64 || max_total_degree(f)>256) break;
                maps.push_back(std::move(f));
            }
            if (maps.size()!=width) continue;
            const auto factors=ideal::factors(section,width);
            for (const auto& [branch,m] : factors) {
                if (m!=1 || max_total_degree(branch)!=1) continue;
                cut.push_back(branch);
                const auto point=ideal::reduced(cut,width,true);
                cut.pop_back();
                if (atlas::finite_section::box_size(point,width)!=1) continue;
                auto contains=[&](const Value& rows) {
                    for (const auto& row : rows)
                        if (!ideal::member_lex(decode_row(row.asString(),width),point)) return false;
                    return true;
                };
                const auto& holes=chart["holes"];
                if (std::any_of(holes.begin(),holes.end(),contains)) continue;
                if (std::any_of(factors.begin(),factors.end(),[&](const auto& other) {
                        return other.first!=branch && ideal::member_lex(other.first,point);
                    })) continue;
                signatures.insert(face_orders(maps,axes,branch));
                if (signatures.size()==n) return true;
            }
        }
    } catch (const std::runtime_error&) {
        // An optional witness can always defer to exact gluing.
    }
    return false;
}

// Each inclusion of strata gives a Galois-equivariant map on their
// geometric components. A transitive target forces equal fibre sizes.
// Between orbits of the same size the map is therefore a bijection.
void match_conjugate_components(Intersections& data, const Value& request) {
    const auto& witnesses = request["projection_charts"];
    if (request["marked"].asBool() || !data.split.empty() ||
        (data.transitive.empty() && witnesses.empty())) return;
    const auto dimension = request["dimension"].asInt() - int(request["intrinsic"].asBool());
    std::map<Key, unsigned> sizes, matched;
    std::set<Key> nonterminal, products;
    for (const auto& [key, count] : data.counts) {
        if (key.empty() || int(key.size()) > dimension || count.isNull()) return;
        const Z n(count.asString());
        if (n <= 0 || !n.fits_uint_p()) return;
        sizes[key] = static_cast<unsigned>(n.get_ui());
        if (key.size() > 1)
            for (size_t j = 0; j < key.size(); ++j) nonterminal.insert(without(key, j));
    }
    // Choose compatible numberings along a spanning forest. Every remaining
    // inclusion carries a potentially nontrivial permutation.
    using Link = std::pair<Key, Key>;
    std::map<Key, Key> parent;
    auto root = [&](Key key) {
        parent.emplace(key, key);
        while (parent.at(key) != key) {
            parent.at(key) = parent.at(parent.at(key));
            key = parent.at(key);
        }
        return key;
    };
    // Store just four link indices per square, even in high codimension.
    // Index zero denotes a link already numbered by the forest.
    std::map<Link, size_t> uncertain;
    std::vector<std::array<size_t, 4>> squares;
    auto link = [&](const Key& cut, const Key& face) -> size_t {
        auto it = uncertain.find({cut, face});
        return it == uncertain.end() ? 0 : it->second;
    };
    // All projections together share a deadline. An uncertified link
    // discards this tentative numbering and leaves exact gluing available.
    std::optional<atlas::DeadlineScope> timer;
    if (!witnesses.empty()) timer.emplace(std::chrono::steady_clock::now()+std::chrono::milliseconds(120));
    auto transitive = data.transitive;
    for (const auto& cut : data.by_codimension()) {
        const unsigned n = sizes.at(cut);
        if (cut.size() == 1) {
            if (n > 1 && transitive.count(cut)) matched[cut] = n;
            continue;
        }
        if (data.intrinsic && cut.size()==2 && !nonterminal.count(cut) && !witnesses.empty()) {
            const Key a{cut[0]}, b{cut[1]};
            if (!sizes.count(a) || !sizes.count(b)) return;
            const unsigned left=sizes.at(a), right=sizes.at(b);
            if (left>1 && right>1 && n%left==0 && n/left==right &&
                separated_by_projection(witnesses,data.labels,a,cut[1],n,right)) {
                products.insert(cut);
                matched[a]=left;
                matched[b]=right;
                continue;
            }
        }
        std::vector<Key> faces;
        bool transitive_face = false;
        for (size_t j = 0; j < cut.size(); ++j) {
            Key face = without(cut, j);
            auto it = sizes.find(face);
            if (it == sizes.end()) return;
            const unsigned k = it->second;
            if (k == 1) continue;
            if (n % k) return;
            if (transitive.count(face)) transitive_face = true;
            else if (n!=k || (!separated_by_projection(witnesses,data.labels,face,cut[j],n) &&
                     !(data.intrinsic && separated_by_orders(witnesses,data.labels,face,cut[j],n,dimension+1)))) return;
            matched[face] = k;
            faces.push_back(std::move(face));
        }
        if (faces.empty()) continue;
        // A terminal stratum with a single split face can be numbered in
        // equal batches. Further cuts could distinguish members of a batch.
        if (faces.size() == 1 && !nonterminal.count(cut) && n != sizes.at(faces.front())) continue;
        if (transitive_face && data.several_orbits.count(cut)) return;
        for (const auto& face : faces) {
            if (sizes.at(face) != n) return;
            const auto a = root(cut), b = root(face);
            if (a == b) uncertain.emplace(Link{cut, face}, uncertain.size() + 1);
            else parent[b] = a;
        }
        // A bijection to a transitive face proves transitivity here too.
        if (transitive_face) transitive.insert(cut);
        for (size_t i = 0; i < faces.size(); ++i)
            for (size_t j = 0; j < i; ++j) {
                const auto& a = faces[i];
                const auto& b = faces[j];
                Key common;
                std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(common));
                if (!common.empty() && sizes.at(common) == n)
                    squares.push_back({link(cut,a), link(cut,b), link(a,common), link(b,common)});
            }
    }
    // Both paths through a square land in the same component of the
    // common face. Three identity maps force the fourth. Each successful
    // pass removes a link. Leave all unresolved cycles to exact gluing.
    size_t remaining = uncertain.size(), before;
    std::vector<bool> known(remaining+1);
    known[0] = true;
    do {
        before = remaining;
        for (const auto& square : squares) {
            size_t missing = 0;
            for (size_t id : square) {
                if (known[id]) continue;
                if (missing) { missing = 0; break; }
                missing = id;
            }
            if (missing) {
                known[missing] = true;
                --remaining;
            }
        }
    } while (remaining && remaining < before);
    if (!remaining) {
        data.matched = std::move(matched);
        data.products = std::move(products);
    }
}

// Does the union of the proposed divisors cover the intersection on every
// owned origin fibre? Test the complement as a locally closed ideal locus.
std::optional<bool> meets_fibre(const Value& charts, const Names& intersection, const Names& cover) {
    bool unknown = false;
    for (const auto& chart : charts) {
        std::map<std::string, Names> ideals;
        for (const auto& component : chart["components"])
            if (!component[2].asBool()) ideals.emplace(component[0].asString(), names(component[1]));
        if (!std::all_of(intersection.begin(), intersection.end(), [&](const auto& label) { return ideals.count(label); }))
            continue;
        Names equations = names(chart["ambient"]);
        auto add = [&](const Names& rows) { equations.insert(equations.end(), rows.begin(), rows.end()); };
        add(names(chart["owned"]));
        for (const auto& label : intersection) add(ideals.at(label));
        std::vector<Names> removed;
        for (const auto& hole : chart["holes"]) removed.push_back(names(hole));
        for (const auto& label : cover)
            if (auto it = ideals.find(label); it != ideals.end()) removed.push_back(it->second);
        std::ostringstream wire;
        wire << "open_locus " << chart["width"].asUInt() << " " << equations.size() << " " << removed.size();
        for (const auto& hole : removed) wire << " " << hole.size();
        wire << "\n";
        for (const auto& row : equations) wire << row << "\n";
        for (const auto& hole : removed) for (const auto& row : hole) wire << row << "\n";
        const auto input = wire.str();
        std::unique_ptr<char, decltype(&atlas_groebner_release)> answer(
            atlas_ideal(input.data(), input.size()), atlas_groebner_release);
        if (answer && std::string_view(answer.get()) == "yes\n") return true;
        if (!answer || std::string_view(answer.get()) != "no\n") unknown = true;
    }
    if (unknown) return {};
    return false;
}

void certify_relative_intersections(Intersections& data, const Value& charts) {
    // The embedded crossing check makes E_J smooth near the fibre F, so the
    // components of its germ along F are disjoint: they are the connected
    // components of the trace of E_J on F, even when E_J extends off it. A
    // divisor k for which the components of E_(J+k) are counted cuts the
    // trace in those components, each of them connected and inside one
    // component of E_J. When such divisors cover the trace (meets_fibre),
    // the components of E_J are the classes of all those pieces under
    // "they meet". Two pieces of one k are disjoint, and pieces of k and k'
    // meet in E_(J+k+k'), whose presence among the counts says that it has
    // a point over the fibre. The counts determine the classes when a k
    // with several pieces meets no other k: its pieces are classes of their
    // own, and the k with one piece are joined through the E_(J+k+k').
    auto strata = data.ordered;
    std::stable_sort(strata.begin(), strata.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    for (const auto& key : strata) {
        if (!data.counts.at(key).isNull()) continue;
        std::vector<std::pair<unsigned, unsigned>> witnesses;
        bool determined = true;
        for (const auto& [face, count] : data.counts) {
            if (face.size() != key.size()+1 || count.isNull()) continue;
            Key difference;
            std::set_difference(face.begin(), face.end(), key.begin(), key.end(), std::back_inserter(difference));
            if (difference.size() != 1) continue;
            const Z pieces(count.asString());
            if (pieces <= 0) continue;
            if (!pieces.fits_uint_p()) determined = false;
            else witnesses.emplace_back(difference.front(), static_cast<unsigned>(pieces.get_ui()));
        }
        if (!determined || witnesses.empty()) continue;
        std::vector<size_t> root(witnesses.size());
        for (size_t i = 0; i < root.size(); ++i) root[i] = i;
        auto find = [&](size_t i) {
            while (root[i] != i) i = root[i] = root[root[i]];
            return i;
        };
        Key cover, single;
        for (size_t a = 0; a < witnesses.size(); ++a) {
            cover.push_back(witnesses[a].first);
            if (witnesses[a].second == 1) single.push_back(witnesses[a].first);
            for (size_t b = a+1; b < witnesses.size(); ++b) {
                auto overlap = key;
                overlap.push_back(witnesses[a].first);
                overlap.push_back(witnesses[b].first);
                std::sort(overlap.begin(), overlap.end());
                if (!data.counts.count(overlap)) continue;
                if (witnesses[a].second != 1 || witnesses[b].second != 1) determined = false;
                else root[find(a)] = find(b);
            }
        }
        // The divisors with one piece may cover the trace by themselves:
        // when they are all joined, E_J has one component whatever the
        // other divisors cut on it.
        bool joined = !single.empty();
        size_t first = witnesses.size();
        for (size_t i = 0; i < witnesses.size() && joined; ++i) {
            if (witnesses[i].second != 1) continue;
            if (first == witnesses.size()) first = i;
            joined = find(i) == find(first);
        }
        if (joined && !meets_fibre(charts, data.vertices(key), data.vertices(single)).value_or(true)) {
            data.counts[key] = "1";
            continue;
        }
        if (!determined || (single.size() == cover.size() && joined)) continue;
        if (meets_fibre(charts, data.vertices(key), data.vertices(cover)).value_or(true)) continue;
        unsigned total = 0;
        std::map<size_t, unsigned> classes;
        std::map<unsigned, std::vector<unsigned>> member;
        for (size_t i = 0; i < witnesses.size(); ++i) {
            const auto& [witness, pieces] = witnesses[i];
            auto& parts = member[witness];
            if (pieces == 1) {
                const auto [found, fresh] = classes.emplace(find(i), total+1);
                if (fresh) ++total;
                parts.push_back(found->second);
            } else
                for (unsigned piece = 0; piece < pieces; ++piece) parts.push_back(++total);
        }
        data.counts[key] = std::to_string(total);
        if (total > 1) data.split[key] = std::move(member);
    }
}

// The first exceptional divisor is a projective bundle over a polynomial
// graph. Blowing up one rational point on it preserves irreducibility and
// cuts the new exceptional projective space in its tangent hyperplane.
// The independent fibre test must see that intersection. Only centres from
// the actual construction, or from its verified reconstruction, enter here.
Value graph_then_point(const Value& r) {
    const auto& steps = r["steps"];
    const int n = r["dimension"].asInt();
    if (!atlas::certificate::enabled() || steps.size() != 2 || n < 2 || n > 8) return {};
    Names labels;
    for (unsigned i = 0; i < 2; ++i) {
        const auto& step = steps[i];
        if (step["center_charts"].size() != 1) return {};
        const auto& chart = step["center_charts"][0];
        const auto coords = names(chart["coordinates"]);
        const auto& ideal = chart["ideal"];
        if (coords.size() != size_t(n) || chart["history"].size() != i || ideal.size() < 2 ||
            ideal.size() > coords.size() || (i ? ideal.size() != coords.size() : ideal.size() == coords.size()) ||
            step["dimension"].asInt() != n-static_cast<int>(ideal.size())) return {};
        atlas::local::Basis equations;
        for (const auto& row : ideal) {
            const auto text = row.asString();
            if (text.size() > 256) return {};
            equations.push_back(atlas::local::parse_expression(coords, text));
        }
        if (!atlas::local::polynomial_graph(equations, coords.size())) return {};
        labels.push_back(step["id"].asString());
    }
    std::sort(labels.begin(), labels.end());
    if (labels[0].empty() || labels[0] == labels[1]) return {};
    if (!meets_fibre(r["charts"], labels, {}).value_or(false)) return {};
    Value result;
    result["vertices"] = Value(Json::arrayValue);
    for (const auto& label : labels) {
        Value vertex;
        vertex["id"] = label;
        vertex["dimension"] = n-1;
        result["vertices"].append(vertex);
    }
    result["cells"] = Value(Json::arrayValue);
    result["cells"].append(cell("C"+join(labels,"-")+".1", labels, labels));
    result["convention"] = "Ambient exceptional divisor in the germ over the origin over Qbar.";
    result["status"] = "complete";
    return result;
}

// On a surface, matched orbits meet bijectively. A single rational orbit
// opposite an unsplit component has equal multiplicity at each endpoint.
Value boundary(const Value& request, const Intersections& data) {
    bool intrinsic = request["intrinsic"].asBool();
    int dimension = request["dimension"].asInt() - int(intrinsic);
    Value result;
    result["dimension"] = dimension;
    result["vertices"] = Value(Json::arrayValue);
    std::vector<Names> ids(data.labels.size());
    for (unsigned j=0; j<data.labels.size(); ++j) {
        const auto& name = data.labels[j];
        const auto& row = data.counts.at(Key{j});
        Z count = row.isNull() ? 0 : Z(row.asString());
        if ((intrinsic && count>1) || data.divided(Key{j}))
            for (Z i=1; i<=count; ++i) ids[j].push_back(name+"."+i.get_str());
        else ids[j].push_back(name);
        for (const auto& id : ids[j]) {
            Value vertex;
            vertex["id"] = id;
            vertex["dimension"] = dimension-1;
            result["vertices"].append(vertex);
        }
    }
    if (!intrinsic || dimension>2) {
        const auto ordinary = data.cells();
        result["edges"] = ordinary["edges"]; result["reason"] = ordinary["reason"];
        return result;
    }
    result["edges"] = Value(Json::arrayValue);
    result["reason"] = Value();
    for (unsigned j=0; j<data.labels.size(); ++j) if (data.counts.at(Key{j}).isNull()) {
        result["reason"] = "The number of components of "+data.labels[j]+" was not determined.";
        return result;
    }
    for (const auto& key : data.ordered) {
        if (key.size()!=2) continue;
        unsigned a=key[0], b=key[1], split=ids[a].size()>1 ? a : b;
        const Z pairs=Z(ids[a].size())*ids[b].size();
        const auto& row = data.counts.at(key);
        Z count=row.isNull() ? 0 : Z(row.asString());
        if (data.matched.count({a}) && data.matched.count({b}) && !data.products.count(key)) {
            for (size_t i = 0; i < ids[a].size(); ++i) {
                const auto& u = ids[a][i];
                const auto& v = ids[b].at(i);
                result["edges"].append(cell("C"+u+"-"+v+".1",{u,v},{u,v}));
            }
            continue;
        }
        if (row.isNull() || count%pairs!=0 || (pairs>1 && !data.products.count(key) && ((ids[a].size()>1 && ids[b].size()>1) ||
                (!data.transitive.count({split}) && !data.matched.count({split})) || request["marked"].asBool()))) {
            result["reason"] = "The incidences between the components of "+data.labels[a]+" and "+data.labels[b]+
                               " were not determined.";
            break;
        }
        Z multiplicity = count/pairs;
        for (const auto& u : ids[a]) for (const auto& v : ids[b]) for (Z i=1; i<=multiplicity; ++i) {
            auto label = "C"+u+"-"+v+"."+i.get_str();
            result["edges"].append(cell(label,{u,v},{u,v}));
        }
    }
    return result;
}

struct Graph {
    Names labels;
    std::map<std::string,size_t> indices;
    std::vector<std::map<size_t,unsigned>> edges;
    std::vector<std::vector<unsigned>> degrees;
    bool graph = true;
    explicit Graph(const Value& input) {
        for (const auto& v : input["vertices"]) {
            auto label = v["id"].asString();
            indices[label] = labels.size();
            labels.push_back(label);
        }
        edges.resize(labels.size());
        for (const auto& c : input["cells"]) {
            const auto& v = c["vertices"];
            if (v.size()!=2 || c.get("dimension",1).asInt()!=1) { graph=false; return; }
            auto a=indices.at(v[0].asString()), b=indices.at(v[1].asString());
            ++edges[a][b];
            ++edges[b][a];
        }
        for (const auto& neighbors : edges) {
            std::vector<unsigned> values;
            for (const auto& [key,n] : neighbors) values.push_back(n);
            std::sort(values.begin(),values.end());
            degrees.push_back(std::move(values));
        }
    }
    unsigned multiplicity(size_t a, size_t b) const {
        auto it = edges[a].find(b);
        return it==edges[a].end() ? 0 : it->second;
    }
};
bool branch(const std::string& name,const std::string& parent) {
    if (name==parent) return true;
    auto prefix=parent+".";
    return name.size()>prefix.size() && name.compare(0,prefix.size(),prefix)==0 &&
        std::all_of(name.begin()+prefix.size(),name.end(),[](unsigned char c){return std::isdigit(c);});
}

Value aliases(const Value& old, const Value& found) {
    Graph source(old), target(found);
    const size_t n=source.labels.size();
    if (!source.graph || !target.graph || n!=target.labels.size()) return Value();
    std::vector<std::vector<size_t>> candidates(n);
    for (size_t i=0; i<n; ++i) {
        auto name=source.labels[i];
        auto same=target.indices.find(name);
        if (same!=target.indices.end()) { candidates[i]={same->second}; continue; }
        const auto& vertex=old["vertices"][Json::UInt(i)];
        auto parents=names(vertex["ambient_components"]);
        if (parents.empty() && vertex.isMember("ambient_divisor")) parents.push_back(vertex["ambient_divisor"].asString());
        if (parents.empty() && !name.empty() && (name.back()=='u' || name.back()=='v')) parents.push_back(name.substr(0,name.size()-1));
        for (const auto& [other,j] : target.indices) for (const auto& p : parents)
            if (branch(other,p)) { candidates[i].push_back(j); break; }
        if (candidates[i].empty()) return Value();
    }
    std::vector<size_t> chosen(n,n);
    std::vector<bool> used(n);
    if (old["cells"].empty() && found["cells"].empty()) {
        std::map<std::vector<size_t>,std::vector<size_t>> groups;
        for (size_t i=0; i<n; ++i) groups[candidates[i]].push_back(i);
        for (const auto& [targets,keys] : groups) {
            if (keys.size()!=targets.size()) return Value();
            for (size_t i=0; i<keys.size(); ++i) {
                if (used[targets[i]]) return Value();
                chosen[keys[i]]=targets[i];
                used[targets[i]]=true;
            }
        }
    } else {
        std::function<bool(size_t)> match = [&](size_t matched) {
            if (matched==n) return true;
            size_t key=n, best=0;
            for (size_t i=0; i<n; ++i) if (chosen[i]==n) {
                size_t adjacent=0;
                for (const auto& [j,count] : source.edges[i]) adjacent += chosen[j]!=n;
                if (key==n || candidates[i].size()<candidates[key].size() ||
                    (candidates[i].size()==candidates[key].size() && adjacent>best)) { key=i; best=adjacent; }
            }
            for (auto target_id : candidates[key]) {
                if (used[target_id] || source.degrees[key]!=target.degrees[target_id] ||
                    source.multiplicity(key,key)!=target.multiplicity(target_id,target_id)) continue;
                bool valid=true;
                for (size_t j=0; j<n && valid; ++j) if (chosen[j]!=n)
                    valid=source.multiplicity(key,j)==target.multiplicity(target_id,chosen[j]);
                if (!valid) continue;
                chosen[key]=target_id; used[target_id]=true;
                if (match(matched+1)) return true;
                chosen[key]=n; used[target_id]=false;
            }
            return false;
        };
        if (!match(0)) return Value();
    }
    Value result(Json::objectValue);
    for (size_t i=0;i<n;++i) result[target.labels[chosen[i]]]=source.labels[i];
    return result;
}

Value binomial_layout(const Value& request) {
    std::map<int,unsigned> counts, positions, ray_names;
    const auto& pieces=request["pieces"];
    for (const auto& piece : pieces) if (piece[0].size()==1) ++counts[piece[0][0].asInt()];
    unsigned next=1;
    for (const auto& ray : request["exceptional"]) ray_names.emplace(ray.asInt(),next++);
    Names ids;
    unsigned cells=0;
    Value out(Json::arrayValue);
    for (const auto& piece : pieces) {
        const auto& subset=piece[0];
        Value record;
        record["generic_zero_rays"]=piece[1];
        if (subset.size()==1) {
            int ray=subset[0].asInt();
            const auto serial=++positions[ray];
            std::string id="E"+std::to_string(ray_names.at(ray));
            if (counts[ray]>1) id+="."+std::to_string(serial);
            record["id"]=id;
            record["ray_index"]=ray;
            record["dimension"]=request["width"].asInt()-1-int(request["intrinsic"].asBool());
        } else {
            record["id"]="C"+std::to_string(++cells);
            record["dimension"]=subset.size()-1;
            for (unsigned i=2; i<=3; ++i) {
                Names list;
                for (const auto& id : piece[i]) list.push_back(ids.at(id.asUInt()));
                record[i==2 ? "vertices" : "faces"]=array(list);
            }
        }
        ids.push_back(record["id"].asString());
        out.append(std::move(record));
    }
    return out;
}

// Identify common free axes from coordinate/fibre supports. An axis must be
// the sole identical input coordinate and absent from every other equation.
Value product_axes(const Value& charts, int dimension) {
    std::set<std::string> free;
    bool first=true;
    for (const auto& chart : charts) {
        if (chart["coordinates"].size()!=unsigned(dimension)) return Value();
        auto dependencies=names(chart["dependencies"]);
        std::set<std::string> blocked(dependencies.begin(),dependencies.end()), possible, keys;
        for (const auto& map : chart["coordinates"]) {
            auto key=map[0].asString();
            if (!keys.insert(key).second) return Value();
            if (map[1].isNull()) continue;
            auto axis=map[1].asString();
            if (blocked.count(axis)) continue;
            bool in_fibre=false, appears_elsewhere=false;
            for (const auto& f : chart["fibre"]) {
                if (!f[0].isNull() && f[0].asString()==axis) {in_fibre=true; continue;}
                for (const auto& name : f[1]) if (name.asString()==axis) appears_elsewhere=true;
            }
            for (const auto& g : chart["coordinates"]) if (g[0]!=map[0])
                for (const auto& name : g[2]) if (name.asString()==axis) appears_elsewhere=true;
            if (in_fibre && !appears_elsewhere) possible.insert(key);
        }
        if (first) {free=std::move(possible); first=false;}
        else {
            std::set<std::string> both;
            std::set_intersection(free.begin(),free.end(),possible.begin(),possible.end(),std::inserter(both,both.end()));
            free=std::move(both);
        }
        if (free.empty()) return Value();
    }
    if (dimension-static_cast<int>(free.size())<2) return Value();
    return array(Names(free.begin(),free.end()));
}

Value product_projection(const Value& request) {
    std::set<int> directions;
    for (const auto& axis : request["axes"]) directions.insert(axis.asInt());
    Value kept(Json::arrayValue);
    const auto& images = request["images"];
    for (Json::ArrayIndex i = 0; i < images.size(); ++i) {
        const auto& image = images[i];
        const auto& expected = image["expected"];
        if (!expected.isNull()) {
            if (image["coordinate"] != expected) return {};
        } else {
            for (const auto& axis : image["depends"])
                if (directions.count(axis.asInt())) return {};
            kept.append(i);
        }
    }
    return kept;
}

Value product_torus(const Value& request) {
    const auto& local=request["local"];
    const auto& base=request["base"];
    auto dimension=request["dimension"].asUInt();
    auto restrict_matrix=[&](const Value& matrix,const Value& row_indices) {
        Value result(Json::arrayValue);
        if (matrix.size()!=dimension) return Value();
        std::set<unsigned> rows,columns;
        for (const auto& j : row_indices) rows.insert(j.asUInt());
        for (const auto& j : base) columns.insert(j.asUInt());
        for (unsigned i=0; i<dimension; ++i) {
            if (matrix[i].size()!=dimension) return Value();
            Value row(Json::arrayValue);
            for (unsigned j=0; j<dimension; ++j) {
                if (rows.count(i)!=columns.count(j) && matrix[i][j].asBool()) return Value();
                if (rows.count(i) && columns.count(j)) row.append(j);
            }
            if (rows.count(i)) {
                Value slice(Json::arrayValue); slice.append(i); slice.append(std::move(row));
                result.append(std::move(slice));
            }
        }
        return result;
    };
    auto rays=restrict_matrix(request["rays"],local);
    if (rays.isNull()) return Value();
    auto linear=restrict_matrix(request["linear"],base);
    if (linear.isNull()) return Value();
    Value result(Json::arrayValue);
    result.append(std::move(rays)); result.append(std::move(linear));
    return result;
}

// The standard opens have already been reconstructed as the saturated graph
// of this ideal. A polynomial graph through the origin is affine space in
// its free coordinates. Its exceptional prime is the projectivized normal
// bundle, including when the centre is a coordinate subspace. Match its ideal
// and label on every open before using the geometric incidence of this bundle.
using Equations = std::set<atlas::local::Polynomial>;

Equations up_to_scalar(atlas::local::Basis rows) {
    Equations equations;
    for (auto& f : rows) {
        if (f.empty()) return {};
        const mpq_class scalar = f.begin()->second;
        for (auto& term : f) term.second /= scalar;
        equations.insert(std::move(f));
    }
    return equations;
}

Value coordinate_exceptional(const Value& request, bool polynomial_rows) {
    const Names base = names(request["variables"]), centre = names(request["centre"]);
    const std::set<std::string> variables(base.begin(), base.end()), generators(centre.begin(), centre.end());
    const auto& charts = request["charts"];
    if (generators.size() < 2 || generators.size() != centre.size() || charts.size() != centre.size() ||
        generators.size() > variables.size()) return {};
    Equations centre_equations;
    if (polynomial_rows) {
        // This optional certificate has a bounded sparse transport; larger
        // archives still use the full graph incidence calculation.
        if (base.size() > 16 || std::any_of(centre.begin(), centre.end(),
            [](const std::string& row) { return row.size() > 8192; })) return {};
        atlas::local::Basis basis;
        const atlas::local::Powers origin(base.size(), 0);
        for (const auto& row : centre) {
            auto equation = atlas::local::decode_row(row, base.size());
            if (equation.empty() || equation.count(origin)) return {};
            basis.push_back(std::move(equation));
        }
        if (!atlas::local::polynomial_graph(basis, base.size())) return {};
        centre_equations = up_to_scalar(std::move(basis));
    } else if (!std::includes(variables.begin(), variables.end(), generators.begin(), generators.end())) {
        return {};
    }
    std::string label;
    for (const auto& chart : charts) {
        const auto& boundary = chart["exceptional"];
        if (boundary.size() != 1) return {};
        const auto& component = boundary[0];
        const Names equations = names(component["ideal"]);
        if (std::set<std::string>(equations.begin(), equations.end()) != generators) {
            // The exceptional prime may use monic grevlex generators while
            // the original projective centre has monic lex generators.
            if (!polynomial_rows || equations.size() != centre.size()) return {};
            atlas::local::Basis basis;
            for (const auto& row : equations) {
                if (row.size() > 8192) return {};
                basis.push_back(atlas::local::decode_row(row, base.size()));
            }
            if (up_to_scalar(std::move(basis)) != centre_equations) return {};
        }
        const auto id = component["id"].asString();
        if (id.size() < 2 || id.front() != 'E' ||
            !std::all_of(id.begin()+1, id.end(), [](char c) { return c >= '0' && c <= '9'; }) ||
            (!label.empty() && id != label)) return {};
        label = id;
    }
    return label;
}

Value execute(const Value& r) {
    const auto op=r["operation"].asString();
    if (op=="dimension") return r["ambient"].asInt() - r["removed"].asInt();
    if (op=="product_dimensions") {
        Value result(Json::arrayValue);
        for (const auto& x : r["base"]) result.append(x.asInt()+r["free"].asInt());
        return result;
    }
    if (op=="binomial_layout") return binomial_layout(r);
    if (op=="product_axes") return product_axes(r["charts"],r["dimension"].asInt());
    if (op=="product_projection") return product_projection(r);
    if (op=="product_torus") return product_torus(r);
    if (op=="coordinate_exceptional") return coordinate_exceptional(r, false);
    if (op=="polynomial_graph_exceptional") return coordinate_exceptional(r, true);
    if (op=="cells") return Intersections(r).cells();
    if (op=="graph_then_point") return graph_then_point(r);
    if (op=="boundary") {
        Intersections data(r);
        if (!r["charts"].empty()) certify_relative_intersections(data, r["charts"]);
        match_conjugate_components(data, r);
        return boundary(r, data);
    }
    if (op=="aliases") return aliases(r["old"],r["found"]);
    throw std::invalid_argument("Unknown atlas incidence operation.");
}
}
extern "C" const char* atlas_incidence(const char* input) { return atlas::sparse_json::invoke(input,execute); }

extern "C" int atlas_coordinate_exceptional_abi() noexcept { return 1; }

extern "C" int atlas_polynomial_graph_exceptional_abi() noexcept { return 1; }
extern "C" int atlas_graph_then_point_abi() noexcept { return 1; }
