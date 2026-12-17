// Count exceptional intersections on the owned part of one affine chart.
// The projective chart's fibre, closed ownership equations and holes are distinct.
#include "component_projection.hpp"
#include "chart_kernel_rows.hpp"
#include "finite_section.hpp"
#include "groebner.hpp"
#include "local_io.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"
#include "quotient_ring.hpp"
#include "rational_sparse_json.hpp"
#include <algorithm>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>

extern "C" char* atlas_ideal(const char*,size_t) noexcept;
extern "C" void atlas_groebner_release(char*) noexcept;

namespace atlas::owned_incidence {
namespace {
using namespace local;
using V=Json::Value;
using Rows=std::vector<std::string>;
struct Unsupported {};

Rows strings(const V& list) {
    if (!list.isArray()) throw std::invalid_argument("Expected chart ideal rows.");
    Rows rows;
    for (const auto& item:list) rows.push_back(item.asString());
    return rows;
}
Rows append(Rows a,const Rows& b) { a.insert(a.end(),b.begin(),b.end());return a; }

// Reuse the packed chart verifier's precise semantics for projection to a plane,
// Euler counts and punctured loci. Its sparse row protocol is internal to C++.
std::string packed(const std::string& header,const Rows& rows) {
    std::string wire=header+"\n";
    for (const auto& row:rows) wire+=row+"\n";
    std::unique_ptr<char,decltype(&atlas_groebner_release)> out(atlas_ideal(wire.data(),wire.size()),atlas_groebner_release);
    if (!out) throw Unsupported{};
    return out.get();
}

// Restricting a divisor to the smooth strict transform can leave a
// multiple of a smooth branch. Adjoining x whenever x^m is in the ideal
// preserves its support. The caller still checks all crossings.
Basis support_axes(const Basis& basis) {
    Basis extra;
    for (const auto& f:basis) {
        if (f.size()!=1) continue;
        auto e=f.begin()->first;
        auto it=std::find_if(e.begin(),e.end(),[](const auto& k){return k>1;});
        if (it==e.end() || total_degree(e)!=*it) continue;
        *it=1;
        extra.push_back({{std::move(e),1}});
    }
    return extra;
}

struct Chart {
    size_t width;
    int dimension;
    Rows ambient,fibre,owned,all_holes;
    std::vector<Rows> removed,labels;
    std::vector<bool> coordinate;
    std::string hole_sizes;
    std::optional<mpz_class> field_degree;
    bool flat_ambient;
    bool retry=false;
    std::vector<V> result;
    std::map<std::string,Polynomial> polys;

    explicit Chart(const V& q) : width(q["width"].asUInt()),dimension(q["dimension"].asInt()),
        ambient(strings(q["ambient"])),fibre(strings(q["fibre"])),owned(append(fibre,strings(q["region"]))),
        flat_ambient(false) {
        if (!width || dimension<0 || static_cast<size_t>(dimension)>width) throw Unsupported{};
        if (!q["degree"].isNull()) {
            field_degree=mpz_class(q["degree"].asString(),10);
            if (*field_degree<=0) throw std::invalid_argument("Invalid marked field degree.");
            flat_ambient=ambient.size()==1 && decode(ambient)==decode({q["relation"].asString()});
        }
        for (const auto& values:q["holes"]) {
            auto ideal=strings(values);
            hole_sizes+=" "+std::to_string(ideal.size());all_holes=append(std::move(all_holes),ideal);
            removed.push_back(std::move(ideal));
        }
        for (const auto& item:q["labels"]) {
            labels.push_back(strings(item));
            bool axis=false;
            if (flat_ambient && labels.back().size()==1) {
                const auto equations=decode(labels.back());
                if (equations.size()==1 && equations[0].size()==1) {
                    const auto& [e,c]=*equations[0].begin();
                    axis=c==1 && e.back()==0 && std::accumulate(e.begin(),e.end(),mpz_class(0))==1;
                }
            }
            coordinate.push_back(axis);
        }
    }

    Basis decode(const Rows& rows) {
        Basis answer;
        for (const auto& row:rows) {
            auto [it,fresh]=polys.try_emplace(row);
            if (fresh) it->second=decode_row(row,width);
            if (!it->second.empty()) answer.push_back(it->second);
        }
        return answer;
    }

    bool present(const Rows& equations) {
        if (width>MAX_VARIABLES) throw Unsupported{};
        const auto header="open_locus "+std::to_string(width)+" "+std::to_string(equations.size())+" "+
            std::to_string(removed.size())+hole_sizes;
        auto value=packed(header,append(equations,all_holes));
        if (value=="yes\n") return true;
        if (value=="no\n") return false;
        throw Unsupported{};
    }
    bool contains(const Basis& basis,const Rows& rows) {
        for (const auto& p:decode(rows)) if (!primary::member_lex(p,basis)) return false;
        return true;
    }
    bool owns(const Basis& basis) {
        if (!contains(basis,owned)) return false;
        return std::none_of(removed.begin(),removed.end(),[&](const auto& hole){return contains(basis,hole);});
    }

    // Dropping independent graph coordinates leaves a finite scheme times
    // affine space if the remaining equations involve only finitely many
    // points in their active coordinates. A rational prime of the finite
    // scheme contributes its field degree in geometric components.
    bool finite_graph(const Basis& basis,const Basis& graph,int d,const std::vector<size_t>& order,V& item) {
        if (graph.size()!=width-static_cast<size_t>(d)) return false;
        const auto residual=quotient_ring::unresolved_graph_rows(graph,width);
        if (residual.empty()) return false;
        std::set<size_t> axes;
        for (auto j:residual) for (const auto& [e,c]:graph[j])
            for (size_t i=0;i<width;++i) if (e[i]) axes.insert(i);
        if (axes.size()!=residual.size()) return false;
        Basis finite;
        for (auto j:residual) {
            auto& g=finite.emplace_back();
            for (const auto& [e,c]:graph[j]) {
                Powers p;
                for (auto k:axes) p.push_back(e[k]);
                g.emplace(std::move(p),c);
            }
        }
        const auto length=finite_section::box_size(finite,axes.size());
        // Beyond the decomposition budget we can still count points
        // without factoring. Every sheet has dimension d. Count them
        // all if owned, or none if the closed region cuts each one in
        // smaller dimension. Partial ownership needs the general route.
        if (length>32 && length<=256 && removed.empty()) {
            if (contains(basis,owned)) {
                const auto roots=finite_section::geometric_size(finite,axes.size());
                if (!roots) return false;
                item["here"]=roots.get_str();
                return true;
            }
            auto closed=decode(owned);
            closed.insert(closed.end(),basis.begin(),basis.end());
            if (primary::dimension_lex(primary::reduced(closed,width,true),width)<d) {
                item["here"]=item["rational"]="0";
                return true;
            }
        }
        if (length<2 || length>32) return false;
        const auto orbits=primary::decompose(finite,axes.size(),true);
        if (orbits.empty()) return false;
        mpz_class geometric=0,rational=0;
        for (const auto& orbit:orbits) {
            const auto degree=finite_section::box_size(orbit.prime,axes.size());
            if (!degree) return false;
            Basis section=basis;
            for (const auto& f:orbit.prime) {
                auto& g=section.emplace_back();
                for (const auto& [e,c]:f) {
                    Powers p(width);
                    auto it=e.begin();
                    for (auto k:axes) p[order[k]]=*it++;
                    g.emplace(std::move(p),c);
                }
            }
            if (owns(primary::reduced(section,width,true))) {
                geometric+=degree;
                ++rational;
            }
        }
        item["here"]=geometric.get_str();
        item["rational"]=rational.get_str();
        return true;
    }

    bool count_finite_graph(const Basis& basis,int d,V& item) {
        if (field_degree || basis.size()<2) return false;
        std::vector<size_t> order(width);
        std::iota(order.begin(),order.end(),0);
        if (finite_graph(basis,basis,d,order,item)) return true;
        // A graph solved over a number field may be hidden by lex order.
        // Move a nonlinear univariate relation to the last coordinate.
        for (const auto& row:basis) {
            if (row.empty()) continue;
            const auto& head=row.rbegin()->first;
            const auto first=std::find_if(head.begin(),head.end(),[](const auto& e){return e!=0;});
            if (first==head.end() || *first<2) continue;
            const size_t axis=first-head.begin();
            if (axis+1==width || !std::all_of(row.begin(),row.end(),[&](const auto& term) {
                    return total_degree(term.first)==term.first[axis];
                })) continue;
            auto attempt=[&]() {
                const auto graph=finite_section::permute(basis,order);
                return finite_graph(basis,primary::reduced(graph,width,true),d,order,item);
            };
            std::swap(order[axis],order.back());
            if (attempt()) return true;
            // Preserve the order of the other variables as a second
            // choice, since the free axis can precede the graph pivot.
            if (axis+2==width) return false;
            std::rotate(order.begin()+axis,order.begin()+axis+1,order.end()-1);
            return attempt();
        }
        return false;
    }

    // Drop the independently solved graph coordinates. If a single equation
    // remains, the component test is the product with its hypersurface.
    // No eliminated variable can occur in another graph row or in the residual.
    bool count_hypersurface(const Basis& basis,int d,V& item) {
        if (basis.size()!=width-static_cast<size_t>(d) || basis.empty()) return false;
        const auto residual=quotient_ring::unresolved_graph_rows(basis,width);
        if (residual.size()>1) return false;
        if (residual.empty()) {
            item["here"]=item["rational"]=owns(basis)?"1":"0";
            return true;
        }
        const auto factors=primary::factors(basis[residual.front()],width);
        if (factors.empty()) return false;
        for (const auto& [factor,m]:factors) {
            if (m!=1) return false;
            const auto abs=components::absolute_rational_factor(encode_row(factor),width);
            // A rejected rational irreducible factor splits geometrically:
            // its individual primes cannot all be presented over QQ.
            if (abs.isNull()) return false;
            if (!abs.asBool()) return true;
        }
        if (factors.size()==1) {
            item["here"]=item["rational"]=owns(basis)?"1":"0";
            return true;
        }
        // The general verifier additionally certifies disjointness and
        // coverage before counting the owned components of a split ideal.
        return false;
    }

    // Every component of a locus defined by r equations has dimension
    // at least width-r. A smaller closed ownership region therefore owns
    // no generic point, regardless of how the section splits.
    bool lower_dimension(const Rows& whole,const Rows& extra,int d) {
        if (extra.empty() || whole.size()>width-d) return false;
        const auto closed=primary::reduced(decode(append(whole,extra)),width,true);
        return primary::dimension_lex(closed,width)<d;
    }

    // Cheap dimension bound before factoring the section. If the owned
    // part is in a coordinate d-plane, a single nonzero restriction
    // cuts its dimension below d. No component is then owned here.
    bool lower_on_axes(const Rows& whole,int d) {
        if (whole.size()>width-d || owned.size()==fibre.size()) return false;
        const auto equations=decode(append(whole,owned));
        std::set<size_t> axes;
        for (const auto& f:equations) if (f.size()==1) {
            const auto& e=f.begin()->first;
            if (total_degree(e)==1) axes.insert(std::find(e.begin(),e.end(),1)-e.begin());
        }
        if (axes.size()!=width-d) return axes.size()>width-d;
        for (const auto& f:equations) for (const auto& [e,c]:f)
            if (std::none_of(axes.begin(),axes.end(),[&](size_t j){return e[j]!=0;})) return true;
        return false;
    }

    // Over each point of a finite base, a*u^m + v^q*B(u) is absolutely
    // irreducible if a and B(0) are nonzero and gcd(m,q)=1. As a polynomial
    // in v it is primitive, and the u-adic valuation of each root is m/q.
    // Extra free axes give the same test on a cylinder.
    mpz_class binomial_fibres(const Basis& equations,int d) {
        if (width<size_t(d+2) || equations.size()!=width-d) return 0;
        auto order=chart_rows::ids(width);
        std::reverse(order.begin(),order.end());
        const auto g=primary::reduced(finite_section::permute(equations,order),width,true);
        if (g.size()!=equations.size()) return 0;
        const auto free=size_t(d+1);
        const auto base=width-free;
        Basis finite;
        const Polynomial* equation=nullptr;
        for (const auto& f:g) {
            if (f.empty()) return 0;
            const auto& head=f.rbegin()->first;
            if (std::any_of(head.begin(),head.begin()+free,[](const auto& e){return e!=0;})) {
                if (equation) return 0;
                equation=&f;
            } else {
                auto& row=finite.emplace_back();
                for (const auto& [e,c]:f) row.emplace(Powers(e.begin()+free,e.end()),c);
            }
        }
        if (!equation) return 0;
        const auto length=finite_section::box_size(finite,base);
        if (length<2 || length>256) return 0;
        std::map<Powers,Polynomial> coefficients;
        for (const auto& [e,c]:*equation)
            coefficients[Powers(e.begin(),e.begin()+free)].emplace(Powers(e.begin()+free,e.end()),c);
        if (coefficients.size()>128) return 0;
        auto invertible=[&](const Polynomial& h) {
            auto rows=finite;
            rows.push_back(h);
            return primary::reduced(rows,base,true)==Basis{chart_rows::one(base)};
        };
        for (const auto& [a,leading]:coefficients) {
            check_deadline();
            const auto m=total_degree(a);
            if (!m) continue;
            const auto u=std::find(a.begin(),a.end(),m);
            if (u==a.end()) continue;
            const auto axis=size_t(u-a.begin());
            for (const auto& [b,constant]:coefficients) {
                const auto q=total_degree(b);
                if (!q || b[axis]!=0 || std::find(b.begin(),b.end(),q)==b.end()) continue;
                mpz_class gcd;
                mpz_gcd(gcd.get_mpz_t(),m.get_mpz_t(),q.get_mpz_t());
                if (gcd!=1) continue;
                const bool valid=std::all_of(coefficients.begin(),coefficients.end(),[&](const auto& term){
                    if (term.first==a) return true;
                    auto p=term.first;
                    p[axis]=0;
                    return p==b;
                });
                if (valid && invertible(leading) && invertible(constant))
                    return finite_section::geometric_size(finite,base);
            }
        }
        return 0;
    }

    // On an absolutely integral hypersurface H, an equation
    // c + a*(t*h)^m = 0 with ac nonzero gives m disjoint copies of
    // H away from h=0. Test coefficients before reducing powers of h.
    mpz_class power_graph(const Basis& equations,int d) {
        if (equations.size()!=2 || width!=size_t(d+2)) return 0;
        for (unsigned i:{0u,1u}) {
            const auto& H=equations[i];
            const auto& F=equations[1-i];
            const auto used=chart_rows::support({H},width);
            for (size_t t=0;t<width;++t) {
                check_deadline();
                if (std::find(used.begin(),used.end(),t)!=used.end()) continue;
                std::map<mpz_class,Polynomial> coeff;
                for (const auto& [e,c]:F) {
                    auto p=e;
                    p[t]=0;
                    coeff[e[t]].emplace(std::move(p),c);
                }
                if (!coeff.count(0) || coeff.at(0).size()!=1 || !coeff.at(0).count(Powers(width))) continue;
                for (auto it=coeff.begin();it!=coeff.end();) {
                    if (primary::member_lex(it->second,{H})) it=coeff.erase(it);
                    else ++it;
                }
                if (coeff.size()!=2 || !coeff.count(0)) continue;
                const auto& [m,a]=*coeff.rbegin();
                if (m<2 || m>256) continue;
                const auto factors=primary::factors(a,width);
                if (!std::all_of(factors.begin(),factors.end(),[&](const auto& term){return term.second%m==0;})) continue;
                const auto base=primary::factors(H,width);
                if (base.size()!=1 || base.front().second!=1) continue;
                if (components::absolute_rational_factor(encode_row(base.front().first),width)==true) return m;
            }
        }
        return 0;
    }

    bool count_open_graph(const Rows& whole,const Basis* lex,int d,V& item) {
        if (field_degree || width>10 || whole.size()<2 || whole.size()>width-d) return false;
        try {
            DeadlineScope clock(std::chrono::steady_clock::now()+std::chrono::milliseconds(40));
            primary::CertificateBudget budget(65536);
            const auto equations=decode(whole);
            for (const auto& f:equations)
                if (f.size()>2048 || max_total_degree(f)>256) return false;
            if (!lex) {
                // A single defining equation may imply all ownership
                // equations even when the full lex basis is too costly.
                if (std::none_of(equations.begin(),equations.end(),
                                 [&](const auto& f){return contains({f},owned);})) return false;
            } else if (!contains(*lex,owned)) {
                if (!lower_dimension(whole,owned,d)) return false;
                item["here"]=item["rational"]="0";
                return true;
            }
            for (const auto& hole:removed) if (!lower_dimension(whole,hole,d)) return false;
            auto n=power_graph(equations,d);
            if (!n) n=binomial_fibres(equations,d);
            if (!n) return false;
            item["here"]=n.get_str();
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    }

    Basis section_basis(const Rows& whole) {
        auto equations=decode(whole);
        if (retry) {
            check_deadline();
            for (const auto& f:equations)
                if (f.size()>2048 || max_total_degree(f)>256) throw Unsupported{};
        }
        // A coordinate equation kills every term divisible by it.
        // Trim dense transforms before spending the basis budget.
        std::vector<size_t> zero;
        for (const auto& f:equations) if (f.size()==1) {
            const auto& e=f.begin()->first;
            if (total_degree(e)==1) zero.push_back(std::find(e.begin(),e.end(),1)-e.begin());
        }
        if (!zero.empty()) for (auto& f:equations) if (f.size()>1) {
            for (auto it=f.begin();it!=f.end();) {
                if (std::any_of(zero.begin(),zero.end(),[&](size_t j){return it->first[j]!=0;}))
                    it=f.erase(it);
                else ++it;
            }
        }
        auto basis=primary::reduced(equations,width,true);
        // A monomial equation kills a multiple in one division. Try it
        // before expanding high powers through another row of the basis
        // when checking the fibre and ownership equations.
        std::stable_partition(basis.begin(),basis.end(),[](const auto& g){return g.size()==1;});
        return basis;
    }

    V count(const Rows& whole,const std::vector<unsigned>& subset,bool& over) {
        V item;item["indices"]=V(Json::arrayValue);
        for (auto i:subset) item["indices"].append(i);
        item["here"]=item["rational"]=V();
        const int d=dimension-static_cast<int>(subset.size());
        // Every further cut of a section over the fibre is over it too.
        // A point count then needs only the packed equations.
        Basis lex;
        if (!over || d!=0) {
            try {
                lex=section_basis(whole);
            } catch (const std::runtime_error&) {
                if (d<=0 || !count_open_graph(whole,nullptr,d,item)) throw;
                over=true;
                return item;
            }
        }
        std::optional<primary::CertificateBudget> budget;
        if (retry) budget.emplace(131072);
        if (!over) over=contains(lex,fibre);
        if (!over) {
            if (width>=MAX_VARIABLES) throw Unsupported{};
            const auto reply=packed("radical "+std::to_string(width)+" "+std::to_string(fibre.size()),append(fibre,whole));
            if (reply!="1\n" && reply!="0\n") throw std::runtime_error("Invalid radical containment response.");
            over=reply=="1\n";
        }
        if (!over) return item;
        if (d==0) {
            if (width>=MAX_VARIABLES) throw Unsupported{};
            auto equations=append(whole,owned);
            const auto reply=packed("strata "+std::to_string(width)+" "+std::to_string(equations.size())+
                " 1 0 "+std::to_string(removed.size())+hole_sizes,append(equations,all_holes));
            std::istringstream stream(reply);std::string tag;
            mpz_class total=0,c;
            while (stream>>tag && tag!="none") {
                int n,index;
                if (!(stream>>n) || n!=1 || !(stream>>index>>c) || index!=0)
                    throw std::runtime_error("Invalid point-count response.");
                total=c;
            }
            item["here"]=total.get_str();
            return item;
        }
        if (d<0) return item;
        if (!ambient.empty() && !field_degree && lower_on_axes(whole,d)) {
            item["here"]=item["rational"]="0";
            return item;
        }
        if (flat_ambient && field_degree && std::all_of(subset.begin(),subset.end(),[&](auto j){return coordinate[j];})) {
            item["here"]=item["rational"]=owns(lex)?field_degree->get_str():"0";
            return item;
        }
        const auto header="section_components "+std::to_string(d)+" "+std::to_string(width)+" "+
            std::to_string(whole.size())+" "+std::to_string(owned.size())+hole_sizes;
        const auto answer=packed(header,append(append(whole,owned),all_holes));
        if (answer!="unsupported\n") {
            std::istringstream counts(answer);mpz_class geometric,rational;
            if (!(counts>>geometric>>rational)) throw std::runtime_error("Invalid section component counts.");
            item["here"]=geometric.get_str();item["rational"]=rational.get_str();return item;
        }
        // An independent graph presents a polynomial ring on its free
        // coordinates. Its generic point belongs to the open iff its entire
        // component lies in the closed ownership set and avoids each hole.
        try {
            if (count_finite_graph(lex,d,item) || count_hypersurface(lex,d,item)) return item;
            auto support=support_axes(lex);
            if (!support.empty()) {
                support.insert(support.end(),lex.begin(),lex.end());
                if (count_hypersurface(primary::reduced(support,width,true),d,item)) return item;
            }
        } catch (const std::runtime_error&) {
            // A change of projection can exhaust the graph budget before
            // the simpler ownership test. Try the original equations once.
            if (!retry || !count_open_graph(whole,&lex,d,item)) throw;
            return item;
        }
        if (count_open_graph(whole,&lex,d,item)) return item;
        // Remaining smooth strata may split only after a field extension
        // or require a general projection. Use the existing exact verifier.
        item["components_dimension"]=d;
        return item;
    }

    void visit(const Rows& whole,std::vector<unsigned>& subset,unsigned first,bool over=false) {
        for (unsigned j=first;j<labels.size();++j) {
            if (retry) check_deadline();
            auto intersection=append(whole,labels[j]);
            if (!present(append(intersection,owned))) continue;
            subset.push_back(j);
            bool contained=over;
            result.push_back(count(intersection,subset,contained));
            visit(intersection,subset,j+1,contained);
            subset.pop_back();
        }
    }

    V run() {
        std::vector<unsigned> subset;visit(ambient,subset,0);
        std::sort(result.begin(),result.end(),[](const auto& a,const auto& b) {
            const V& x=a["indices"];const V& y=b["indices"];
            return x.size()!=y.size()?x.size()<y.size():x<y;
        });
        V ordered(Json::arrayValue);
        for (auto& item:result) ordered.append(std::move(item));
        return ordered;
    }
};
V operation(const V& q) {
    if (q["operation"].asString()=="count_owned") {
        size_t count=0;
        for (const auto& flag:q["flags"]) count+=flag.asBool();
        return std::to_string(count);
    }
    if (q["operation"]!="cells" && q["operation"]!="support_axes")
        throw std::invalid_argument("Unknown owned-incidence operation.");
    auto attempt=[&](bool retry) {
        Chart chart(q);
        chart.retry=retry;
        // With only two defining equations, reserve the retry for
        // nonmonomial divisors. Coordinate sections are cheaper in the
        // general verifier. Several auxiliary relations can hide a finite
        // graph even when the divisor itself is a coordinate.
        if (retry && chart.ambient.size()==2) {
            bool nonmonomial=false;
            for (const auto& label:chart.labels)
                for (const auto& f:chart.decode(label)) if (f.size()>1) nonmonomial=true;
            if (!nonmonomial) return V();
        }
        if (q["operation"]=="cells") return chart.run();
        V result(Json::arrayValue);
        for (const auto& label:chart.labels) {
            V extra(Json::arrayValue);
            for (const auto& f:support_axes(chart.section_basis(append(chart.ambient,label))))
                extra.append(encode_row(f));
            result.append(std::move(extra));
        }
        return result;
    };
    try {
        try {
            primary::CertificateBudget budget(16384);
            return attempt(false);
        } catch (const std::runtime_error&) {
            // A dense strict transform can exhaust a single Buchberger
            // pass before exposing a small graph. Retry the section bases
            // with the ordinary strategies and budget ownership separately.
            // Start with a fresh chart so no partial counts are reused.
            if (q["width"].asUInt()>10 || q["ambient"].size()<2) return V();
            check_deadline();
            DeadlineScope clock(std::chrono::steady_clock::now()+std::chrono::milliseconds(150));
            return attempt(true);
        }
    }
    catch(const Unsupported&) {return V();}
    catch(const std::runtime_error&) {return V();}
}
}
}
extern "C" const char* atlas_owned_chart_incidence(const char* input) noexcept {
    return atlas::sparse_json::invoke(input,atlas::owned_incidence::operation);
}
extern "C" int atlas_support_axes_abi() noexcept { return 1; }
