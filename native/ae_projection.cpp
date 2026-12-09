#include "ae_projection.hpp"
#include "ae_weighted_ranks.hpp"
#include "device_rational.hpp"

#include <flint/fmpq.h>
#include <flint/fmpq_poly.h>
#include <algorithm>
#include <array>


namespace atlas::local {

// Mond's equality in dimension two and the n=2 image Milnor formula
// (Pallarés Torres and Peñafort Sanchis, arXiv:1810.09002, section 3).
std::optional<mpz_class> finite_surface_length(const Powers& w, const Powers& d) {
    if (w.size() != 2 || d.size() != 3 || w[0] <= 0 || w[1] <= 0 ||
        d[0] <= 0 || d[1] <= 0 || d[2] <= 0) return std::nullopt;
    const mpz_class s = w[0]+w[1], product = w[0]*w[1];
    const mpz_class c1 = d[0]+d[1]+d[2]-s;
    const mpz_class c2 = d[0]*d[1]+d[0]*d[2]+d[1]*d[2]-s*c1-product;
    const mpq_class s0 = mpq_class(d[0]*d[1]*d[2])/product;
    const mpq_class length = (3*s*(c1-s0)+s0*s0-c1*c1-c2)/(6*product);
    if (length < 0 || length.get_den() != 1) return std::nullopt;
    return length.get_num();
}

namespace {
struct Limit {};
using Mon = std::array<int,2>;
struct Poly {
    fmpq_poly_t v;
    Poly() { fmpq_poly_init(v); }
    ~Poly() { fmpq_poly_clear(v); }
    Poly(const Poly& other) : Poly() { fmpq_poly_set(v,other.v); }
    Poly(Poly&& other) noexcept : Poly() { fmpq_poly_swap(v,other.v); }
    Poly& operator=(Poly other) noexcept { fmpq_poly_swap(v,other.v); return *this; }
    int degree() const { return fmpq_poly_degree(v); }
    void check() const {
        if (degree() > 128 || fmpz_bits(fmpq_poly_denref(v)) > 4096) throw Limit{};
        for (int i = 0; i <= degree(); ++i)
            if (fmpz_bits(v->coeffs+i) > 4096) throw Limit{};
    }
};
using Row = std::vector<Poly>;
struct Work {
    size_t left = 400000;
    void use(size_t n) {
        if (n > left) throw Limit{};
        left -= n;
    }
};

// Test surjectivity over QQ[t]. Euclidean row operations are unimodular.
// A nonunit column gcd in the remaining block gives a nonzero cokernel
// at a geometric point of this chart. No modular rank drop is used.
bool onto(std::vector<Row>& rows, int cols, Work& work) {
    const int n = rows.size();
    if (n < cols) return false;
    Poly q, rem, term;
    for (int j = 0; j < cols; ++j) {
        for (;;) {
            int best = -1;
            for (int i = j; i < n; ++i) {
                const int d = rows[i][j].degree();
                if (d >= 0 && (best < 0 || d < rows[best][j].degree())) best = i;
            }
            if (best < 0) return false;
            std::swap(rows[j],rows[best]);
            bool again = false;
            for (int i = j+1; i < n; ++i) if (rows[i][j].degree() >= 0) {
                fmpq_poly_divrem(q.v,rem.v,rows[i][j].v,rows[j][j].v);
                q.check();
                fmpq_poly_swap(rem.v,rows[i][j].v);
                again |= rows[i][j].degree() >= 0;
                for (int k = j+1; k < cols; ++k) if (rows[j][k].degree() >= 0) {
                    work.use((q.degree()+1)*(rows[j][k].degree()+1));
                    fmpq_poly_mul(term.v,q.v,rows[j][k].v);
                    fmpq_poly_sub(rows[i][k].v,rows[i][k].v,term.v);
                    rows[i][k].check();
                }
            }
            if (again) continue;
            if (rows[j][j].degree() > 0) return false;
            break;
        }
    }
    return true;
}

struct Matrix {
    fmpz_mat_t a, rr;
    fmpz_t den;
    Matrix(int m, int n) {
        fmpz_mat_init(a,m,n);
        fmpz_mat_init(rr,m,n);
        fmpz_init(den);
    }
    ~Matrix() { fmpz_mat_clear(a); fmpz_mat_clear(rr); fmpz_clear(den); }
    mpq_class get(int i, int j) const {
        mpq_class q;
        fmpz_get_mpz(q.get_num_mpz_t(),fmpz_mat_entry(rr,i,j));
        fmpz_get_mpz(q.get_den_mpz_t(),den);
        q.canonicalize();
        return q;
    }
};

struct RuleTerm { Mon mon; int parameter; mpq_class coefficient; };
using Form = std::map<Mon,mpq_class>;
struct Projection {
    const std::vector<Form>& f;
    std::array<int,2> axis;
    std::map<Mon,std::vector<RuleTerm>> rules;
    std::map<Mon,int> basis;
    int mu;
    Work& work;

    // In each weight reduce [g_i x^u | I]. Keeping the identity block
    // expresses pivot monomials in terms of standard monomials and actual
    // parameter multiples, with no division by a parameter.
    Projection(const std::vector<Form>& map, const Powers& w, const Powers& d,
               int a, int b, int rank, Work& budget)
        : f(map), axis{a,b}, mu(rank), work(budget) {
        const int x = w[0].get_ui(), y = w[1].get_ui();
        const int end = d[a].get_ui()+d[b].get_ui()-x-y;
        if (end < 0 || end+std::max(x,y) > 48) throw Limit{};
        std::vector<std::vector<Mon>> layers(end+std::max(x,y)+1);
        for (int k = 0; k < static_cast<int>(layers.size()); ++k) {
            auto& mons = layers[k];
            for (int i = k/x; i >= 0; --i) if ((k-x*i)%y == 0)
                mons.push_back({i,(k-x*i)/y});
            if (mons.empty()) continue;
            std::vector<std::pair<int,Mon>> products;
            for (int h : axis) if (d[h] <= k)
                for (auto m : layers[k-d[h].get_ui()]) products.emplace_back(h,m);
            const int n = mons.size(), m = products.size();
            work.use(m*(n+m));
            Matrix matrix(m,n+m);
            for (int i = 0; i < m; ++i) {
                const auto& [h,u] = products[i];
                mpz_class den = 1;
                for (const auto& t : f[h]) den = lcm(den,t.second.get_den());
                if (mpz_sizeinbase(den.get_mpz_t(),2) > 4096) throw Limit{};
                fmpz_set_mpz(fmpz_mat_entry(matrix.a,i,n+i),den.get_mpz_t());
                for (const auto& [v,c] : f[h]) {
                    const Mon t{u[0]+v[0],u[1]+v[1]};
                    const int col = std::find(mons.begin(),mons.end(),t)-mons.begin();
                    const mpz_class value = c.get_num()*(den/c.get_den());
                    fmpz_set_mpz(fmpz_mat_entry(matrix.a,i,col),value.get_mpz_t());
                }
            }
            if (m) rational::rref(matrix.rr,matrix.den,matrix.a);
            int i = 0;
            for (int j = 0; j < n; ++j) {
                if (i == m || fmpz_is_zero(fmpz_mat_entry(matrix.rr,i,j))) {
                    if (k > end || static_cast<int>(basis.size()) >= mu) throw Limit{};
                    basis.emplace(mons[j],basis.size());
                    continue;
                }
                auto& rule = rules[mons[j]];
                for (int l = j+1; l < n; ++l) {
                    const auto c = matrix.get(i,l);
                    if (c != 0) rule.push_back({mons[l],-1,-c});
                }
                for (int l = 0; l < m; ++l) {
                    const auto c = matrix.get(i,n+l);
                    if (c != 0) rule.push_back({products[l].second,products[l].first,c});
                }
                ++i;
            }
        }
        // The entire window above the complete intersection socle
        // vanishes. Thus (g_a,g_b) is primary and the lifts are free.
        if (static_cast<int>(basis.size()) != mu) throw Limit{};
    }

    std::map<Mon,Row> cache;
    static void add(Row& dst, int offset, const Row& src, const mpq_class& c, bool times_t) {
        Poly tmp;
        fmpq_t a;
        fmpq_init(a);
        fmpq_set_mpq(a,c.get_mpq_t());
        for (size_t j = 0; j < src.size(); ++j) if (src[j].degree() >= 0) {
            fmpq_poly_scalar_mul_fmpq(tmp.v,src[j].v,a);
            if (times_t) fmpq_poly_shift_left(tmp.v,tmp.v,1);
            fmpq_poly_add(dst[offset+j].v,dst[offset+j].v,tmp.v);
        }
        fmpq_clear(a);
        for (size_t j = 0; j < src.size(); ++j) dst[offset+j].check();
    }

    const Row& reduce(Mon m, int parameter, int depth = 0) {
        if (auto it = cache.find(m); it != cache.end()) return it->second;
        if (depth > 192 || cache.size() >= 4096) throw Limit{};
        Row row(mu);
        if (auto it = basis.find(m); it != basis.end()) fmpq_poly_one(row[it->second].v);
        else {
            auto rule = rules.begin();
            while (rule != rules.end() && (rule->first[0] > m[0] || rule->first[1] > m[1])) ++rule;
            if (rule == rules.end()) throw Limit{};
            for (const auto& term : rule->second) {
                work.use(mu);
                const Mon u{m[0]-rule->first[0]+term.mon[0],m[1]-rule->first[1]+term.mon[1]};
                add(row,0,reduce(u,parameter,depth+1),term.coefficient,term.parameter == parameter);
            }
        }
        return cache.emplace(m,std::move(row)).first->second;
    }

    bool chart(int parameter) {
        cache.clear();
        const int p = f.size(), cols = p*mu;
        std::vector<Row> rows;
        for (int i : {0,1}) for (const auto& item : basis) {
            auto& row = rows.emplace_back(cols);
            for (int j = 0; j < p; ++j) for (const auto& [e,c] : f[j]) if (e[i]) {
                Mon m{e[0]+item.first[0],e[1]+item.first[1]};
                --m[i];
                add(row,j*mu,reduce(m,parameter),c*e[i],false);
            }
        }
        // Cayley-Hamilton bounds each additional exponent separately.
        // Generate only within the presentation budget.
        std::vector<Form> images{{{{0,0},1}}};
        for (int j = 0; j < p; ++j) if (j != axis[0] && j != axis[1]) {
            const size_t stride = images.size();
            if (stride*mu*p*cols > 12000) throw Limit{};
            for (size_t i = 0; i < stride*(mu-1); ++i) {
                Form power;
                work.use(images[i].size()*f[j].size());
                for (const auto& [a,c] : images[i]) for (const auto& [b,v] : f[j])
                    power[{a[0]+b[0],a[1]+b[1]}] += c*v;
                images.push_back(std::move(power));
            }
        }
        for (const auto& image : images) {
            Row base(mu);
            for (const auto& [e,c] : image) add(base,0,reduce(e,parameter),c,false);
            for (int j = 0; j < p; ++j) {
                auto& row = rows.emplace_back(cols);
                std::copy(base.begin(),base.end(),row.begin()+j*mu);
            }
        }
        return onto(rows,cols,work);
    }
};
} // namespace

std::optional<Json::Value> ae_projection(const Basis& map, const Powers& w) {
    const int p = map.size();
    if (w.size() != 2 || p < 2 || p > 5 || w[0] <= 0 || w[1] <= 0 || w[0] > 40 || w[1] > 40)
        return std::nullopt;
    Powers d(p);
    std::vector<Form> forms(p);
    for (int j = 0; j < p; ++j) {
        if (map[j].empty()) return std::nullopt;
        for (const auto& [e,c] : map[j]) {
            if (e.size() != 2 || e[0] < 0 || e[1] < 0) return std::nullopt;
            const mpz_class k = w[0]*e[0]+w[1]*e[1];
            if (k <= 0 || k > 48 || (d[j] && d[j] != k) ||
                mpz_sizeinbase(c.get_num_mpz_t(),2)+mpz_sizeinbase(c.get_den_mpz_t(),2) > 256)
                return std::nullopt;
            d[j] = k;
            forms[j][{static_cast<int>(e[0].get_ui()),static_cast<int>(e[1].get_ui())}] = c;
        }
    }
    Work work;
    std::vector<std::array<int,3>> choices;
    for (int a = 0; a < p; ++a) for (int b = a+1; b < p; ++b) {
        const mpq_class mu = mpq_class(d[a]*d[b])/(w[0]*w[1]);
        if (mu.get_den() == 1 && mu <= 18) choices.push_back({static_cast<int>(mu.get_num().get_ui()),a,b});
    }
    std::sort(choices.begin(),choices.end());
    bool tried_weights = false;
    for (const auto& [mu,a,b] : choices) try {
        Projection projection(forms,w,d,a,b,mu,work);
        // The socle bound of this parameter pair supplies a contact
        // certificate even before the ordinary jet search reaches it.
        // On larger presentations first try a modular zero tail.
        if (p == 3 && !tried_weights && mu >= 5) {
            tried_weights = true;
            const mpz_class k = (d[a]+d[b]-w[0]-w[1])/std::min(w[0],w[1])+1;
            if (auto result = ae_weighted_ranks(map,w,k.get_ui())) return result;
        }
        const bool finite = projection.chart(a) && projection.chart(b);
        Json::Value out;
        out["finite"] = finite;
        out["method"] = "graded_finite_projection";
        if (finite) {
            const auto length = finite_surface_length(w,d);
            if (!length) return std::nullopt;
            out["value"] = length->get_str();
        } else out["value"] = Json::nullValue;
        return out;
    } catch (const Limit&) {
        if (!work.left) break;
    }
    return std::nullopt;
}
}
