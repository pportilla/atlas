// Included in monodromy_weyl.cpp after the ordered operator ring.
// Lift a presentation of the Rees algebra of (df,f) through the graph
// filtration. A nonzero lower term can be kept as a further filtered
// generator when its complete module of leading relations is certified.
class SymbolLifter {
public:
    struct Decline {};

    SymbolLifter(const Poly& f, const std::vector<Poly>& partials)
        : n(partials.size()), width(2*n+1), ring(n,Ring::Mode::Graph), jac(partials) {
        ring.remaining = &work;
        jac.push_back(f);
    }

    std::vector<Poly> run() {
        if (jac.back().size() > 80 || jac.back().rbegin()->first.total > 20) throw Decline{};
        init_linear();
        auto symbols = presentation();
        for (size_t d = 1; d <= max_degree; ++d) {
            if (d > 2) layer(d-1);
            for (const auto& g : symbols) if (order(g) == d) lift(g);
        }
        if (!extra.empty()) extend_module();
        return std::move(operators);
    }

private:
    using Basis = primary::Basis;
    struct Layer {
        // The input rows are (operator minus its image on the graph).
        // Only their coefficients of u^d enter the polynomial basis.
        std::vector<Poly> rows, basis;
        History reductions;
    };

    size_t n, width, work = 8000000;
    Ring ring;
    std::vector<Poly> jac;
    std::vector<Layer> layers;
    std::map<Powers,Poly> images;
    Basis linear, rees;
    size_t max_degree = 0;
    std::vector<Poly> operators;
    std::vector<Poly> extra; // P_i+h_i*u with row echelon remainders h_i

    // Symbol coordinates in S are (x, xi, s).
    static Powers variable(size_t width, size_t i) {
        Powers e(width);
        e[i] = 1;
        return e;
    }
    static Terms axis(size_t width, size_t i) {
        return {{variable(width,i),1}};
    }
    size_t order(const Terms& g) const {
        const auto& a = g.begin()->first;
        return std::accumulate(a.begin()+n,a.end(),Z(0)).get_ui();
    }
    Powers coord(const Monomial& m) const {
        return Powers(m.e.begin()+2,m.e.begin()+2+n);
    }
    Terms polynomial(const Poly& p, size_t count) const {
        Terms result;
        for (const auto& [m,c] : p) {
            Powers e = coord(m);
            e.resize(count);
            result.emplace(std::move(e),c);
        }
        return result;
    }
    Poly coefficient(const Poly& p, size_t level) const {
        Poly result;
        for (const auto& [m,c] : p) if (m.e[0] == level) {
            auto e = m.e;
            e[0] = 0;
            add(result,ring.monomial(std::move(e)),c);
        }
        return result;
    }
    Poly operator_part(const Poly& p) const { return coefficient(p,0); }

    // Recursively evaluate d^a s^b on the graph generator. Write only
    // the positive u powers with opposite sign, plus the operator itself.
    const Poly& image(Powers powers) {
        auto [it,fresh] = images.try_emplace(powers);
        auto& row = it->second;
        if (!fresh) return row;
        size_t i = 0;
        while (i <= n && !powers[i]) ++i;
        if (i > n) throw Decline{};
        --powers[i];
        const size_t op = i == n ? 1 : n+2+i;
        if (std::all_of(powers.begin(),powers.end(),[](const Z& a) { return !a; })) {
            auto e = ring.one();
            e[op] = 1;
            add(row,ring.monomial(e),1);
            e = ring.one();
            ++e[0];
            ring.multiple(row,e,jac[i],1);
            return row;
        }
        for (const auto& [m,c] : image(std::move(powers))) {
            auto e = m.e;
            if (!e[0]) {
                ++e[op];
                add(row,ring.monomial(std::move(e)),c);
                continue;
            }
            if (i == n) {
                add(row,m,c*e[0]);
            } else if (e[2+i]) {
                --e[2+i];
                add(row,ring.monomial(e),c*m.e[2+i]);
                ++e[2+i];
            }
            ++e[0];
            ring.multiple(row,e,jac[i],-c);
        }
        return row;
    }

    // Back substitute a polynomial reduction only when its multipliers
    // are needed. Repeated paths to the same basis row combine first.
    std::vector<Poly> multipliers(const Layer& l, const Trace& uses) const {
        std::vector<Poly> pending(l.basis.size()), result(l.rows.size());
        for (const auto& step : uses) {
            auto& dst = step.index < pending.size() ? pending[step.index] : result.at(size_t(-1)-step.index);
            add(dst,ring.monomial(step.multiplier),step.scale);
        }
        for (size_t j = pending.size(); j--;) if (!pending[j].empty()) {
            for (const auto& step : l.reductions[j]) {
                auto& dst = step.index < j ? pending[step.index] : result.at(size_t(-1)-step.index);
                ring.multiple(dst,step.multiplier,pending[j],step.scale);
            }
        }
        return result;
    }

    void layer(size_t d, History* relations = nullptr) {
        auto& l = layers.emplace_back();
        std::vector<Poly> input;
        auto put = [&](const Powers& a) {
            l.rows.push_back(image(a));
            input.push_back(coefficient(l.rows.back(),d));
        };
        if (d == 1) {
            for (size_t i = 0; i <= n; ++i) put(variable(n+1,i));
        } else {
            auto enumerate = [&](auto&& self, Powers a, size_t j, size_t remaining) -> void {
                if (j == n) {
                    a[j] = remaining;
                    put(a);
                    return;
                }
                for (size_t k = 0; k <= remaining; ++k) {
                    a[j] = k;
                    self(self,a,j+1,remaining-k);
                }
            };
            enumerate(enumerate,Powers(n+1),0,d);
        }
        BasisState state;
        ring.extend(state,std::move(input),&l.reductions,false,relations,true);
        l.basis.swap(state.rows);
    }

    void init_linear() {
        History relations;
        layer(1,&relations);
        for (const auto& relation : relations) {
            auto factors = multipliers(layers.front(),relation);
            Terms symbol;
            for (size_t i = 0; i <= n; ++i) for (const auto& [m,c] : factors[i]) {
                auto e = coord(m);
                e.resize(width);
                e[n+i] = 1;
                symbol.emplace(std::move(e),c);
            }
            if (!symbol.empty()) linear.push_back(std::move(symbol));
        }
        if (linear.empty() || linear.size() > 50) throw Decline{};
    }

    // The rank test uses the Fitting ideal of (df,f). Where n-1
    // independent relations remain, at most two generators suffice.
    // After dividing their common factor the ideal is the unit ideal
    // or a regular sequence. Thus linear equations suffice there.
    Basis fitting() const {
        local::SparseFlintRing R(n+1,ORD_DEGREVLEX); // the last coordinate is unused
        std::vector<PolyValue> values, moduli;
        std::vector<fmpq_mpoly_struct*> entries, divisor_rows;
        Basis test;
        for (const auto& g : jac) if (!g.empty()) test.push_back(polynomial(g,n));
        test = primary::reduced(test,n,false);
        moduli.reserve(test.size());
        for (const auto& g : test) {
            Terms ext;
            for (const auto& [e,c] : g) {
                Powers p(e);
                p.push_back(0);
                ext.emplace(std::move(p),c);
            }
            auto q = moduli.emplace_back(R.ctx).p;
            R.write(q,ext);
            divisor_rows.push_back(q);
        }
        // A subset of the minors gives a sufficient test.
        const auto count = std::min<size_t>(linear.size(),n <= 3 ? 12 : 7);
        values.reserve(count*(n+1));
        for (size_t j = 0; j < count; ++j) {
            Basis row(n+1);
            for (const auto& [e,c] : linear[j]) {
                size_t i = 0;
                while (i <= n && !e[n+i]) ++i;
                if (i > n) throw Decline{};
                Powers p(e.begin(),e.begin()+n);
                p.push_back(0);
                row[i].emplace(std::move(p),c);
            }
            for (const auto& g : row) {
                auto p = values.emplace_back(R.ctx).p;
                R.write(p,g);
                entries.push_back(p);
            }
        }
        for (const auto& minor : reduced_minors(entries,count,n-1,divisor_rows,R.ctx)) {
            Terms g;
            for (const auto& [e,c] : R.read(minor.p))
                g.emplace(Powers(e.begin(),e.end()-1),c);
            test.push_back(std::move(g));
        }
        return primary::reduced(test,n,false);
    }

    Basis presentation() {
        primary::CertificateBudget budget(12000000,65536);
        const auto fit = fitting();
        for (size_t j = n; j--;) {
            if (!local::has_point_unit(primary::saturate_grevlex(fit,axis(n,j),n),Row(n))) continue;
            // The Rees kernel is prime and meets Q[x] in zero.
            // Saturation by this one coordinate now suffices locally.
            try {
                primary::CertificateBudget attempt(9000000,65536);
                rees = primary::saturate_grevlex(linear,axis(width,j),width);
                break;
            } catch (const std::runtime_error&) {
                continue;
            }
        }
        if (rees.empty() || rees.size() > 150) throw Decline{};
        // A Gröbner basis can contain high degree consequences. Use
        // the smallest initial range that still generates the ideal.
        auto target = primary::reduced(rees,width,false);
        Basis selected;
        for (size_t d = 1; d <= 4; ++d) {
            for (const auto& row : rees) if (order(row) == d) selected.push_back(row);
            if (primary::reduced(selected,width,false) == target) {
                max_degree = d;
                return selected;
            }
        }
        throw Decline{};
    }

    // Subtract the u^j coefficient using the chosen presentation of
    // the j-th power of the Jacobian ideal. The input rows retain
    // all lower terms, including corrections from commutation.
    void lower(Poly& p, size_t j) const {
        if (p.empty() || p.rbegin()->first.e[0] < j) return;
        const auto& l = layers.at(j-1);
        Trace trace;
        ring.normal_form(coefficient(p,j),l.basis,&trace);
        auto factors = multipliers(l,trace);
        for (size_t i = 0; i < factors.size(); ++i)
            for (const auto& [m,c] : factors[i]) ring.multiple(p,m.e,l.rows[i],c);
    }

    void finish(Poly p, bool allow_extra) {
        if (p.empty()) return;
        if (p.rbegin()->first.e[0] > 1) throw Decline{};
        for (const auto& row : extra) if (!p.empty()) {
            auto pos = p.find(row.rbegin()->first);
            if (pos == p.end()) continue;
            const Q c = -pos->second/row.rbegin()->second;
            ring.multiple(p,ring.one(),row,c);
        }
        if (!p.empty() && p.rbegin()->first.e[0]) {
            if (!allow_extra || extra.size() >= 5) throw Decline{};
            extra.push_back(std::move(p));
            return;
        }
        if (!p.empty()) operators.push_back(std::move(p));
    }

    void lift(const Terms& g) {
        Poly p;
        for (const auto& [e,c] : g) {
            auto a = ring.one();
            std::copy_n(e.begin(),n,a.begin()+2);
            ring.multiple(p,a,image(Powers(e.begin()+n,e.end())),c);
        }
        const size_t d = order(g);
        if (!p.empty() && p.rbegin()->first.e[0] >= d) throw Decline{};
        for (size_t j = d-1; j > 0; --j) lower(p,j);
        finish(std::move(p),d >= 2);
    }

    // If E_j has image h_j*u of weight one and A_j represents x_i*E_j,
    // a relation on the symbols has last coefficient C with C*A_j in
    // (rees,x_i,A_0,...,A_{j-1}). Verify each such colon is contained
    // in (x,s), by exact intersection and division.
    bool complete(size_t i, const Basis& corrections) const {
        Basis ideal = rees;
        ideal.push_back(axis(width,i));
        try {
            primary::CertificateBudget budget(6000000,65536);
            for (const auto& a : corrections) {
                if (a.empty()) return false;
                auto intersection = primary::intersection_grevlex(ideal,{a},width);
                if (intersection.empty()) return false;
                for (const auto& row : intersection) {
                    auto p = primary::divides(row,a,width);
                    if (!p) throw Decline{};
                    for (const auto& [e,c] : *p)
                        if (!e.back() && std::all_of(e.begin(),e.begin()+n,[](const Z& v) { return !v; }))
                            return false;
                }
                ideal.push_back(a);
            }
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    }

    Terms linear_part(const Poly& correction, size_t i) const {
        Terms a;
        for (const auto& [m,c] : correction) {
            if (m.e[0] || m.e[2+i]) continue;
            auto e = coord(m);
            e.insert(e.end(),m.e.begin()+2+n,m.e.end());
            e.push_back(m.e[1]);
            if (std::accumulate(e.begin()+n,e.end(),Z(0)) == 1) a.emplace(std::move(e),c);
        }
        return a;
    }

    void extend_module() {
        std::vector<Basis> corrections(n);
        if (layers.size() < 2) layer(2);
        for (size_t j = 0; j < extra.size(); ++j) {
            const Poly op = operator_part(extra[j]), h = coefficient(extra[j],1);
            for (size_t i = 0; i < n; ++i) {
                auto x = ring.one();
                ++x[2+i];
                Poly row;
                ring.multiple(row,x,extra[j],1);
                lower(row,1);
                if (!row.empty() && row.rbegin()->first.e[0]) throw Decline{};
                Poly correction = row;
                ring.multiple(correction,x,op,-1);
                corrections[i].push_back(linear_part(correction,i));
                if (!row.empty()) operators.push_back(std::move(row));
            }
            // On the graph s(h*u) = h*u - f*h*u^2. The remaining
            // weight-one term may supply a further generator.
            Poly row;
            auto e = ring.one();
            e[1] = 1;
            ring.multiple(row,e,op,1);
            e = ring.one();
            e[0] = 1;
            ring.multiple(row,e,h,1);
            for (const auto& [m,c] : h) {
                auto a = m.e;
                a[0] = 2;
                ring.multiple(row,a,jac.back(),-c);
            }
            lower(row,2);
            lower(row,1);
            finish(std::move(row),true);
        }
        for (size_t i = 0; i < n; ++i) if (complete(i,corrections[i])) return;
        throw Decline{};
    }
};
