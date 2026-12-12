// Finite graded presentations for split maps with quadratic components.
// See map-germ-algorithms.md. All optional limits decline the certificate.
#include "ae_codimension.hpp"
#include "device_matrix.hpp"
#include "device_rational.hpp"
#include "device_runtime.hpp"
#include <flint/ulong_extras.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <future>
#include <numeric>
#include <thread>

namespace atlas::local {
namespace {

struct Limit {};
using Word = std::vector<int>;  // sorted variable indices, with repetitions
using Form = std::map<Word,mpz_class>;
using Term = std::pair<int,Word>;  // generator and target monomial
using Row = std::map<Term,mpq_class>;
using IntegralRow = std::map<Term,mpz_class>;

Word product(Word a, const Word& b) {
    a.insert(a.end(),b.begin(),b.end());
    std::sort(a.begin(),a.end());
    return a;
}

int weight(const Word& w, const std::vector<int>& weights) {
    int d = 0;
    for (int i : w) d += weights[i];
    return d;
}

IntegralRow primitive(const Row& input) {
    mpz_class den = 1, common = 0;
    for (const auto& [t,q] : input)
        mpz_lcm(den.get_mpz_t(),den.get_mpz_t(),q.get_den_mpz_t());
    IntegralRow row;
    for (const auto& [t,q] : input) if (q != 0) {
        auto& value = row[t];
        value = (den/q.get_den())*q.get_num();
        mpz_gcd(common.get_mpz_t(),common.get_mpz_t(),value.get_mpz_t());
    }
    for (auto& [t,v] : row) v /= common;
    return row;
}

mpz_class norm_squared(const IntegralRow& row) {
    mpz_class value = 0;
    for (const auto& [t,v] : row) value += v*v;
    return value;
}

struct ModMatrix {
    nmod_mat_t m;
    ModMatrix(int rows, int cols, ulong p) { nmod_mat_init(m,rows,cols,p); }
    ~ModMatrix() { nmod_mat_clear(m); }
    ModMatrix(const ModMatrix&) = delete;
    ModMatrix& operator=(const ModMatrix&) = delete;
    ulong& at(int i, int j) { return nmod_mat_entry(m,i,j); }
};

struct Grading {
    int degree, residue;
};

struct Relation {
    IntegralRow terms;
    Grading grade;
    mpz_class square;
};

struct Presentation {
    std::vector<int> degrees, residues;
    std::vector<Grading> generators;
    std::vector<Relation> relations;

    void add(IntegralRow row) {
        if (row.empty()) return;
        Grading g{-1,0};
        for (const auto& [t,v] : row) {
            Grading h = generators[t.first];
            h.degree += weight(t.second,degrees);
            h.residue = (h.residue + weight(t.second,residues))%3;
            if (g.degree >= 0 && (g.degree != h.degree || g.residue != h.residue)) throw Limit{};
            g = h;
        }
        auto square = norm_squared(row);
        relations.push_back({std::move(row),g,std::move(square)});
    }
};

// All functions below work on the given coefficients. Scaling a target
// component by a nonzero constant preserves the extended normal space.
struct Graph {
    int n, p;
    std::vector<Form> f;
    std::vector<int> slots, parameters, source_residues;
    std::vector<Word> basis;
    std::map<Word,Row> lifts;
    std::vector<IntegralRow> kernel;
    Presentation out;

    Graph(const Basis& input, int vars) : n(vars), p(input.size()), f(p), source_residues(n) {
        if (n > 7 || p != n+1) throw Limit{};
        out.residues.resize(p);
        for (int k = 0; k < p; ++k) {
            Row terms;
            int d = 0;
            for (const auto& [powers,q] : input[k]) {
                if (!q) continue;
                Word w;
                for (int i = 0; i < n; ++i) {
                    if (powers[i] < 0 || powers[i] > 2) throw Limit{};
                    w.insert(w.end(),powers[i].get_ui(),i);
                }
                if (w.empty() || w.size() > 2 || (d && d != int(w.size()))) throw Limit{};
                d = w.size();
                if (mpz_sizeinbase(q.get_num_mpz_t(),2) > 1024 ||
                    mpz_sizeinbase(q.get_den_mpz_t(),2) > 1024) throw Limit{};
                terms[{0,w}] = q;
            }
            if (!d) throw Limit{};
            for (const auto& [key,v] : primitive(terms)) {
                if (mpz_sizeinbase(v.get_mpz_t(),2) > 24) throw Limit{};
                f[k][key.second] = v;
            }
            if (d == 1) {
                if (f[k].size() != 1) throw Limit{};
                const int i = f[k].begin()->first.front();
                if (std::find(parameters.begin(),parameters.end(),i) != parameters.end()) throw Limit{};
                parameters.push_back(i);
                f[k].begin()->second = 1;
            } else slots.push_back(k);
            out.degrees.push_back(d);
        }
        if (slots.size() < 2 || slots.size() > 4) throw Limit{};
        // Any additive grading modulo three works. The first coordinate
        // can be set to zero by subtracting a multiple of total degree.
        int choices = 1;
        for (int i = 1; i < n; ++i) choices *= 3;
        for (int code = 1; code <= choices; ++code) {
            int v = code;
            for (int i = 1; i < n; ++i, v /= 3) source_residues[i] = v%3;
            bool valid = true;
            for (int k = 0; k < p; ++k) {
                int r = weight(f[k].begin()->first,source_residues)%3;
                for (const auto& [w,q] : f[k]) valid &= weight(w,source_residues)%3 == r;
                out.residues[k] = r;
            }
            if (valid) break;
        }
    }

    // Expand the columns m_j f^b in the ordinary source monomial basis.
    // Append an identity to obtain lifts for derivative columns as well.
    std::vector<IntegralRow> layer(int d) {
        std::map<Word,int> source;
        std::vector<Term> columns;
        auto enumerate = [&](auto&& self, Word& w, int left, int j) -> void {
            if (!left) {
                if (j < 0) source.emplace(w,int(source.size()));
                else columns.emplace_back(j,w);
                return;
            }
            for (int i = w.empty() ? 0 : w.back(); i < (j < 0 ? n : p); ++i) {
                const int step = j < 0 ? 1 : out.degrees[i];
                if (step > left) continue;
                w.push_back(i);
                self(self,w,left-step,j);
                w.pop_back();
            }
        };
        Word w;
        enumerate(enumerate,w,d,-1);
        for (int j = 0; j < int(basis.size()); ++j)
            enumerate(enumerate,w,d-int(basis[j].size()),j);
        // Prefer columns with many parameter factors to keep lifts small.
        auto linear = [&](const Term& t) {
            return 2*int(t.second.size())+int(basis[t.first].size())-d;
        };
        std::stable_sort(columns.begin(),columns.end(),[&](const Term& a,const Term& b) {
            return linear(a) > linear(b);
        });
        const int rows = source.size(), old = columns.size(), width = rows+old;
        if (rows > 500 || width > 1100) throw Limit{};
        rational::Echelon input(rows,width), reduced(rows,width);
        for (int i = 0; i < rows; ++i) fmpz_one(fmpz_mat_entry(input.numerators,i,old+i));
        for (int j = 0; j < old; ++j) {
            Form v{{basis[columns[j].first],1}};
            for (int k : columns[j].second) {
                Form next;
                for (const auto& [u,a] : v)
                    for (const auto& [z,b] : f[k]) next[product(u,z)] += a*b;
                v = std::move(next);
            }
            for (const auto& [u,a] : v)
                fmpz_set_mpz(fmpz_mat_entry(input.numerators,source.at(u),j),a.get_mpz_t());
        }
        if (rational::rref(reduced.numerators,reduced.den,input.numerators) != rows) throw Limit{};
        std::vector<int> pivots;
        std::vector<IntegralRow> relations;
        columns.resize(width);
        for (const auto& [u,i] : source) columns[old+i] = {-1,u};
        for (int j = 0; j < width; ++j) {
            if (pivots.size() < source.size() && !fmpz_is_zero(fmpz_mat_entry(reduced.numerators,pivots.size(),j))) {
                if (j >= old) {
                    // This source monomial is a new module generator.
                    columns[j].first = int(basis.size());
                    basis.push_back(std::move(columns[j].second));
                    columns[j].second.clear();
                    if (basis.size() > 12) throw Limit{};
                }
                pivots.push_back(j);
            }
        }
        if (int(pivots.size()) != rows) throw Limit{};
        auto expansion = [&](int j) {
            Row row;
            for (int i = 0; i < rows; ++i) {
                const auto* entry = fmpz_mat_entry(reduced.numerators,i,j);
                if (fmpz_is_zero(entry)) continue;
                auto& v = row[columns[pivots[i]]];
                fmpz_get_mpz(v.get_num_mpz_t(),entry);
                fmpz_get_mpz(v.get_den_mpz_t(),reduced.den);
                v.canonicalize();
            }
            return row;
        };
        for (int j = 0; j < old; ++j) if (!std::binary_search(pivots.begin(),pivots.end(),j)) {
            auto relation = expansion(j);
            relation[columns[j]] -= 1;
            relations.push_back(primitive(relation));
        }
        if (d <= 3)
            for (const auto& [u,i] : source) lifts.emplace(u,expansion(old+i));
        return relations;
    }

    // The Hilbert numerator of the source over the target is
    // (1-T)(1+T)^k, where k is the number of quadratic components.
    // Once the corresponding number of independent relations have been
    // found in each degree, equality of series proves completeness.
    void present_source() {
        std::vector<int> numerator{1,-1};
        for (size_t j = 0; j < slots.size(); ++j) {
            numerator.push_back(0);
            for (int i = int(numerator.size())-1; i > 0; --i) numerator[i] += numerator[i-1];
        }
        constexpr ulong prime = 1000003;
        constexpr ulong point[] = {2,3,5,7,11,13,17,19};
        std::vector<std::vector<ulong>> evaluations;
        bool generated = false;
        for (int d = 0; d < int(numerator.size()); ++d) {
            const int previous = basis.size();
            auto rows = layer(d);
            const int fresh = int(basis.size())-previous;
            if (fresh && (generated || d > 2)) throw Limit{};
            if (!fresh) generated = true;
            int missing = fresh-numerator[d];
            if (missing < 0) throw Limit{};
            if (!missing) continue;
            std::sort(rows.begin(),rows.end(),[](const IntegralRow& a, const IntegralRow& b) {
                return norm_squared(a) < norm_squared(b);
            });
            for (auto& row : rows) {
                // Independence at one point over a prime field suffices.
                std::vector<ulong> v(basis.size());
                for (const auto& [term,a] : row) {
                    ulong value = mpz_fdiv_ui(a.get_mpz_t(),prime);
                    for (int k : term.second) value = value*point[k]%prime;
                    v[term.first] = (v[term.first]+value)%prime;
                }
                evaluations.push_back(std::move(v));
                ModMatrix m(evaluations.size(),basis.size(),prime);
                for (int i = 0; i < int(evaluations.size()); ++i)
                    for (int j = 0; j < int(evaluations[i].size()); ++j)
                        m.at(i,j) = evaluations[i][j];
                if (modular::rank(m.m) < slong(evaluations.size())) {
                    evaluations.pop_back();
                    continue;
                }
                kernel.push_back(std::move(row));
                if (!--missing) break;
            }
            if (missing) throw Limit{};
        }
        if (!generated || kernel.size() != basis.size()) throw Limit{};
    }

    Presentation build() {
        present_source();
        const int count = basis.size();
        for (int k : slots)
            for (const auto& m : basis)
                out.generators.push_back({int(m.size()),(weight(m,source_residues)+3-out.residues[k])%3});
        for (int j = 0; j < int(slots.size()); ++j) {
            for (const auto& r : kernel) {
                IntegralRow row;
                for (const auto& [term,c] : r) row[{j*count+term.first,term.second}] = c;
                out.add(std::move(row));
            }
            out.add({{{j*count,{}},1}});  // constant target vector field
        }
        // Cancel the identity part of df. A parameter derivative is a
        // target field; the other source derivatives have all B-multipliers.
        for (int i = 0; i < n; ++i) {
            bool parameter = std::find(parameters.begin(),parameters.end(),i) != parameters.end();
            for (int l = 0; l < (parameter ? 1 : count); ++l) {
                Row row;
                for (int j = 0; j < int(slots.size()); ++j)
                    for (const auto& [w,c] : f[slots[j]]) for (int b = 0; b < 2; ++b) if (w[b] == i) {
                        auto monomial = product(basis[l],{w[1-b]});
                        for (const auto& [term,v] : lifts.at(monomial))
                            row[{j*count+term.first,term.second}] += c*v;
                    }
                out.add(primitive(row));
            }
        }
        return std::move(out);
    }
};

constexpr int max_degree = 15;
using Pieces = std::array<std::array<int,3>,max_degree+1>;
using Vector = std::vector<ulong>;
struct Layer {
    int dim = 0;
    std::vector<int> start;
    std::vector<Vector> images;  // projection of symbols onto nonpivot basis
};
struct Hilbert {
    Pieces sizes{};
    int last = -1;
};

// L[d] is generated by the new symbols of weight d and a labelled
// copy X_i L[d-w_i] for every target variable. All multiples of lower
// relations are already killed. Commutators identify the different choices
// of last variable, so only the defining relations at d remain to impose.
Hilbert reduce(const Presentation& data, ulong prime, int limit) {
    std::array<std::array<Layer,3>,max_degree+1> layers;
    const auto& w = data.degrees;
    const auto& c = data.residues;
    const int p = w.size();
    std::vector<int> id(data.generators.size());
    auto dim = [&](int d, int q) { return d < 0 ? 0 : layers[d][(q+6)%3].dim; };
    Hilbert result;
    for (int d = 0; d <= limit; ++d) {
        for (int q = 0; q < 3; ++q) {
            Layer& dst = layers[d][q];
            int n = 0;
            for (int g = 0; g < int(data.generators.size()); ++g) {
                const auto grade = data.generators[g];
                if (grade.degree == d && grade.residue == q) id[g] = n++;
            }
            for (int i = 0; i < p; ++i) {
                dst.start.push_back(n);
                n += dim(d-w[i],q-c[i]);
            }
            if (!n) continue;
            int rows = 0;
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < i; ++j)
                    rows += dim(d-w[i]-w[j],q-c[i]-c[j]);
            for (const auto& r : data.relations)
                if (r.grade.degree == d && r.grade.residue == q) ++rows;
            if (n > 900 || n*rows > 1800000) throw Limit{};
            ModMatrix a(rows,n,prime);
            int next = 0;
            for (int i = 0; i < p; ++i) for (int j = 0; j < i; ++j) {
                const int size = dim(d-w[i]-w[j],q-c[i]-c[j]);
                if (!size) continue;
                const auto& u = layers[d-w[i]][(q+3-c[i])%3];
                const auto& v = layers[d-w[j]][(q+3-c[j])%3];
                for (int k = 0; k < size; ++k) {
                    const auto& left = u.images[u.start[j]+k];
                    const auto& right = v.images[v.start[i]+k];
                    for (int b = 0; b < u.dim; ++b) a.at(next,dst.start[i]+b) = left[b];
                    for (int b = 0; b < v.dim; ++b)
                        if (right[b]) a.at(next,dst.start[j]+b) = prime-right[b];
                    ++next;
                }
            }
            for (const auto& r : data.relations) {
                if (r.grade.degree != d || r.grade.residue != q) continue;
                for (const auto& [term,coeff] : r.terms) {
                    const auto& [g,word] = term;
                    const ulong value = mpz_fdiv_ui(coeff.get_mpz_t(),prime);
                    if (word.empty()) {
                        a.at(next,id[g]) = value;
                        continue;
                    }
                    auto [degree,residue] = data.generators[g];
                    auto state = layers[degree][residue].images[id[g]];
                    for (size_t h = 0; h+1 < word.size() && !state.empty(); ++h) {
                        const int i = word[h];
                        degree += w[i];
                        residue = (residue+c[i])%3;
                        const auto& layer = layers[degree][residue];
                        if (!layer.dim) { state.clear(); break; }
                        ModMatrix lhs(1,state.size(),prime), rhs(state.size(),layer.dim,prime), image(1,layer.dim,prime);
                        for (int j = 0; j < int(state.size()); ++j) {
                            lhs.at(0,j) = state[j];
                            const auto& row = layer.images[layer.start[i]+j];
                            for (int k = 0; k < layer.dim; ++k) rhs.at(j,k) = row[k];
                        }
                        modular::mul(image.m,lhs.m,rhs.m);
                        state.resize(layer.dim);
                        for (int j = 0; j < layer.dim; ++j) state[j] = image.at(0,j);
                    }
                    const int start = dst.start[word.back()];
                    for (int j = 0; j < int(state.size()); ++j) {
                        auto& entry = a.at(next,start+j);
                        entry = (entry + static_cast<uint64_t>(value)*state[j])%prime;
                    }
                }
                ++next;
            }
            const int rank = modular::rref(a.m);
            dst.dim = n-rank;
            std::vector<int> pivots;
            for (int i = 0, j = 0; i < rank; ++i) {
                while (j < n && !a.at(i,j)) ++j;
                if (j == n || a.at(i,j) != 1) throw Limit{};
                pivots.push_back(j++);
            }
            dst.images.resize(n,Vector(dst.dim));
            for (int j = 0, pivot = 0; j < n; ++j) {
                if (pivot < rank && pivots[pivot] == j) { ++pivot; continue; }
                dst.images[j][j-pivot] = 1;
                for (int i = 0; i < rank; ++i)
                    if (a.at(i,j)) dst.images[pivots[i]][j-pivot] = prime-a.at(i,j);
            }
            result.sizes[d][q] = dst.dim;
        }
        if (d >= 3 && result.sizes[d] == std::array<int,3>{} && result.sizes[d-1] == std::array<int,3>{}) {
            result.last = d;
            break;
        }
    }
    return result;
}

// Bound minors of the UNCOMPRESSED integer presentation. Multiplication by
// one monomial preserves the squared norm of each row. At most rank+1
// largest norms enter the determinant bound for a possible extra pivot.
int minor_bits(const Presentation& data, const Hilbert& sample) {
    Pieces counts{};
    counts[0][0] = 1;
    for (size_t j = 0; j < data.degrees.size(); ++j) {
        const int w = data.degrees[j], c = data.residues[j];
        for (int d = w; d <= sample.last; ++d)
            for (int q = 0; q < 3; ++q)
                counts[d][q] += counts[d-w][(q+3-c)%3];
    }
    int bits = 0;
    for (int d = 0; d <= sample.last; ++d) for (int q = 0; q < 3; ++q) {
        if (!sample.sizes[d][q]) continue; // already full column rank
        auto copies = [&](Grading g) {
            return d < g.degree ? 0 : counts[d-g.degree][(q+3-g.residue)%3];
        };
        int size = 1-sample.sizes[d][q];
        for (auto g : data.generators) size += copies(g);
        std::vector<std::pair<mpz_class,int>> norms;
        int rows = 0;
        for (const auto& r : data.relations) {
            int m = copies(r.grade);
            rows += m;
            norms.emplace_back(r.square,m);
        }
        if (rows < size) continue;
        std::sort(norms.rbegin(),norms.rend());
        mpz_class squared = 1;
        for (const auto& [v,m] : norms) {
            int take = std::min(m,size);
            if (!take) continue;
            if (v > 1 && (mpz_sizeinbase(v.get_mpz_t(),2)-1)*take > 60000) throw Limit{};
            mpz_class power;
            mpz_pow_ui(power.get_mpz_t(),v.get_mpz_t(),take);
            squared *= power;
            size -= take;
            bits = std::max(bits,int(mpz_sizeinbase(squared.get_mpz_t(),2)));
            if (bits > 60000) throw Limit{};
            if (!size) break;
        }
    }
    return bits;
}

Json::Value certify(const Presentation& data) {
    ulong prime = n_nextprime(1UL<<30,1);
    const auto sample = reduce(data,prime,max_degree);
    if (sample.last < 0) throw Limit{};
    const int bits = minor_bits(data,sample);
    // Each distinct prime is > 2^30. If every prime gives the same
    // dimension, a nonzero (rank+1)-minor would violate Hadamard.
    const int required = std::max(1,(bits+59)/60);
    std::vector<ulong> primes;
    for (int j = 1; j < required; ++j) {
        prime = n_nextprime(prime,1);
        if (prime >= (1UL<<31)) throw Limit{};
        primes.push_back(prime);
    }
    const int last = sample.last-2; // The initial prime proves the two zero layers.
    const unsigned lanes = device::runtime() ? 1 :
        std::max(1u,std::min(8u,std::thread::hardware_concurrency()));
    auto check = [&](unsigned index) {
        for (size_t j = index; j < primes.size(); j += lanes)
            if (reduce(data,primes[j],last).sizes != sample.sizes) throw Limit{};
    };
    std::vector<std::future<void>> workers;
    for (unsigned j = 1; j < std::min<unsigned>(lanes,primes.size()); ++j)
        workers.push_back(std::async(std::launch::async,check,j));
    check(0);
    for (auto& worker : workers) worker.get();
    Json::Value result;
    result["method"] = "graded_quadratic_module";
    result["finite"] = true;
    result["last_weight"] = sample.last-2;  // output vector fields have weight -2
    result["primes_checked"] = required;
    result["squared_minor_bits"] = bits;
    int total = 0;
    for (int d = 0; d <= sample.last; ++d) {
        const auto& layer = sample.sizes[d];
        const int size = std::accumulate(layer.begin(),layer.end(),0);
        result["graded_dimensions"].append(size);
        total += size;
    }
    result["value"] = total;
    return result;
}
} // namespace

std::optional<Json::Value> ae_quadratic(const Basis& map, unsigned n) {
    try {
        return certify(Graph(map,n).build());
    } catch (const Limit&) {
        return std::nullopt;
    }
}
} // namespace atlas::local
