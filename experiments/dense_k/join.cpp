// Scalar candidate generator for the unary EML experiment.
// The host verifies every proposed tree on the full observation vector.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using Z = std::complex<double>;
using Clock = std::chrono::steady_clock;
using Check = int (*)(const int *, int);
constexpr double pi = 3.14159265358979323846;
constexpr double tau = 2 * pi;
constexpr int max_ops = 22;

bool finite(Z z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

// Coarse bins are a *filter*. Add 1 to get absolute resolution near zero,
// and keep 26 bits of the significand elsewhere. A wider pass can probe
// neighbouring buckets. Rounding collisions are never accepted as answers.
inline uint64_t bin(double x) {
    double shifted = x < 0 ? x - 1 : x + 1;
    uint64_t u;
    std::memcpy(&u, &shifted, sizeof(u));
    return u >> 26;
}

struct Edge {
    Z z;
    int id;
};

// NumPy supplies interleaved pairs of native doubles. Read the scalars
// directly rather than assuming a std::complex object lives in that memory.
struct Values {
    const double *data;
    Z operator[](int i) const { return {data[2 * i], data[2 * i + 1]}; }
};

struct Table {
    Values edge;
    unsigned shift;
    std::vector<int> head, next;
    std::array<std::vector<Edge>, max_ops + 1> small;

    unsigned slot(uint64_t u) const { return (u * UINT64_C(11400714819323198485)) >> shift; }

    Table(const double *v, const int *offsets, int cap, int budget) : edge{v} {
        const int n = offsets[cap + 1];
        unsigned bits = 1;
        while ((1 << bits) < n)
            ++bits;
        shift = 64 - bits;
        head.assign(1 << bits, -1);
        next.resize(n);
        // Insert long entries first, so that a bucket starts with short ones.
        for (int i = n - 1; i >= 0; --i) {
            if (!finite(edge[i]))
                continue;
            const auto h = slot(bin(edge[i].real()));
            next[i] = head[h];
            head[h] = i;
        }
        for (int k = 0; k <= std::min(cap, (budget - 1) / 2); ++k)
            for (int i = offsets[k]; i < offsets[k + 1]; ++i)
                if (finite(edge[i]))
                    small[k].push_back({edge[i], i});
    }
};

struct Search {
    const int *off;
    const int cap, budget;
    Table ex, ln;
    Z target;
    Check check;
    int path[max_ops + 2]{};
    Z sibling[max_ops]{};
    int branches, neighbours, chain;
    double tolerance;
    uint64_t probe_limit;
    Clock::time_point deadline;
    bool stopped = false;
    uint64_t probes = 0, calls = 0, visits = 0, crowded = 0;

    Search(const double *e, const double *l, const int *offsets, int c, int b)
        : off(offsets), cap(c), budget(b), ex(e, off, c, b), ln(l, off, c, b) {}

    bool replay(int a, int b, int depth) {
        Z v = ex.edge[a] - ln.edge[b];
        for (int j = depth - 1; j >= 0; --j)
            v = path[j] > 0 ? sibling[j] - std::log(v) : std::exp(v) - sibling[j];
        if (!finite(v) || std::abs(v - target) > 1e-8 * (1 + std::abs(target)))
            return false;
        path[depth] = a;
        path[depth + 1] = b;
        ++calls;
        int answer = check(path, depth);
        if (answer < 0)
            stopped = true;
        return answer != 0;
    }

    template <bool left> bool match(double wanted, int depth, int k, int n) {
        const auto &src = left ? ex : ln;
        const auto &dst = left ? ln : ex;
        // The small side has k operators; its partner has >=k (break ties
        // toward known-left). Pairs within the table were already enumerated.
        const int min_id = off[std::max(k + int(!left), cap - k)];
        const int end_id = off[std::min(n - k - 1, cap) + 1];
        if (min_id >= end_id)
            return false;
        const auto &terms = src.small[k];
        for (const auto &part : terms) {
            if ((++probes & 8191) == 0 &&
                (Clock::now() >= deadline || (probe_limit && probes >= probe_limit))) {
                stopped = true;
                return true;
            }
            const double key = left ? part.z.real() - wanted : part.z.real() + wanted;
            const uint64_t h = bin(key);
            for (int delta = -neighbours; delta <= neighbours; ++delta) {
                int i = dst.head[dst.slot(h + delta)];
                int limit = chain;
                for (; i >= 0 && i < end_id; i = dst.next[i]) {
                    if (--limit < 0) {
                        ++crowded;
                        break;
                    }
                    if (i < min_id)
                        continue;
                    double re = dst.edge[i].real();
                    double diff = left ? part.z.real() - re : re - part.z.real();
                    if (depth == 0 && tolerance == 0
                            ? diff != wanted
                            : std::abs(diff - wanted) > 1e-8 * (1 + std::abs(wanted)))
                        continue;
                    if (replay(left ? part.id : i, left ? i : part.id, depth))
                        return true;
                }
            }
        }
        return false;
    }

    // Costs count E nodes. 'outside' is exactly how many are to be spent
    // above the pair. periodic means exp(child) is known, so Im(child) is
    // currently specified only modulo 2*pi.
    bool visit(Z t, int n, int outside, int depth, bool periodic) {
        if ((++visits & 127) == 1 && Clock::now() >= deadline) {
            stopped = true;
            return true;
        }
        if (!outside) {
            // Re(Log(z)+2*pi*i*k) is independent of k.
            for (int k = 0; k <= std::min(cap, (n - 1) / 2); ++k) {
                if (match<true>(t.real(), depth, k, n) || match<false>(t.real(), depth, k, n))
                    return true;
            }
            return false;
        }
        for (int k = 0; k < outside && k <= cap; ++k) {
            int cost = k + 1;
            for (auto a : ex.small[k]) {
                // B = exp(exp(A)-t). exp removes any imaginary period.
                Z u = a.z - t;
                if ((!periodic && std::abs(u.imag()) > pi + 1e-9) || u.real() > 709 ||
                    u.real() < -744)
                    continue;
                Z b = std::exp(u);
                if (!finite(b))
                    continue;
                path[depth] = a.id + 1;
                sibling[depth] = a.z;
                if (visit(b, n - cost, outside - cost, depth + 1, false))
                    return true;
            }
            for (auto b : ln.small[k]) {
                // exp(A) = t + Log(B). Only a second consecutive Log
                // inversion requires trying explicit branches.
                const int bound = periodic ? branches : 0;
                for (int r = 0; r <= 2 * bound; ++r) {
                    const int j = (r % 2 == 0) ? r / 2 : -(r + 1) / 2;
                    Z a = std::log(t + b.z + Z(0, tau * j));
                    if (!finite(a))
                        continue;
                    path[depth] = -b.id - 1;
                    sibling[depth] = b.z;
                    if (visit(a, n - cost, outside - cost, depth + 1, true))
                        return true;
                }
            }
        }
        return false;
    }
};
} // namespace

extern "C" {
void *create(const double *e, const double *l, const int *off, int cap, int budget) {
    try {
        return new Search(e, l, off, cap, budget);
    } catch (...) {
        return nullptr;
    }
}
void destroy(void *self) { delete static_cast<Search *>(self); }

int query(void *self, double re, double im, int outside, int branches, int neighbours, int chain,
          double seconds, double tolerance, uint64_t probe_limit, Check check, uint64_t *stats) {
    Search &s = *static_cast<Search *>(self);
    s.target = {re, im};
    s.check = check;
    s.branches = branches;
    s.neighbours = neighbours;
    s.chain = chain;
    s.tolerance = tolerance;
    s.probe_limit = probe_limit;
    s.stopped = false;
    s.deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                    std::chrono::duration<double>(seconds));
    s.probes = s.calls = s.visits = s.crowded = 0;
    bool found = s.visit(s.target, s.budget, outside, 0, false);
    stats[0] = s.probes;
    stats[1] = s.calls;
    stats[2] = s.visits;
    stats[3] = s.crowded;
    return s.stopped ? -1 : int(found);
}
}
