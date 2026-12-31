// Targeted complex EML search. Numerical keys guide the search only.
// Keep affine combinations of log(pi), multiples of i*pi, and shifts,
// together with short log / exp paths to and from those combinations.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;
using Z = complex<double>;
const double pi = acos(-1.), e = exp(1.), l2 = log(2.), lp = log(pi);
const Z I(0, 1);
Z clean(Z v) {
    return {abs(v.real()) < 1.e-11 ? 0. : v.real(), abs(v.imag()) < 1.e-11 ? 0. : v.imag()};
}
Z X(Z v) { return v.real() < -16. || v.real() > 16. ? Z(NAN, 0) : clean(exp(v)); }
Z L(Z v) { return abs(v) < 1.e-9 ? Z(NAN, 0) : clean(log(clean(v))); }
bool good(Z v) { return abs(v.real()) <= 9000000 && abs(v.imag()) <= 9000000; }
struct Key {
    int64_t x, y;
    explicit Key(Z z) : x(llround(z.real() * 1e8)), y(llround(z.imag() * 1e8)) {}
    bool operator==(const Key &k) const { return x == k.x && y == k.y; }
};
struct Hash {
    size_t operator()(const Key &k) const {
        uint64_t n = uint64_t(k.x) * 0x9E3779B97F4A7C15ULL + uint64_t(k.y);
        n = (n ^ (n >> 30)) * 0xBF58476D1CE4E5B9ULL;
        return n ^ (n >> 27);
    }
};
struct Node {
    Z v, ex, ln;
    int k = 1000, a = -1, b = -1;
    string leaf;
};
vector<Node> tab;
unordered_map<Key, int, Hash> keys;
vector<vector<int>> layer;
int intern(Z z) {
    if (!good(z))
        return -1;
    auto h = keys.emplace(Key(z), int(tab.size()));
    if (h.second)
        tab.push_back({z, X(z), L(z), 1000, -1, -1, ""});
    return h.first->second;
}
string word(int i) {
    const Node &n = tab[i];
    return n.a < 0 ? n.leaf : word(n.a) + word(n.b) + "E";
}
void seed(Z z, const string &w) {
    int i = intern(z);
    if (i < 0 || int(w.size()) >= tab[i].k)
        return;
    tab[i].k = int(w.size());
    tab[i].leaf = w;
    layer[w.size()].push_back(i);
}
void connect(int ai, int bi, int cost) {
    const Z v = tab[ai].ex - tab[bi].ln;
    if (!good(v))
        return;
    auto it = keys.find(Key(v));
    if (it == keys.end())
        return;
    auto &t = tab[it->second];
    if (cost >= t.k || abs(t.v - v) > 2e-10)
        return;
    // A rounded key names a target, never a computed operand.
    // Forward the value evaluated from the actual children (not the bin center).
    t.v = clean(v);
    t.ex = X(t.v);
    t.ln = L(t.v);
    t.a = ai;
    t.b = bi;
    t.k = cost;
    layer[cost].push_back(it->second);
}
void bridge(Z z, int depth) {
    if (!good(z) || intern(z) < 0 || depth <= 0)
        return;
    bridge(e - L(z), depth - 1);
    bridge(X(z), depth - 1);
    bridge(L(z), depth - 1);
    bridge(X(e - z), depth - 1);
}
void build(bool ext, int width) {
    layer.resize(128);
    seed(1, "1");
    // The following short Table 10 words only populate the target set.
    // They add no operations to the grammar. Each subtree must be recovered
    // from 1 during the bottom-up pass (except the expanded Cinf sentinel).
    for (const auto w :
         {"111111EEE1EE11EE1EE", "1111111EEE1EE11EEE1EE11E1EE", "111111E1E1EEE1EE11E1EEE",
          "11111E1E1EEEE11111E1E1EEEE1E1EE", "11111EEE1EE11E1EE",
          "11111E1E1EEEE11111111E1E1EEEE1E1E1EEE1EE11E1EEE"}) {
        vector<Z> st;
        for (char c : string(w)) {
            if (c == '1')
                st.push_back(1);
            else {
                Z b = st.back();
                st.pop_back();
                Z a = st.back();
                st.pop_back();
                Z v = X(a) - L(b);
                st.push_back(v);
                intern(v);
            }
        }
    }
    if (ext) {
        // Only use exp(-infinity)=0 as a left edge. No other infinities needed.
        int m = int(tab.size());
        tab.push_back({Z(-INFINITY, 0), 0, Z(NAN, 0), 11, -1, -1, "11111E1EEEE"});
        layer[11].push_back(m);
    }
    for (int q = 1; q <= 4; q++)
        for (int p = -9; p <= 9; ++p) {
            double a = double(p) / q;
            for (Z b : vector<Z>{1., e, exp(e), l2, lp, pi, pi * I, I, 1 / pi, pi * pi})
                bridge(a * b, 3);
        }
    for (double a : {-2., -1., -0.5, 0., 0.5, 1., 2.})
        for (double b : {-1., 0., 1.})
            for (double f : {-1., 0., 1.})
                for (double d : {-1., -.5, 0., .5, 1.})
                    for (int k = -4; k <= 4; k++) {
                        Z z = a * e + b * l2 + f * lp + d + (k / 2.) * pi * I;
                        bridge(z, (b == 0 && d == 0) ? 4 : 2);
                    }
    for (double r : {-1., 0., 1.})
        for (double a : {-2., -1., -.5, 0., .5, 1., 2.})
            for (double b : {-1., 0., 1.})
                for (double f : {-1., 0., 1.})
                    for (int k = -4; k <= 4; k++)
                        bridge(r * exp(e) + a * e + b * l2 + f * lp + (k / 2.) * pi * I, 2);
    // Small calculated constants supply possible shifts and logarithm arguments.
    vector<vector<Z>> small(width + 1);
    small[0] = {1};
    for (int j = 1; j <= width; j++) {
        for (int m = 0; m < j; m++)
            for (Z u : small[m])
                for (Z v : small[j - 1 - m]) {
                    Z a = X(u) - L(v);
                    if (good(a) && abs(a) < 40)
                        small[j].push_back(a);
                }
    }
    for (auto &row : small)
        for (Z t : row) {
            intern(t);
            for (Z a : {t, L(t), X(t)})
                if (good(a)) {
                    for (double f : {-1., 0., 1.})
                        for (int k = -2; k <= 2; k++)
                            bridge(a + f * lp + (k / 2.) * pi * I, 1);
                    for (double r : {-1., 1.}) {
                        bridge(r * a * pi * I, 1);
                        bridge(r * a * I, 1);
                        bridge(r * a * pi, 1);
                    }
                }
        }
    for (Z t : vector<Z>{pi, -pi, 1 / pi, pi * I, -pi * I, I, -I, pi * I / 2., -pi * I / 2.,
                         2. * pi * I, lp, pi / 2, sqrt(pi), exp(pi), pi * pi})
        bridge(t, 6);
}
int main(int argc, char **argv) {
    if (argc > 3 || (argc > 1 && string(argv[1]) != "C" && string(argv[1]) != "Cinf")) {
        fprintf(stderr, "usage: %s [C|Cinf] [width 1..9]\n", argv[0]);
        return 2;
    }
    bool ext = argc > 1 && string(argv[1]) == "Cinf";
    int width = argc > 2 ? atoi(argv[2]) : 7;
    if (width < 1 || width > 9)
        return 2;
    build(ext, width);
    fprintf(stderr, "%zu targets\n", tab.size());
    unsigned long long probes = 0;
    for (int k = 3; k <= (ext ? 91 : 95); k += 2) {
        for (int i = 1; i < k; i += 2) {
            for (int a : layer[i])
                if (tab[a].k == i && good(tab[a].ex))
                    for (int b : layer[k - i - 1])
                        if (tab[b].k == k - i - 1 && good(tab[b].ln)) {
                            connect(a, b, k);
                            probes++;
                        }
        }
        if (k % 10 == 1 || k == 95)
            fprintf(stderr, "K=%d layer=%zu probes=%llu\n", k, layer[k].size(), probes);
    }
    for (const auto &[name, x] : vector<pair<string, Z>>{
             {"pi", pi}, {"minus_pi", -pi}, {"ln_pi", lp}, {"exp_pi", exp(pi)}}) {
        int i = intern(x);
        if (tab[i].k < 1000)
            printf("%s\t%d\t%s\n", name.c_str(), tab[i].k, word(i).c_str());
    }
}
