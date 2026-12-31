// Strict real EML, numerical screening only. C++17, no external dependencies.
// Leaves are 1. Every expression is a tree, even if table indices are reused.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;
struct Node {
    double x, ex, ln;
    int a, b;
};
vector<Node> tab;
vector<vector<int>> layer;
unordered_set<int64_t> seen;
void add(double x, int a, int b, int n) {
    // Limit both the magnitude and the number of near-duplicates.
    if (!isfinite(x) || abs(x) > 1000 || (abs(x) < 1e-10 && x != 0))
        return;
    if (!seen.insert(llround(asinh(x) * 1e12)).second)
        return;
    layer[n].push_back((int)tab.size());
    tab.push_back({x, (x <= 20 && x >= -35) ? exp(x) : NAN, x > 0 ? log(x) : NAN, a, b});
}
string word(int i) {
    if (!i)
        return "1";
    return word(tab[i].a) + word(tab[i].b) + "E";
}
struct Hit {
    double err;
    int a, b;
    string prefix, suffix;
    bool operator<(const Hit &h) const { return err < h.err; }
};
struct Edge {
    double x;
    int index;
};
vector<Edge> lefts, rights;
const double pi = acos(-1.0);
unsigned long long probes = 0;
priority_queue<Hit> hits;
void join(double goal, double scale, const string &prefix, const string &suffix) {
    size_t j = 0;
    for (const auto &a : lefts) {
        double key = a.x - goal;
        while (j < rights.size() && rights[j].x < key)
            ++j;
        if (j == rights.size())
            break;
        // Both neighbors may matter when rounding to binary64.
        for (size_t t = (j ? j - 1 : j); t <= j; ++t) {
            double err = abs((a.x - rights[t].x) - goal) * scale;
            ++probes;
            if (hits.size() >= 256 && err >= hits.top().err)
                continue;
            hits.push({err, a.index, rights[t].index, prefix, suffix});
            if (hits.size() > 256)
                hits.pop();
        }
    }
}
int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 16;
    if (argc > 2 || n < 4 || n > 18)
        return 2;
    layer.resize(n + 1);
    add(1, -1, -1, 0);
    for (int k = 1; k <= n; k++) {
        for (int i = 0; i < k; ++i)
            for (int a : layer[i])
                for (int b : layer[k - 1 - i])
                    add(tab[a].ex - tab[b].ln, a, b, k);
        fprintf(stderr, "%d %zu %zu\n", 2 * k + 1, layer[k].size(), tab.size());
    }
    seen.clear();
    seen.rehash(0);
    for (int i = 0; i < (int)tab.size(); i++) {
        if (isfinite(tab[i].ex))
            lefts.push_back({tab[i].ex, i});
        if (isfinite(tab[i].ln))
            rights.push_back({tab[i].ln, i});
    }
    auto cmp = [](const Edge &a, const Edge &b) { return a.x < b.x; };
    sort(lefts.begin(), lefts.end(), cmp);
    sort(rights.begin(), rights.end(), cmp);
    join(pi, 1, "", "");
    for (int k = 0; k <= 4; k++)
        for (int i : layer[k]) {
            if (isfinite(tab[i].ex) && tab[i].ex - pi < 6) {
                double goal = exp(tab[i].ex - pi);
                join(goal, 1 / goal, word(i), "E");
            }
            if (isfinite(tab[i].ln) && pi + tab[i].ln > 0)
                join(log(pi + tab[i].ln), pi + tab[i].ln, "", word(i) + "E");
        }
    fprintf(stderr, "%llu comparisons\n", probes);
    while (!hits.empty()) {
        auto h = hits.top();
        hits.pop();
        auto w = h.prefix + word(h.a) + word(h.b) + "E" + h.suffix;
        printf("%zu\t%.18g\t%s\n", w.size(), h.err, w.c_str());
    }
}
