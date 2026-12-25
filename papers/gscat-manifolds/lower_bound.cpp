#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
using namespace std;
using U = uint32_t;
using E = uint64_t;
vector<int> triangles;
// Remove dominated vertices until the remaining facets are singletons.
// This accepts precisely complexes whose components are strongly collapsible.
int strong(U mask) {
    int f[24], nf = 0, vset = 0;
    while (mask) {
        int i = __builtin_ctz(mask);
        mask &= mask - 1;
        f[nf++] = triangles[i];
        vset |= triangles[i];
    }
    while (__builtin_popcount((unsigned)vset) > 1) {
        int cut = -1;
        for (int v = 0; v < 10; v++)
            if (vset & (1 << v)) {
                int common = 1023;
                for (int j = 0; j < nf; j++)
                    if (f[j] & (1 << v))
                        common &= f[j];
                if (common & ~(1 << v)) {
                    cut = v;
                    break;
                }
            }
        if (cut < 0) {
            for (int j = 0; j < nf; j++)
                if (__builtin_popcount((unsigned)f[j]) > 1)
                    return 0;
            return 1;
        }
        vset &= ~(1 << cut);
        for (int j = 0; j < nf; j++)
            f[j] &= ~(1 << cut);
        int g[24], ng = 0;
        for (int j = 0; j < nf; j++)
            if (f[j]) {
                bool keep = true;
                for (int k = 0; k < nf; k++)
                    if (k != j && ((f[j] & f[k]) == f[j]) && (f[j] != f[k] || k < j)) {
                        keep = false;
                        break;
                    }
                if (keep)
                    g[ng++] = f[j];
            }
        copy(g, g + ng, f);
        nf = ng;
    }
    return 1;
}
int main(int argc, char **argv) {
    if (argc < 2) {
        cerr << "usage: lower_bound K2.facets [maximal_masks.txt]" << endl;
        return 2;
    }
    ifstream input(argv[1]);
    int a, b, c;
    while (input >> a >> b >> c) {
        if (!(1 <= a && a < b && b < c && c <= 10))
            return 2;
        int t = (1 << (a - 1)) | (1 << (b - 1)) | (1 << (c - 1));
        if (find(triangles.begin(), triangles.end(), t) != triangles.end())
            return 2;
        triangles.push_back(t);
    }
    if (triangles.size() != 24)
        return 2;
    int edgeidx[10][10] = {}, ne = 0;
    for (int i = 0; i < 10; i++)
        for (int j = i + 1; j < 10; j++)
            edgeidx[i][j] = ne++;
    E em[24];
    for (int t = 0; t < 24; t++) {
        em[t] = 0;
        for (int i = 0; i < 10; i++)
            for (int j = i + 1; j < 10; j++)
                if ((triangles[t] & (1 << i)) && (triangles[t] & (1 << j)))
                    em[t] |= E(1) << edgeidx[i][j];
    }
    static E edges[2][4096];
    static int vertices[2][4096];
    for (int h = 0; h < 2; h++)
        for (int m = 1; m < 4096; m++) {
            int b = __builtin_ctz(m), p = m & (m - 1);
            edges[h][m] = edges[h][p] | em[h * 12 + b];
            vertices[h][m] = vertices[h][p] | triangles[h * 12 + b];
        }
    // The facets have indices 0,...,23 in the order of K2.facets.
    const U ALL = (1 << 24) - 1;
    vector<U> best(1 << 24, 0), candidates;
    for (U m = 1; m <= ALL; m++) {
        E es = edges[0][m & 4095] | edges[1][m >> 12];
        int vs = vertices[0][m & 4095] | vertices[1][m >> 12];
        // Each component has at least three vertices; there can be at most 3.
        // For strongly collapsible components chi equals the component count.
        int chi = __builtin_popcount((unsigned)vs) - __builtin_popcountll(es) +
                  __builtin_popcount(m);
        if (chi < 1 || chi > 3)
            continue;
        if (strong(m)) {
            best[m] = m;
            candidates.push_back(m);
        }
    }
    cerr << "componentwise strongly collapsible candidates " << candidates.size() << endl;
    // best[D] stores a largest eligible triangle mask containing D.
    for (int b = 0; b < 24; b++)
        for (U base = 0; base <= ALL; base += U(2) << b)
            for (U x = 0; x < (U(1) << b); x++) {
                U m = base + x, s = best[m | (1 << b)];
                if (__builtin_popcount(s) > __builtin_popcount(best[m]))
                    best[m] = s;
            }
    vector<U> maximal;
    for (U c : candidates)
        if (best[c] == c)
            maximal.push_back(c);
    sort(maximal.begin(), maximal.end(),
         [](U a, U b) { return __builtin_popcount(a) > __builtin_popcount(b); });
    if (maximal.empty())
        return 2;
    cerr << "maximal candidates " << maximal.size() << " maximum size "
         << __builtin_popcount(maximal[0]) << endl;
    if (argc > 2) {
        ofstream output(argv[2]);
        for (U c : maximal)
            output << c << "\n";
        if (!output)
            return 2;
    }
    // Any three-cover can be enlarged to maximal candidates and ordered
    // so that the first member contains facet 0.
    for (U a : maximal)
        if (a & 1)
            for (U b : maximal) {
                U need = ALL & ~(a | b), c = best[need];
                if (c) {
                    cout << a << " " << b << " " << c << endl;
                    return 1;
                }
            }
    cout << "NO THREE-COVER AMONG TRIANGLE SUBCOMPLEXES WITH STRONGLY COLLAPSIBLE COMPONENTS"
         << endl;
}
