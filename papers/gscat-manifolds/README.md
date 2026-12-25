# Computing Geometric Simplicial Lusternik–Schnirelmann Category of Triangulated Manifolds

## Reproduction

Use Python 3.10 or later and a C++17 compiler with GCC or Clang builtins.
No third-party Python packages are needed. Run the following commands
from this directory (`papers/gscat-manifolds`) with Python assertions enabled.

```sh
python3 small_cases.py
g++ -std=c++17 -O3 lower_bound.cpp -o lower_bound
./lower_bound K2.facets maximal_masks.txt
python3 verify.py
```

## Section III

`small_cases.py` enumerates the 2,495 nonempty subcomplexes of the five-vertex
Möbius band and tests all of them for strong collapsibility. Among the 395
retained candidates, the minimum cover size is two. The returned cover can
differ from the one displayed in Section IV-C.

For Remark III.3 the same script verifies the unrestricted two-member cover
and checks all 511 nonempty facet subsets. Exactly 129 give strongly
collapsible subcomplexes. The minimum restricted cover size is three.

## Section IV-F

`genus_two.json` gives the ordered facets and the covers of K1 and K2.
The two lists are entries 105 and 106 of Lutz's
`manifolds_lex_d2_n10_o1_g2.txt`, respectively. The file `K2.facets`
repeats the second list in the input format for the C++ program.

`lower_bound.cpp` examines all 16,777,215 nonempty triangle supports.
Each component contains at least three vertices, so an admissible support
has Euler characteristic between one and three. After this filter the
program deletes dominated vertices and checks whether only isolated
vertices remain. It finds 19,603 admissible supports and 778 inclusion-maximal
ones. The largest have nine triangles.

The program stores a largest admissible superset of each mask, or zero
if none exists. For each pair of maximal supports with the first containing
triangle 123, it looks up the uncovered mask. No pair can be completed
to a cover by a third admissible support.

`maximal_masks.txt` contains the 778 masks as decimal integers. Bit j-1
represents triangle j in the paper. Recompiling and rerunning the C++
program regenerates this file and establishes completeness. The order of
equal-size masks may vary. The Python verifier checks all listed masks,
their pairwise incomparability and the obstruction using all ordered
pairs and a separate set of submasks.

## Table I and cover certificates

`table_I.json` follows Table I in order. Each entry gives the manifold
name, full facet list and cover. In both JSON files the indices in
`facet_indices` start at one. Each list generates a cover member.
Each ordered pair [v,w] in `deletions` removes v with dominator w.

`verify.py` checks that every facet is covered. At each step it tests
that adjoining w to every current face containing v yields a current
face, then removes all faces containing v. It requires a single vertex
at the end. These checks certify the upper bounds independently of the
randomized search. The topological lower bounds are discussed in the paper.
