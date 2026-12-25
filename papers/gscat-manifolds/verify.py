"""Replay the certificates and independently check the K2 support obstruction."""
import json
from pathlib import Path
from itertools import combinations
from small_cases import closure, strong

ROOT = Path(__file__).resolve().parent


def replay(facets, steps):
    # Work with the full face set. Domination by w is equivalent to
    # s union {w} being a face for every face s containing v.
    faces = closure(facets)
    for v, w in steps:
        assert v != w and frozenset([v]) in faces and frozenset([w]) in faces
        assert all(s | {w} in faces for s in faces if v in s), (v, w)
        faces = {s for s in faces if v not in s}
    assert len(faces) == 1 and len(next(iter(faces))) == 1


def verify(name, entry, bound):
    facets, cover = entry['facets'], entry['cover']
    assert len(cover) == bound + 1
    assert len(set(map(frozenset, facets))) == len(facets)
    assert all(len(set(f)) == len(f) == len(facets[0]) for f in facets)
    required = set(range(1, len(facets) + 1))
    covered = set()
    for member in cover:
        indices = member['facet_indices']
        assert set(indices) <= required and len(indices) == len(set(indices))
        covered.update(indices)
        replay([facets[i - 1] for i in indices], member['deletions'])
    assert covered == required
    print(f'{name}: {len(facets)} facets, {len(cover)} verified members, gscat <= {bound}')


def check_obstruction(facets):
    source = [list(map(int, line.split())) for line in
              (ROOT / 'K2.facets').read_text().splitlines()]
    assert source == facets and len(facets) == 24
    masks = list(map(int, (ROOT / 'maximal_masks.txt').read_text().split()))
    full = (1 << 24) - 1
    assert len(masks) == len(set(masks)) == 778
    assert max(m.bit_count() for m in masks) == 9
    assert all((a & b) not in (a, b) for a, b in combinations(masks, 2))
    contained = {0}
    for m in masks:
        assert 0 < m <= full
        # On this input every maximal admissible support is connected.
        assert strong(closure([t for i, t in enumerate(facets) if m & (1 << i)]))
        sub = m
        while sub:
            contained.add(sub)
            sub = (sub - 1) & m
    # The C++ program establishes completeness. Here we check each pair
    # against the set of all subsets of all possible third members.
    for a in masks:
        for b in masks:
            assert full & ~(a | b) not in contained
    print('K2: 778 maximal supports checked. No three cover all triangles.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without Python optimization so that assertions are enabled.')
    table = json.loads((ROOT / 'table_I.json').read_text())
    bounds = dict(RP3=3, L3_1=3, CP2=2, S2xS2=2, S2xS2_connected_sum=3,
                  RP4=4, K3=6, S3xS2=2, S3xS3=3, HP2=3)
    assert table.keys() == bounds.keys()
    for key, value in bounds.items():
        verify(key, table[key], value)
    genus = json.loads((ROOT / 'genus_two.json').read_text())
    verify('K1', genus['K1'], 2)
    verify('K2', genus['K2'], 3)
    check_obstruction(genus['K2']['facets'])
