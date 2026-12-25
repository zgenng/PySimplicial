"""Algorithm 1 on the Moebius band, and the example in Remark III.3."""
from itertools import combinations


def closure(facets):
    return {frozenset(t) for f in facets for size in range(1, len(f) + 1)
            for t in combinations(f, size)}


def strong(faces):
    faces = set(faces)
    while len(faces) > 1:
        maximal = [s for s in faces if not any(s < t for t in faces)]
        for v in sorted(set().union(*maximal)):
            common = set.intersection(*(set(s) for s in maximal if v in s))
            if common - {v}:
                faces = {s for s in faces if v not in s}
                break
        else:
            return False
    return len(faces) == 1


def subcomplexes(simplices, i=0, chosen=frozenset()):
    # Order faces before cofaces. Include a simplex only if its boundary is present.
    if i == len(simplices):
        if chosen:
            yield chosen
        return
    yield from subcomplexes(simplices, i + 1, chosen)
    s = simplices[i]
    if len(s) == 1 or all(s - {v} in chosen for v in s):
        yield from subcomplexes(simplices, i + 1, chosen | {s})


def algorithm_one(facets):
    simplices = sorted(closure(facets), key=lambda s: (len(s), sorted(s)))
    candidates = []
    total = 0
    for u in subcomplexes(simplices):
        total += 1
        if strong(u):
            mask = sum(1 << j for j, s in enumerate(simplices) if s in u)
            candidates.append((mask, u))
    print('Nonempty subcomplexes:', total, 'Strongly collapsible:', len(candidates))
    full = (1 << len(simplices)) - 1
    for q in range(1, len(facets) + 1):
        for family in combinations(candidates, q):
            mask = 0
            for b, u in family:
                mask |= b
            if mask == full:
                return q - 1, [u for b, u in family]
    raise RuntimeError('No cover found')


def remark():
    a = '246 234 468 168 138 348'.split()
    b = '278 356 145'.split()
    facets = sorted(a + b)
    first, second = closure(a), closure(b + ['24'])
    assert first | second == closure(facets)
    assert strong(first) and strong(second) and not strong(closure(facets))
    family = [set(t) for size in range(1, len(facets)+1)
              for t in combinations(facets, size) if strong(closure(t))]
    print('Strongly collapsible facet-generated candidates:', len(family))
    assert all(x | y != set(facets) for x, y in combinations(family, 2))
    assert any(x | y | z == set(facets) for x, y, z in combinations(family, 3))
    print('Remark III.3: minimum cover sizes 2 (unrestricted), 3 (facet-generated)')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable assertions.")
    band = '012 023 034 124 134'.split()
    category, cover = algorithm_one(band)
    assert category == 1 and set().union(*cover) == closure(band)
    print('Moebius band: gscat =', category)
    for member in cover:
        print(' ', sorted(''.join(sorted(s)) for s in member if not any(s < t for t in member)))
    remark()
