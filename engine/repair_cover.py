"""Verify the owned affine cover of the projective blowups over a deleted centre.

A point in the image of each repair chart does not establish coverage of
the exceptional projective fibre. Rebuild the local blowups on the saved
parent equation and verify the supplied chart partition over that fibre.
"""
from collections import Counter, defaultdict
from dataclasses import replace

from .affine_kernel import pullbacks
from .blowup_ideal import ideal_basis, radical_subset
from .chart_expressions import chart_expressions
from .groebner import groebner
from .native_polynomial import row as native_row
from .local_blowups import GiveUp, _covers, _dimension, _is_strict, _present, acampo_over, time_limit_passed


def chart_signature(variables, ambient, coordinates, components):
    """Exact embedded chart equations in a fixed order of named coordinates."""
    variables = tuple(sorted(variables, key=lambda v: v.name))
    quotient = groebner(ambient, variables)
    images = tuple(sorted((name, quotient.reduce(f)[1]) for name, f in coordinates))
    divisors = tuple(sorted((name, n, ideal_basis(variables, (*ambient, *ideal)))
                            for name, n, ideal in components))
    return variables, tuple(quotient.exprs), images, divisors


def projected_patch(index, parent, chart, labels=None):
    """Compose a local blowup chart with its parent and retain its owned fibre."""
    local = dict(chart.coordinates)
    mapping = tuple(local[v.name] for v in parent.variables)
    images = pullbacks(chart.variables, mapping, parent.variables, (f for _, f in parent.coordinates))
    labels = labels or {}
    return replace(chart, coordinates=tuple(zip(dict(parent.coordinates), images)), fibre=images,
                   region=tuple(dict.fromkeys((*chart.region, *chart.fibre))),
                   components=tuple((labels.get(label, label), n, nu, ideal)
                                    for label, n, nu, ideal in chart.components),
                   repair_projection=(index, mapping))


def _owned_signature(chart, variables):
    # Variable slots express the proposed isomorphism of affine presentations.
    # The reduced ideal verifies the ambient isomorphism. Equality of the
    # parent coordinates modulo that ideal then verifies the isomorphism over
    # the parent. A purported relabelling has no evidential value by itself.
    rename = dict(zip(chart.variables, variables))
    def ideal(polys):
        return tuple(f.xreplace(rename) for f in polys)
    ambient = ideal(chart.ambient)
    quotient = groebner(ambient, variables)
    mapping = tuple(quotient.reduce(f)[1] for f in ideal(chart.repair_projection[1]))
    owned = ideal_basis(variables, (*ambient, *ideal(chart.fibre), *ideal(chart.region)))
    holes = tuple(ideal_basis(variables, (*owned, *ideal(hole))) for hole in chart.removed)
    components = Counter((label if _is_strict(label) else None, n, nu,
                          ideal_basis(variables, (*ambient, *ideal(divisor))))
                         for label, n, nu, divisor in chart.components)
    return (tuple(quotient.exprs), mapping, owned, frozenset(h for h in holes if h != (1,)),
            frozenset(components.items()))


def _lifted_centre(parent, centre, children, count):
    """Recover the graph of the archive's finite separating parameter.

    Project the owned fibre of a repair chart to (parent, parameter). Its
    image is closed once finite. Prove that its projection is precisely the
    deleted centre, with one lift per point and per parameter value.
    """
    from .newton_repair import supported_rows
    from .atlas import _field_relation
    from .constructible_euler import euler_characteristic
    api = chart_expressions(parent.variables)
    coords = parent.variables
    targets = tuple(api.Dummy("repair_axis") for _ in coords)
    restore = dict(zip(targets, coords))
    for c in children:
        if len(c.ambient) != 1 or len(c.ambient[0].free_symbols) != 1:
            continue
        t, = c.ambient[0].free_symbols
        minimal = c.ambient[0]
        if not _field_relation(t, minimal, count):
            continue
        # Parent and child coordinate names are local. A child parameter
        # may have the same spelling as an unrelated parent coordinate.
        parameter = t if t not in coords else api.Dummy("repair_parameter")
        rename = {**restore, t: parameter}
        ring = (*[v for v in c.variables if v != t], *targets, t)
        graph = (*c.ambient, *c.fibre, *c.region, *(v-g for v,g in zip(targets,c.repair_projection[1])))
        for unit in _covers(c.variables, c.removed):
            inverse = api.Dummy("repair_open")
            basis = groebner((*graph, 1-inverse*unit), (inverse,*ring), order="lex")
            columns = tuple(range(len(ring)-len(targets), len(ring)+1))
            image = tuple(g.xreplace(rename) for g in supported_rows((inverse,*ring), basis.exprs, columns))
            if image == (1,) or _dimension((*coords,parameter), image) != 0:
                continue
            projected = groebner(image, (parameter,*coords), order="lex")
            closed = supported_rows((parameter,*coords), projected.exprs, tuple(range(1,len(coords)+1)))
            if (radical_subset(coords, closed, centre) and radical_subset(coords, centre, closed)
                    and euler_characteristic((*coords,parameter), image) == count):
                pure = supported_rows((*coords,parameter), image, [len(coords)], exact=True)
                fibre = tuple(g for g in image if g not in pure)
                return (*coords,parameter), (minimal.xreplace({t: parameter}),), fibre
    return None


def _local_pivots(index, parent, centre, children):
    """Replay the smooth local blowups, with all standard projective opens."""
    from .constructible_euler import euler_characteristic
    coords = parent.variables
    if _dimension(coords, centre) != 0:
        return None
    count = euler_characteristic(coords, centre)
    if count == 1:
        space, relation, fibre = coords, (), centre
    else:
        lift = _lifted_centre(parent, centre, children, count)
        if lift is None:
            return None
        space, relation, fibre = lift
    try:
        _, _, charts, _ = acampo_over(space, parent.components, fibre, ambient=relation,
                                      dimension=len(coords), count_strata=False)
    except GiveUp:
        # Running out of time proves nothing about the cover, and the
        # answers above it are cached: let the timeout reach the caller.
        if time_limit_passed():
            raise
        return None
    return [projected_patch(index, parent, c) for c in charts]


def _common_parameter(chart, parameter):
    """Align an unmarked finite parameter for comparing all of its conjugates."""
    if not chart.ambient:
        return chart
    from .atlas import _field_relation
    from .atlas_finite import _extend_chart, _integer_polynomial
    from .marked_field import flint_literal
    if len(chart.ambient) != 1:
        return None
    relation, = chart.ambient
    if len(relation.free_symbols) != 1:
        return None
    t, = relation.free_symbols
    coeffs = tuple(_integer_polynomial(t, relation))
    if len(coeffs) != 1:
        return None
    degree = len(coeffs[0])-1
    if not _field_relation(t, relation, degree):
        return None
    mark = flint_literal(coeffs[0], 1)
    field = parameter, relation.xreplace({t: parameter}), degree, mark
    return _extend_chart(replace(chart, coefficient_field=(t,relation,degree,mark)), field, parameter)


def _uncovered(chart, opens):
    """Does this owned locus contain a point outside a union of locally closed subsets?"""
    def uncovered(i, equations, holes):
        if not _present(chart.variables, equations, holes):
            return False
        if i == len(opens):
            return True
        closed, excluded = opens[i]
        # The complement of V(I) minus union V(J) is D(I) union the V(J).
        if closed and uncovered(i+1, equations, (*holes, closed)):
            return True
        return any(uncovered(i+1, (*equations,*hole), holes) for hole in excluded)

    return uncovered(0, (*chart.ambient,*chart.fibre,*chart.region), chart.removed)


def _divisors_agree(chart, other, move, excluded):
    """Match the divisors on the common open, including the strict transform."""
    variables = chart.variables
    def visible(components, transport):
        groups = defaultdict(list)
        for label, n, nu, generators in components:
            ideal = tuple(transport(g) for g in generators)
            if _present(variables, (*chart.ambient,*ideal), excluded):
                groups[(label if _is_strict(label) else None, n, nu)].append(ideal)
        return groups

    local = visible(chart.components, lambda g: g)
    pulled = visible(other.components, move)
    if local.keys() != pulled.keys():
        return False

    def contains(ideal, polynomials):
        return all(not _present(variables, (*chart.ambient,*ideal), (*excluded,(g,))) for g in polynomials)

    for key, ideals in local.items():
        matches = pulled[key]
        if len(matches) != len(ideals):
            return False
        for ideal in ideals:
            for j, other_ideal in enumerate(matches):
                if contains(ideal, other_ideal) and contains(other_ideal, ideal):
                    matches.pop(j)
                    break
            else:
                return False
    return True


def _cover_by_transitions(reference, supplied):
    """Check coverage and unique ownership for different affine presentations.

    Identify the two locally owned fibres only where the birational maps in
    both directions are regular. Over each projective pivot, the inverse
    images of the archive's owners must be a disjoint cover. Conversely
    every archived point must occur on the projective model. This permits
    different affine coordinates and refinements of the original partition.
    """
    from .repair_gluing import transition_on_field_sheet
    parameter = chart_expressions(reference[0].variables).Dummy("cover_parameter")
    sides = [[_common_parameter(c, parameter) for c in family] for family in (reference,supplied)]
    if any(c is None for side in sides for c in side):
        return False
    reference, supplied = sides
    in_reference = [[] for _ in reference]
    in_supplied = [[] for _ in supplied]

    def owned_trace(target, direct, reverse):
        move, poles = direct
        _, other_poles = reverse
        return (tuple(move(g) for g in (*target.fibre,*target.region)),
                (*poles, *(tuple(move(g) for g in hole) for hole in other_poles)))

    for i, a in enumerate(reference):
        for j, b in enumerate(supplied):
            if a.coefficient_field != b.coefficient_field:
                continue
            forward = transition_on_field_sheet(a,b,a.repair_projection[1],b.repair_projection[1])
            reverse = transition_on_field_sheet(b,a,b.repair_projection[1],a.repair_projection[1])
            if forward is None or reverse is None:
                return False
            closed, holes = owned_trace(b, forward, reverse)
            base = (*a.ambient,*a.region,*a.fibre,*closed)
            excluded = (*a.removed,*holes)
            if not _present(a.variables, base, excluded):
                continue
            if not _divisors_agree(a,b,forward[0],excluded):
                return False
            if any(_present(a.variables, (*base,*other), (*excluded,*removed))
                   for other,removed in in_reference[i]):
                return False
            in_reference[i].append((closed, holes))
            in_supplied[j].append(owned_trace(a, reverse, forward))
    return (not any(_uncovered(c, opens) for c, opens in zip(reference, in_reference))
            and not any(_uncovered(c, opens) for c, opens in zip(supplied, in_supplied)))


def _presentation(chart):
    """The generators of a repair chart as it was written, by the position of its variables.

    Two charts with the same presentation are the same chart: the same
    equations in the same variables, with the same map to the parent, the
    same owned points and the same divisors. Nothing is computed, so a
    different presentation of the same chart is not recognised here.
    """
    def rows(polys):
        return frozenset(native_row(chart.variables, f) for f in polys)
    return (len(chart.variables), rows(chart.ambient),
            tuple(native_row(chart.variables, f) for f in chart.repair_projection[1]),
            rows((*chart.fibre, *chart.region)), frozenset(map(rows, chart.removed)),
            frozenset(Counter((label if _is_strict(label) else None, n, nu, rows(divisor))
                              for label, n, nu, divisor in chart.components).items()))


def _same_patches(reference, children):
    """The supplied charts are those of the replay, or another presentation of their cover."""
    api = chart_expressions((reference or children)[0].variables)
    axes = {}

    def signature(c):
        n = len(c.variables)
        if n not in axes:
            axes[n] = tuple(api.Dummy("pivot_axis") for _ in range(n))
        return _owned_signature(c, axes[n])

    # A record of this engine has the charts of the replay as they are
    # written. Those are paired first, and only the charts left on either
    # side are compared through reduced bases, which can be far more
    # expensive than the blowups for a strict transform on a graph chart.
    # A pair of equal charts has equal signatures, so removing it from both
    # sides changes neither the equality nor the inclusions tested below.
    written = defaultdict(list)
    for c in children:
        written[_presentation(c)].append(c)
    replayed = []
    for c in reference:
        same = written.get(_presentation(c))
        if same:
            same.pop()
        else:
            replayed.append(c)
    left = [c for group in written.values() for c in group]
    if not left or not replayed:
        return not left and not replayed
    recorded = Counter(signature(c) for c in left)
    expected = Counter(signature(c) for c in replayed)
    # Exact copies cannot make up a missing nonempty pivot and cannot
    # own its points twice. More general presentations need transition
    # tests on their actual locally closed regions.
    return recorded == expected or not (recorded <= expected or expected <= recorded) and _cover_by_transitions(
        reference, children)


def _verify_atlas_cover(charts, links):
    """The repairs of an atlas whose centres are curves, against their replay.

    The blowups along curves start from all the parents at once
    (newton_repair.atlas_blowups). Replayed from the saved parents with
    nothing removed, they must remove the same centres from each parent and
    give the supplied charts over it.
    """
    from .newton_repair import atlas_blowups
    parents = [i for i, c in enumerate(charts) if not c.repair_projection]
    if any(charts[i].ambient or charts[i].coefficient_field for i in parents) or not set(links) <= set(parents):
        return False
    start = [replace(charts[i], removed=(), coordinates=tuple((v.name, v) for v in charts[i].variables))
             for i in parents]
    try:
        removed, patches, _ = atlas_blowups(start, len(start[0].variables))
    except GiveUp:
        if time_limit_passed():
            raise
        return False
    for k, i in enumerate(parents):
        parent = charts[i]
        holes = list(removed.get(k, ()))
        if len(holes) != len(parent.removed):
            return False
        for hole in parent.removed:
            match = next((h for h in holes if radical_subset(parent.variables, h, hole)
                          and radical_subset(parent.variables, hole, h)), None)
            if match is None:
                return False
            holes.remove(match)
        reference = [projected_patch(i, parent, c) for c in patches.get(k, ())]
        children = links.get(i, [])
        if bool(reference) != bool(children) or reference and not _same_patches(reference, children):
            return False
    return bool(links)


def verify_repair_cover(charts):
    """Each supplied repair has exactly one owner for each local blowup patch."""
    links = defaultdict(list)
    for c in charts:
        if c.repair_projection:
            links[c.repair_projection[0]].append(c)
    if any(_dimension(c.variables, hole) > 0 for c in charts if not c.repair_projection for hole in c.removed):
        return _verify_atlas_cover(charts, links)
    for index, children in links.items():
        if not 0 <= index < len(charts):
            return False
        parent = charts[index]
        if parent.ambient or parent.coefficient_field or parent.repair_projection or not parent.removed:
            return False
        reference = []
        for centre in parent.removed:
            pivots = _local_pivots(index, parent, centre, children)
            if pivots is None:
                return False
            reference.extend(pivots)
        if not _same_patches(reference, children):
            return False
    return bool(links)
