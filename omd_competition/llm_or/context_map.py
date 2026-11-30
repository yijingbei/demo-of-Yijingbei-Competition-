"""Compact approximate coastline for LLM context; never used for routing."""
import math


def _distance(point, first, last):
    delta = [last[i]-first[i] for i in (0, 1)]
    square = sum(x*x for x in delta)
    fraction = max(0., min(1., sum((point[i]-first[i])*delta[i] for i in (0, 1))/square)) if square else 0.
    return math.hypot(*(point[i]-first[i]-fraction*delta[i] for i in (0, 1)))


def _simplify(points, tolerance):
    keep, stack = {0, len(points)-1}, [(0, len(points)-1)]
    while stack:
        first, last = stack.pop()
        if last-first < 2:
            continue
        index = max(range(first+1, last), key=lambda i: _distance(points[i], points[first], points[last]))
        if _distance(points[index], points[first], points[last]) > tolerance:
            keep.add(index)
            stack.extend([(first, index), (index, last)])
    return [points[i] for i in sorted(keep)]


def compact_map(nav, tolerance=100.):
    for region in nav.get('land_regions', []):
        points = region.get('coordinates_m', [])
        if region.get('geometry_type') != 'polygon' or len(points) <= 80:
            continue
        ring = points if points[0] == points[-1] else [*points, points[0]]
        simple = _simplify(ring, tolerance)
        if len(simple) >= 4:
            region['coordinates_m'] = simple[:-1]
            region['llm_summary'] = {'original_vertices': len(points),
                                     'approximation_tolerance_m': tolerance}
    nav['scope'] = ('Approximate local planning summary only. Native geometry is unchanged; '
                    'the executor routes and validates against every original polygon.')
    return nav
