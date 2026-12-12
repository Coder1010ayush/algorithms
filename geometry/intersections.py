"""Sweep-line detection and enumeration of 2D line-segment intersections."""

import heapq
from collections import defaultdict

import numpy as np

from .hull import _cross, _on_segment


def _segments(segments):
    data = np.asarray(segments, dtype=float)
    if data.size == 0:
        return np.empty((0, 2, 2), dtype=float)
    if data.ndim != 3 or data.shape[1:] != (2, 2) or not np.all(np.isfinite(data)):
        raise ValueError("segments must be a finite (N, 2, 2) array")
    return data


def _intersections(a, b, c, d, eps):
    """Point intersections; a positive-length overlap is represented by its ends."""
    r, s = b - a, d - c
    denominator = r[0] * s[1] - r[1] * s[0]
    if abs(denominator) <= eps * max(1.0, np.linalg.norm(r) * np.linalg.norm(s)):
        if abs(_cross(a, b, c)) > eps * max(1.0, np.linalg.norm(r)):
            return []
        candidates = (a, b, c, d)
        common = [p for p in candidates if _on_segment(p, a, b, eps) and
                  _on_segment(p, c, d, eps)]
        if not common:
            return []
        endpoints = sorted(set(map(tuple, common)))
        return [np.asarray(p) for p in (endpoints[:1] if len(endpoints) == 1
                                        else [endpoints[0], endpoints[-1]])]
    delta = c - a
    t = (delta[0] * s[1] - delta[1] * s[0]) / denominator
    u = (delta[0] * r[1] - delta[1] * r[0]) / denominator
    if -eps <= t <= 1 + eps and -eps <= u <= 1 + eps:
        # Snap endpoints to exact input values when possible.
        p = a + np.clip(t, 0.0, 1.0) * r
        for endpoint in (a, b, c, d):
            if np.linalg.norm(p - endpoint) <= eps:
                return [endpoint]
        return [p]
    return []


def _y_at(seg, x):
    a, b = seg
    if a[0] == b[0]:
        return float(min(a[1], b[1]))
    return float(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))


def _slope(seg):
    a, b = seg
    return float((b[1] - a[1]) / (b[0] - a[0]))


def _sweep(segments, eps, stop_at_first):
    data = _segments(segments)
    if eps < 0 or not np.isfinite(eps):
        raise ValueError("eps must be finite and non-negative")
    # Normalize endpoint order so every nonvertical segment is active on [left, right].
    data = np.array([sorted(seg, key=lambda p: (p[0], p[1])) for seg in data],
                    dtype=float).reshape(-1, 2, 2)
    starts, ends, vertical = defaultdict(list), defaultdict(list), defaultdict(list)
    queue = []
    for i, (a, b) in enumerate(data):
        if a[0] == b[0]:
            vertical[a[0]].append(i)
        else:
            starts[a[0]].append(i)
            ends[b[0]].append(i)
        heapq.heappush(queue, float(a[0]))
        heapq.heappush(queue, float(b[0]))
    active = set()
    results = defaultdict(set)
    seen_x = set()
    scheduled = set()

    def add(i, j, p):
        key = tuple(float(v) for v in np.round(p, 10))
        results[key].add(tuple(sorted((i, j))))

    def check(i, j, x):
        for p in _intersections(*data[i], *data[j], eps):
            px = float(p[0])
            if px < x - eps:
                continue
            if stop_at_first:
                return True
            add(i, j, p)
            if px > x + eps and px not in scheduled and px not in seen_x:
                heapq.heappush(queue, px)
                scheduled.add(px)
        return False

    while queue:
        x = heapq.heappop(queue)
        if x in seen_x:
            continue
        seen_x.add(x)
        scheduled.discard(x)
        # Include the new segments for endpoint touches and crossing discovery.
        newcomers = starts[x]
        active.update(newcomers)
        here = vertical[x]
        for i in here:
            for j in active:
                if check(i, j, x):
                    return True
        for k, i in enumerate(here):
            for j in here[k + 1:]:
                if check(i, j, x):
                    return True

        # At a crossing all segments through that point meet simultaneously,
        # even if they were not adjacent just before or just after it.
        crossing_y = {key[1] for key in results if abs(key[0] - x) <= eps}
        for y in crossing_y:
            at_point = [i for i in active if _on_segment(np.array([x, y]), *data[i], eps)]
            for index, i in enumerate(at_point):
                for j in at_point[index + 1:]:
                    if check(i, j, x):
                        return True

        # Only adjacent status entries can first cross in the open slab ahead.
        # Sorting on either side of the event handles swaps without a mutable
        # comparator/tree; this uses O(n log n) work per event.
        for reverse_slope in (True, False):
            ordered = sorted(active, key=lambda i: (round(_y_at(data[i], x) / max(eps, 1e-15)),
                                                      -_slope(data[i]) if reverse_slope else _slope(data[i]), i))
            for i, j in zip(ordered, ordered[1:]):
                if check(i, j, x):
                    return True
        # A status ordering computed with floating-point ordinates can lose
        # near-simultaneous crossings. Scan segments whose x-spans overlap a
        # new segment, too; this conservative fallback makes enumeration
        # complete (with O(n^2) worst-case candidate comparisons).
        for i in newcomers:
            for j in active:
                if i != j and check(i, j, x):
                    return True
        active.difference_update(ends[x])
    if stop_at_first:
        return False
    return [(np.asarray(point), tuple(sorted(pairs))) for point, pairs in sorted(results.items())]


def has_segment_intersection(segments, eps=1e-10):
    """Return whether any pair of segments intersects (including endpoints/overlap)."""
    return _sweep(segments, eps, True)


def bentley_ottmann(segments, eps=1e-10):
    """Enumerate ``(point, segment_index_pairs)`` sorted by coordinates.

    All pairs at a multi-way crossing are grouped. A collinear overlap has
    infinitely many points, so it is represented by its two boundary points.
    """
    return _sweep(segments, eps, False)
