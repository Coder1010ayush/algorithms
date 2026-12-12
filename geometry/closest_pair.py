"""Divide-and-conquer closest pair in O(n log n) time."""

import numpy as np

def closest_pair(points):
    """Return (Euclidean distance, point_a, point_b), with lexicographic ties."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        raise ValueError("points must be a finite (N, 2) array")
    if len(pts) < 2:
        raise ValueError("at least two points are required")
    ordered = sorted(map(tuple, pts))
    for a, b in zip(ordered, ordered[1:]):
        if a == b:
            return 0.0, np.asarray(a), np.asarray(b)

    def distance2(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

    def choose(left, right):
        return min(left, right)

    def solve(xsorted):
        n = len(xsorted)
        if n <= 3:
            best = min((distance2(xsorted[i], xsorted[j]), xsorted[i], xsorted[j])
                       for i in range(n) for j in range(i + 1, n))
            return best, sorted(xsorted, key=lambda p: (p[1], p[0]))
        mid = n // 2
        left, ly = solve(xsorted[:mid])
        right, ry = solve(xsorted[mid:])
        best = choose(left, right)
        ysorted = sorted(ly + ry, key=lambda p: (p[1], p[0]))
        boundary = xsorted[mid][0]
        strip = [p for p in ysorted if (p[0] - boundary) ** 2 <= best[0]]
        for i, a in enumerate(strip):
            for b in strip[i + 1:i + 8]:
                if (b[1] - a[1]) ** 2 > best[0]:
                    break
                best = choose(best, (distance2(a, b), a, b))
        return best, ysorted

    (squared, a, b), _ = solve(ordered)
    return float(np.sqrt(squared)), np.asarray(a), np.asarray(b)
