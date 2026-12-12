"""Convex hulls, with optional retention of every boundary point."""

import numpy as np


def _points(points):
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.empty((0, 2), dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or not np.all(np.isfinite(array)):
        raise ValueError("points must be a finite (N, 2) array")
    return np.unique(array, axis=0)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(p, a, b, eps):
    scale = max(1.0, np.linalg.norm(b - a))
    return (abs(_cross(a, b, p)) <= eps * scale and
            np.dot(p - a, p - b) <= eps * scale)


def _boundary(points, vertices, eps):
    if len(vertices) <= 1:
        return vertices
    if len(vertices) == 2:
        a, b = vertices
        return np.array(sorted(points, key=lambda p: float(np.dot(p - a, b - a))))
    result = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = sorted((p for p in points if _on_segment(p, a, b, eps)),
                      key=lambda p: float(np.dot(p - a, b - a)))
        result.extend(edge[:-1])
    return np.asarray(result, dtype=float)


def graham_scan(points, include_collinear=True, eps=1e-10):
    """Return unique hull points counterclockwise, beginning at leftmost/lower point.

    For all-collinear input the returned points run from one endpoint to the other.
    """
    pts = _points(points)
    if len(pts) < 3:
        return pts
    pivot = pts[0]
    others = sorted(pts[1:], key=lambda p: float(np.arctan2(p[1] - pivot[1],
                                                            p[0] - pivot[0])))
    # Near-collinear rays can have slightly different computed angles. Sort each
    # such ray by distance so the scan always keeps its farthest extreme point.
    ordered = []
    for p in others:
        if not ordered or abs(_cross(pivot, ordered[-1][0], p)) > eps:
            ordered.append([p])
        else:
            ordered[-1].append(p)
    others = [p for ray in ordered
              for p in sorted(ray, key=lambda q: float(np.dot(q - pivot, q - pivot)))]
    stack = [pivot]
    for p in others:
        while len(stack) > 1 and _cross(stack[-2], stack[-1], p) <= eps:
            stack.pop()
        stack.append(p)
    vertices = np.array(stack)
    return _boundary(pts, vertices, eps) if include_collinear else vertices


def jarvis_march(points, include_collinear=True, eps=1e-10):
    """Gift-wrap the extreme vertices and optionally restore boundary sites."""
    pts = _points(points)
    if len(pts) < 3:
        return pts
    start = 0
    hull = []
    current = start
    while True:
        hull.append(pts[current])
        candidate = next(i for i in range(len(pts)) if i != current)
        for i in range(len(pts)):
            if i == current or i == candidate:
                continue
            turn = _cross(pts[current], pts[candidate], pts[i])
            if turn < -eps or (abs(turn) <= eps and
                              np.dot(pts[i] - pts[current], pts[i] - pts[current]) >
                              np.dot(pts[candidate] - pts[current], pts[candidate] - pts[current])):
                candidate = i
        current = candidate
        if current == start:
            break
    vertices = np.array(hull)
    # The gift-wrapping orientation can depend on candidate ordering.
    if len(vertices) > 2 and _cross(*vertices[:3]) < 0:
        vertices = np.concatenate((vertices[:1], vertices[:0:-1]))
    return _boundary(pts, vertices, eps) if include_collinear else vertices
