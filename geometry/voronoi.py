"""Bounded Voronoi cells constructed by clipping perpendicular bisectors."""

import numpy as np

from .hull import _points


def voronoi_cells(points, bounds=None, eps=1e-10):
    """Map unique site (x, y) tuples to CCW polygon arrays inside *bounds*.

    Duplicate sites share one cell. The optional bounds are (xmin, ymin, xmax,
    ymax); sites outside this box are allowed and may have empty cells.
    """
    sites = _points(points)
    if not len(sites):
        raise ValueError("at least one site is required")
    if bounds is None:
        low = sites.min(axis=0)
        high = sites.max(axis=0)
        padding = max(1.0, float(np.max(high - low)) * 0.1)
        xmin, ymin = low - padding
        xmax, ymax = high + padding
    else:
        box = np.asarray(bounds, dtype=float)
        if box.shape != (4,) or not np.all(np.isfinite(box)):
            raise ValueError("bounds must be four finite coordinates")
        xmin, ymin, xmax, ymax = box
        if xmin >= xmax or ymin >= ymax:
            raise ValueError("bounds must have positive area")
    rectangle = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    cells = {}
    for site in sites:
        polygon = rectangle.copy()
        for other in sites:
            if np.array_equal(site, other) or not len(polygon):
                continue
            normal = other - site
            threshold = (np.dot(other, other) - np.dot(site, site)) / 2
            clipped = []
            for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
                da = float(np.dot(a, normal) - threshold)
                db = float(np.dot(b, normal) - threshold)
                inside_a, inside_b = da <= eps, db <= eps
                if inside_a != inside_b:
                    t = da / (da - db)
                    clipped.append(a + t * (b - a))
                if inside_b:
                    clipped.append(b)
            polygon = np.asarray(clipped, dtype=float).reshape(-1, 2)
            # Remove consecutive repeated vertices left by clipping on an edge.
            if len(polygon) > 1:
                polygon = np.array([p for i, p in enumerate(polygon)
                                    if not np.allclose(p, polygon[i - 1], atol=eps, rtol=0)],
                                   dtype=float).reshape(-1, 2)
        cells[tuple(site)] = polygon
    return cells
