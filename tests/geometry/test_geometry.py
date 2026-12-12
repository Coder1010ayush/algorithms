import itertools

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from geometry import (bentley_ottmann, closest_pair, graham_scan,
                      has_segment_intersection, jarvis_march, voronoi_cells)


@pytest.mark.parametrize("algorithm", [graham_scan, jarvis_march])
def test_hull_square_with_boundary_points(algorithm):
    points = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2),
              (0, 2), (0, 1), (1, 1), (0, 0)]
    expected = np.array(points[:8], dtype=float)
    np.testing.assert_array_equal(algorithm(points), expected)
    np.testing.assert_array_equal(algorithm(points, include_collinear=False),
                                  expected[[0, 2, 4, 6]])
    np.testing.assert_array_equal(algorithm([(0, 0), (1, 0), (2, 0)]),
                                  [[0, 0], [1, 0], [2, 0]])
    np.testing.assert_array_equal(algorithm([(0, 0), (1, 0), (2, 0)], False),
                                  [[0, 0], [2, 0]])
    assert algorithm([]).shape == (0, 2)


def test_hull_random_matches_scipy(rng):
    for _ in range(20):
        points = rng.uniform(-5, 5, (25, 2))
        expected = {tuple(p) for p in points[ConvexHull(points).vertices]}
        for algorithm in (graham_scan, jarvis_march):
            result = algorithm(points, include_collinear=False)
            assert set(map(tuple, result)) == expected
            assert result[0].tolist() == min(map(list, result))


def test_graham_scan_collinear_float_rays_keep_extreme_corners():
    points = [(0.0, 0.0), (4.3, 5.59), (12.9, 16.77), (5.0, 20.0)]
    expected_corners = {(0.0, 0.0), (12.9, 16.77), (5.0, 20.0)}
    assert set(map(tuple, graham_scan(points, include_collinear=False))) == expected_corners
    assert set(map(tuple, graham_scan(points, include_collinear=True))) == set(points)

    points = [(0.0, 0.0), (4.3, 5.59), (12.9, 16.77), (100.0, 0.0)]
    assert set(map(tuple, graham_scan(points, include_collinear=False))) == {
        (0.0, 0.0), (12.9, 16.77), (100.0, 0.0)
    }


def test_closest_pair_duplicates_and_invalid():
    distance, a, b = closest_pair([[1, 2], [0, 0], [1, 2]])
    assert distance == 0 and a.tolist() == b.tolist() == [1, 2]
    with pytest.raises(ValueError):
        closest_pair([[1, 2]])
    with pytest.raises(ValueError):
        closest_pair([[0, float("nan")], [1, 1]])


def test_closest_pair_random_matches_brute_force(rng):
    for n in (2, 3, 4, 12, 70):
        points = rng.normal(size=(n, 2))
        expected = min(np.linalg.norm(points[i] - points[j])
                       for i, j in itertools.combinations(range(n), 2))
        distance, a, b = closest_pair(points)
        assert distance == pytest.approx(expected)
        assert np.linalg.norm(a - b) == pytest.approx(distance)


def test_intersections_overlap_vertical_shared_and_multiway():
    segments = [((0, 0), (4, 0)), ((1, 0), (3, 0)),
                ((2, -2), (2, 2)), ((0, -2), (4, 2)),
                ((0, 2), (4, -2)), ((4, 0), (4, 1))]
    hits = bentley_ottmann(segments)
    found = {tuple(point): set(pairs) for point, pairs in hits}
    assert {(1, 0), (2, 0), (3, 0), (4, 0)}.issubset(found)
    assert (0, 1) in found[(1, 0)] and (0, 1) in found[(3, 0)]
    assert set(itertools.combinations(range(5), 2)) - {(0, 1)} == found[(2, 0)]
    assert (0, 5) in found[(4, 0)]
    assert has_segment_intersection(segments)
    assert not has_segment_intersection([((0, 0), (1, 0)), ((2, 0), (3, 0))])
    assert bentley_ottmann([]) == []


def _brute_pair_hits(segments):
    # Independent orientation test for integer segments (non-collinear random data).
    def orient(a, b, c):
        u, v = np.subtract(b, a), np.subtract(c, a)
        return u[0] * v[1] - u[1] * v[0]
    result = set()
    for i, j in itertools.combinations(range(len(segments)), 2):
        a, b = segments[i]
        c, d = segments[j]
        if orient(a, b, c) * orient(a, b, d) <= 0 and orient(c, d, a) * orient(c, d, b) <= 0:
            if (max(min(a[0], b[0]), min(c[0], d[0])) <=
                    min(max(a[0], b[0]), max(c[0], d[0])) and
                    max(min(a[1], b[1]), min(c[1], d[1])) <=
                    min(max(a[1], b[1]), max(c[1], d[1]))):
                result.add((i, j))
    return result


def test_intersections_random_against_brute_force(rng):
    for _ in range(150):
        segments = rng.integers(-10, 11, size=(8, 2, 2))
        expected = _brute_pair_hits(segments)
        actual = {pair for _, pairs in bentley_ottmann(segments) for pair in pairs}
        assert actual == expected, (sorted(expected - actual), [(pair, segments[list(pair)].tolist()) for pair in sorted(expected - actual)], sorted(actual - expected))
        assert has_segment_intersection(segments) == bool(expected)


def test_voronoi_corner_grazing_empty_cell_has_two_columns():
    cells = voronoi_cells([(0, 0), (1, -1), (1, 1)], bounds=(-1, -1, 0, 0))
    assert cells[(1.0, -1.0)].shape == (0, 2)
    assert all(cell.ndim == 2 and cell.shape[1] == 2 for cell in cells.values())


def test_voronoi_two_sites_and_duplicates():
    cells = voronoi_cells([(0, 0), (2, 0), (0, 0)], bounds=(-2, -2, 4, 2))
    assert len(cells) == 2
    assert np.all(cells[(0, 0)][:, 0] <= 1 + 1e-9)
    assert np.all(cells[(2, 0)][:, 0] >= 1 - 1e-9)
    for cell in cells.values():
        assert cell.shape == (4, 2)
    with pytest.raises(ValueError):
        voronoi_cells([])
    with pytest.raises(ValueError):
        voronoi_cells([(0, 0)], bounds=(1, 0, -1, 2))


def test_voronoi_random_cells_contain_only_nearest_points(rng):
    sites = rng.uniform(-3, 3, (10, 2))
    cells = voronoi_cells(sites, bounds=(-5, -5, 5, 5))
    for site, vertices in cells.items():
        assert len(vertices) >= 3
        assert np.all(vertices >= -5 - 1e-9) and np.all(vertices <= 5 + 1e-9)
        for vertex in vertices:
            distances = np.linalg.norm(sites - vertex, axis=1)
            assert np.linalg.norm(vertex - site) <= distances.min() + 1e-8
