"""Specification tests for frustumcull.

These complement ``test_core.py``: they exercise the full acceptance
criteria (analytic plane equivalence, BVH/brute-force equivalence,
monotonicity, asymmetric projections, sign conventions, performance,
and distinguishable invalid-matrix errors).
"""

import math
import random
import time

import pytest

import frustumcull
from frustumcull import BVH, FrustumCull


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def perspective(fovy, aspect, near, far, cx=0.0, cy=0.0):
    """Off-centre capable perspective projection (row-major clip = M * [x y z 1])."""
    f = 1.0 / math.tan(fovy / 2.0)
    return [
        [f / aspect, 0.0, cx, 0.0],
        [0.0, f, cy, 0.0],
        [0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far)],
        [0.0, 0.0, -1.0, 0.0],
    ]


def ortho(left, right, bottom, top, near, far):
    return [
        [2.0 / (right - left), 0.0, 0.0, -(right + left) / (right - left)],
        [0.0, 2.0 / (top - bottom), 0.0, -(top + bottom) / (top - bottom)],
        [0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def analytic_planes(matrix):
    """Independent extraction: half spaces w +/- clip component >= 0, normalised."""
    r0, r1, r2, r3 = matrix
    planes = []
    for axis_row, sign in ((r0, 1.0), (r0, -1.0), (r1, 1.0), (r1, -1.0),
                           (r2, 1.0), (r2, -1.0)):
        coeffs = [r3[j] + sign * axis_row[j] for j in range(4)]
        norm = math.sqrt(sum(v * v for v in coeffs[:3]))
        planes.append(tuple(v / norm for v in coeffs))
    return planes


def clamp01(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def scene(seed, count, extent=50.0, max_radius=2.0):
    rng = random.Random(seed)
    objects = []
    for _ in range(count):
        objects.append(
            (
                (rng.uniform(-extent, extent),
                 rng.uniform(-extent, extent),
                 rng.uniform(-extent, extent)),
                rng.uniform(0.0, max_radius),
            )
        )
    # boundary-touching and degenerate cases
    objects.append(((extent, 0.0, 0.0), 0.0))
    objects.append(((0.0, 0.0, 0.0), 0.0))
    objects.append(((-extent, -extent, -extent), max_radius))
    return objects


def brute(frustum, objects):
    return [i for i, (center, radius) in enumerate(objects)
            if not frustum.cull(center, radius)]


MATRICES = [
    ("identity", [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]),
    ("perspective", perspective(1.0, 1.5, 0.5, 50.0)),
    ("perspective_offcenter", perspective(0.9, 0.7, 0.1, 20.0, cx=0.6, cy=-0.35)),
    ("perspective_skewed", perspective(1.6, 2.2, 2.0, 80.0, cx=-1.0, cy=1.5)),
    ("ortho", ortho(-3.0, 5.0, -1.0, 7.0, 0.5, 40.0)),
    ("ortho_asymmetric", ortho(-0.25, 9.0, -8.0, 0.25, 1.0, 5.0)),
]


# ---------------------------------------------------------------------------
# planes: analytic equivalence, normalisation, sign, types
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,matrix", MATRICES, ids=[m[0] for m in MATRICES])
def test_planes_match_analytic_within_1e9(name, matrix):
    got = FrustumCull(matrix).planes()
    want = analytic_planes(matrix)
    assert len(got) == 6
    assert isinstance(got, list)
    for g, w in zip(got, want):
        assert isinstance(g, tuple) and len(g) == 4
        for a, b in zip(g, w):
            assert isinstance(a, float)
            assert abs(a - b) <= 1e-9
        assert abs(math.sqrt(sum(c * c for c in g[:3])) - 1.0) <= 1e-9


@pytest.mark.parametrize("name,matrix", MATRICES, ids=[m[0] for m in MATRICES])
def test_plane_constant_sign_positive_inside(name, matrix):
    f = FrustumCull(matrix)
    if name == "identity":
        center = (0.0, 0.0, 0.0)
    else:
        center = _interior_point(matrix)
    for i in range(6):
        d = f.distance(i, center)
        assert isinstance(d, float)
        assert d > 0.0, (name, i, f.planes()[i], d)
    # An identity frustum's planes are exactly known.
    if name == "identity":
        assert f.planes()[0] == (1.0, 0.0, 0.0, 1.0)
        assert f.planes()[1] == (-1.0, 0.0, 0.0, 1.0)
        assert f.planes()[4] == (0.0, 0.0, 1.0, 1.0)
        assert f.planes()[5] == (0.0, 0.0, -1.0, 1.0)


@pytest.mark.parametrize("name,matrix", MATRICES, ids=[m[0] for m in MATRICES])
def test_plane_equations_hold_on_analytic_corners(name, matrix):
    """Reconstruct the frustum corners from M^-1 and check each lies on the
    three planes that bound it and inside the other three."""
    inv = _invert(matrix)
    f = FrustumCull(matrix)
    planes = f.planes()
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                clip = (sx, sy, sz, 1.0)
                p = [sum(inv[i][j] * clip[j] for j in range(4)) for i in range(4)]
                if p[3] == 0.0:
                    continue
                corner = (p[0] / p[3], p[1] / p[3], p[2] / p[3])
                on = [0 if sx < 0 else 1, 2 if sy < 0 else 3, 4 if sz < 0 else 5]
                for i in range(6):
                    d = f.distance(i, corner)
                    if i in on:
                        assert abs(d) <= 1e-9, (name, i, d)
                    else:
                        assert d >= -1e-9, (name, i, d)


def _interior_point(matrix):
    """Clip-space centre (0, 0, 0) mapped back to world space."""
    inv = _invert(matrix)
    p = [sum(inv[i][j] * v for j, v in enumerate((0.0, 0.0, 0.0, 1.0)))
         for i in range(4)]
    return (p[0] / p[3], p[1] / p[3], p[2] / p[3])


def _invert(m):
    aug = [[float(m[i][j]) for j in range(4)]
           + [1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        p = aug[col][col]
        aug[col] = [v / p for v in aug[col]]
        for r in range(4):
            if r != col:
                factor = aug[r][col]
                aug[r] = [aug[r][k] - factor * aug[col][k] for k in range(8)]
    return [row[4:] for row in aug]


# ---------------------------------------------------------------------------
# BVH versus per-object plane test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,matrix", MATRICES, ids=[m[0] for m in MATRICES])
@pytest.mark.parametrize("leaf_size", [1, 2, 3, 8, 16, 1000])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bvh_matches_brute_force_exactly(name, matrix, leaf_size, seed):
    objects = scene(seed, 1500, extent=(1.0 if seed == 0 else 20.0))
    f = FrustumCull(matrix)

    expected = brute(f, objects)
    assert f.visible_count(objects, leaf_size=leaf_size) == len(expected)
    assert f.visible_indices(objects, leaf_size=leaf_size) == expected
    assert f.cull_mask(objects, leaf_size=leaf_size) == \
        [f.cull(c, r) for c, r in objects]

    tree = BVH(objects, leaf_size=leaf_size)
    assert tree.visible_count(f) == len(expected)
    assert tree.visible_indices(f) == expected
    assert tree.cull_mask(f) == [f.cull(c, r) for c, r in objects]


def test_bvh_handles_tiny_and_huge_magnitudes():
    objects = [
        ((1e-150, 0.0, 0.0), 1e-151),
        ((1e150, 0.0, 0.0), 1.0),
        ((-1e150, 0.0, 0.0), 1.0),
        ((0.0, 0.0, 0.0), 0.0),
        ((1.0, 0.0, 0.0), 0.0),
    ]
    f = FrustumCull([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
    expected = brute(f, objects)
    for leaf_size in (1, 2, 3, 5):
        tree = BVH(objects, leaf_size=leaf_size)
        assert tree.visible_indices(f) == expected


def test_bvh_empty_and_singleton():
    f = FrustumCull(MATRICES[0][1])
    assert f.visible_count([]) == 0
    assert f.cull_mask([]) == []
    assert f.visible_indices([]) == []
    assert BVH([]).visible_count(f) == 0
    assert f.visible_count([((0.0, 0.0, 0.0), 0.0)]) == 1
    assert f.visible_count([((5.0, 0.0, 0.0), 0.5)]) == 0


def test_bvh_accepts_flat_objects_and_leaf_size_validation():
    f = FrustumCull(MATRICES[0][1])
    assert f.visible_count([(0.0, 0.0, 0.0, 0.1)]) == 1
    for bad in (0, -1, 1.5, "x"):
        with pytest.raises(ValueError):
            f.visible_count([((0.0, 0.0, 0.0), 0.1)], leaf_size=bad)
    with pytest.raises(ValueError):
        BVH([((0.0, 0.0, 0.0), 0.1)], leaf_size=0)


# ---------------------------------------------------------------------------
# conservativeness / monotonicity
# ---------------------------------------------------------------------------
def test_widening_clip_rows_never_shrinks_visible_set():
    objects = scene(5, 2000, extent=30.0, max_radius=3.0)
    base = perspective(1.0, 1.5, 0.5, 100.0)
    previous = None
    for factor in (1.0, 1.05, 1.2, 1.5, 2.0, 4.0):
        m = [row[:] for row in base]
        m[0] = [v / factor for v in base[0]]
        m[1] = [v / factor for v in base[1]]
        visible = set(FrustumCull(m).visible_indices(objects))
        if previous is not None:
            assert previous <= visible
        previous = visible


def test_widening_planes_never_shrinks_visible_set():
    objects = scene(6, 2000, extent=30.0, max_radius=3.0)
    base = FrustumCull(perspective(1.0, 1.2, 0.5, 60.0, cx=0.3, cy=-0.2))
    p0 = base.planes()
    previous = None
    for delta in (0.0, 0.25, 1.0, 5.0):
        # Moving each constant outward by delta strictly enlarges the set.
        class _PlaneFrustum:
            _planes = tuple((a, b, c, d + delta) for a, b, c, d in p0)
        visible = set(_PlaneFrustum()._planes and
                      [i for i, (ctr, r) in enumerate(objects)
                       if not _cull_with_planes(_PlaneFrustum._planes, ctr, r)])
        if previous is not None:
            assert previous <= visible
        previous = visible


def _cull_with_planes(planes, center, radius):
    x, y, z = center
    return any(a * x + b * y + c * z + d < -radius for a, b, c, d in planes)


def test_touching_sphere_is_visible_and_clearly_outside_is_culled():
    f = FrustumCull(MATRICES[0][1])
    assert f.cull((1.0, 0.0, 0.0), 0.0) is False          # exactly on the plane
    assert f.cull((1.0 + 1e-6, 0.0, 0.0), 0.0) is True
    assert f.cull((1.0 + 1e-6, 0.0, 0.0), 1e-6) is False  # overlaps the plane
    assert f.cull((2.0, 0.0, 0.0), 0.0) is True
    assert f.cull((2.0, 0.0, 0.0), 2.0) is False
    # Every object the sphere test calls visible that straddles a plane must
    # never be culled by the BVH.
    objects = [((1.0 + dx, dy, dz), r)
               for dx in (-2e-9, 0.0, 2e-9)
               for dy in (-1.0, 0.0, 1.0)
               for dz in (-1.0, 0.0, 1.0)
               for r in (0.0, 1e-9, 1e-3)]
    assert BVH(objects, leaf_size=1).visible_indices(f) == brute(f, objects)


# ---------------------------------------------------------------------------
# performance
# ---------------------------------------------------------------------------
def test_10000_objects_under_500ms():
    objects = scene(11, 10000, extent=200.0, max_radius=2.0)
    f = FrustumCull(perspective(1.0, 1.5, 0.5, 500.0))
    start = time.perf_counter()
    count = f.visible_count(objects)
    tree = BVH(objects)
    count2 = tree.visible_count(f)
    elapsed = time.perf_counter() - start
    assert count == count2
    assert elapsed < 0.5, elapsed


def test_10000_per_object_calls_under_500ms():
    objects = scene(12, 10000, extent=200.0, max_radius=2.0)
    f = FrustumCull(perspective(1.0, 1.5, 0.5, 500.0))
    start = time.perf_counter()
    visible = sum(1 for c, r in objects if not f.cull(c, r))
    elapsed = time.perf_counter() - start
    assert visible >= 0
    assert elapsed < 0.5, elapsed


# ---------------------------------------------------------------------------
# validation / distinguishable errors
# ---------------------------------------------------------------------------
def test_invalid_matrices_raise_distinguishable_errors():
    cases = [
        ([[1.0]], frustumcull.InvalidMatrixShape),
        ([[1.0, 2.0, 3.0, 4.0]] * 3, frustumcull.InvalidMatrixShape),
        ([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], frustumcull.InvalidMatrixShape),
        ("not a matrix", frustumcull.InvalidMatrixShape),
        ([[float("nan")] * 4] * 4, frustumcull.InvalidMatrixValue),
        ([[float("inf")] * 4] * 4, frustumcull.InvalidMatrixValue),
        ([[0.0] * 4 for _ in range(4)], frustumcull.DegenerateMatrixError),
        # Rows 0/1/2 identical: left/right planes collapse to zero normals.
        ([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
          [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], frustumcull.DegenerateMatrixError),
    ]
    for matrix, error in cases:
        with pytest.raises(error):
            FrustumCull(matrix)
        # All are ValueError subclasses for generic callers.
        with pytest.raises(ValueError):
            FrustumCull(matrix)
    # Class distinctions are real.
    assert not issubclass(frustumcull.InvalidMatrixShape, frustumcull.InvalidMatrixValue)
    assert not issubclass(frustumcull.InvalidMatrixValue, frustumcull.DegenerateMatrixError)


def test_invalid_cull_arguments():
    f = FrustumCull(MATRICES[0][1])
    with pytest.raises(frustumcull.InvalidRadiusError):
        f.cull((0.0, 0.0, 0.0), -1.0)
    with pytest.raises(frustumcull.InvalidRadiusError):
        f.cull((0.0, 0.0, 0.0), float("nan"))
    with pytest.raises(frustumcull.InvalidRadiusError):
        f.cull((0.0, 0.0, 0.0), float("inf"))
    with pytest.raises(frustumcull.InvalidPointError):
        f.cull((float("nan"), 0.0, 0.0), 1.0)
    with pytest.raises(frustumcull.InvalidPointError):
        f.cull((0.0, 0.0), 1.0)
    with pytest.raises(frustumcull.InvalidPlaneIndexError):
        f.distance(6, (0.0, 0.0, 0.0))
    with pytest.raises(frustumcull.InvalidPlaneIndexError):
        f.distance(-1, (0.0, 0.0, 0.0))


def test_planes_are_immutable_and_inputs_not_mutated():
    matrix = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    f = FrustumCull(matrix)
    matrix[0][0] = 99.0
    assert f.planes()[0] == (1.0, 0.0, 0.0, 1.0)
    planes = f.planes()
    planes[0] = (0.0, 0.0, 0.0, 0.0)
    assert f.planes()[0] == (1.0, 0.0, 0.0, 1.0)
    assert f.matrix() == [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]


def test_flat_matrix_accepted_and_deterministic():
    flat = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]
    a = FrustumCull(flat)
    b = FrustumCull(MATRICES[0][1])
    assert a.planes() == b.planes()
    assert a.cull((0.0, 0.0, 0.0), 1.0) == b.cull((0.0, 0.0, 0.0), 1.0)
