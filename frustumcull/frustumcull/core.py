"""Frustum culling with a hierarchical bounding-volume tree.

The projection matrix is interpreted in the usual row-major way::

    clip = M * [x, y, z, 1]^T

with clip coordinates ``(cx, cy, cz, w)``.  The six frustum planes are the
half spaces (OpenGL clip-space convention)::

    left   : w + cx >= 0
    right  : w - cx >= 0
    bottom : w + cy >= 0
    top    : w - cy >= 0
    near   : w + cz >= 0
    far    : w - cz >= 0

Each plane is normalised so that the length of its normal ``(a, b, c)`` is
one and its signed distance ``a*x + b*y + c*z + d`` is *positive inside* the
frustum.  This makes the ordinary sphere-vs-plane test work directly:

* a sphere is **outside** a plane iff ``distance(center) < -radius`` (strictly
  outside; a touching sphere counts as visible, which is conservative);
* the sphere is culled iff it is outside at least one of the six planes.

Culling is conservative: an object is only rejected when it is provably
outside a plane, hence enlarging the frustum can never remove objects from
the visible set.

Hierarchical culling is implemented by :class:`BVH`.  Internal nodes are
culled with an axis-aligned box test that is inflated by a rigorous
floating-point rounding bound; leaves are evaluated with exactly the same
per-sphere plane test as :meth:`FrustumCull.cull`.  The hierarchical visible
set therefore equals the brute force visible set exactly (the margin only
ever lets extra candidates through, it never rejects a visible sphere).

Only the Python standard library is used.
"""

from __future__ import annotations

import math
import operator
import sys

__all__ = [
    "FrustumCull",
    "BVH",
    "FrustumError",
    "InvalidMatrixShape",
    "InvalidMatrixValue",
    "DegenerateMatrixError",
    "InvalidPointError",
    "InvalidRadiusError",
    "InvalidPlaneIndexError",
    "plane_order",
]

plane_order = ("left", "right", "bottom", "top", "near", "far")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class FrustumError(ValueError):
    """Base class for all frustum-culling argument errors.

    It derives from :class:`ValueError` so callers may simply catch
    ``ValueError``; the subclasses below make the failure reason
    distinguishable.
    """


class InvalidMatrixShape(FrustumError):
    """The projection matrix is not a 4x4 matrix."""


class InvalidMatrixValue(FrustumError):
    """The projection matrix contains non-finite (NaN/inf) entries."""


class DegenerateMatrixError(FrustumError):
    """The matrix cannot define six valid frustum planes."""


class InvalidPointError(FrustumError):
    """A centre point is malformed or contains non-finite coordinates."""


class InvalidRadiusError(FrustumError):
    """A sphere radius is malformed, non-finite or negative."""


class InvalidPlaneIndexError(FrustumError):
    """A frustum-plane index is not in ``range(6)``."""


# ---------------------------------------------------------------------------
# Input coercion helpers
# ---------------------------------------------------------------------------
def _finite_float(value, error, message):
    """Convert *value* to a finite ``float`` or raise *error*."""
    if isinstance(value, (str, bytes, bytearray)):
        raise error(message)
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise error(message) from None
    if not math.isfinite(result):
        raise error(message)
    return result


def _coerce_matrix(matrix):
    """Return the projection matrix as four rows of four finite floats.

    Both a nested 4x4 sequence and a flat sequence of 16 numbers are
    accepted.  Row ``i`` holds the coefficients used to produce clip
    coordinate ``i``.
    """
    if isinstance(matrix, (str, bytes, bytearray)):
        raise InvalidMatrixShape("projection matrix must be a 4x4 matrix")
    try:
        outer = list(matrix)
    except TypeError:
        raise InvalidMatrixShape("projection matrix must be a 4x4 matrix") from None

    if len(outer) == 16:
        rows = [outer[0:4], outer[4:8], outer[8:12], outer[12:16]]
    elif len(outer) == 4:
        rows = []
        for row in outer:
            if isinstance(row, (str, bytes, bytearray)):
                raise InvalidMatrixShape("projection matrix must be a 4x4 matrix")
            try:
                values = list(row)
            except TypeError:
                raise InvalidMatrixShape(
                    "projection matrix must be a 4x4 matrix"
                ) from None
            if len(values) != 4:
                raise InvalidMatrixShape("projection matrix must be a 4x4 matrix")
            rows.append(values)
    else:
        raise InvalidMatrixShape("projection matrix must be a 4x4 matrix")

    coerced = []
    for row in rows:
        coerced.append(
            [
                _finite_float(v, InvalidMatrixValue, "projection matrix entries must be finite")
                for v in row
            ]
        )
    return coerced


def _coerce_point(point):
    """Return a finite 3D point as a tuple of floats."""
    if isinstance(point, (str, bytes, bytearray)):
        raise InvalidPointError("point must be a sequence of three finite numbers")
    try:
        values = list(point)
    except TypeError:
        raise InvalidPointError(
            "point must be a sequence of three finite numbers"
        ) from None
    if len(values) != 3:
        raise InvalidPointError("point must be a sequence of three finite numbers")
    return tuple(
        _finite_float(
            v, InvalidPointError, "point coordinates must be finite numbers"
        )
        for v in values
    )


def _coerce_radius(radius):
    """Return a finite, non-negative radius as a float."""
    value = _finite_float(
        radius, InvalidRadiusError, "radius must be a finite non-negative number"
    )
    if value < 0.0:
        raise InvalidRadiusError("radius must be a finite non-negative number")
    return value


def _coerce_object(obj, index):
    """Parse one culling object.

    Accepted spellings are ``(center, radius)`` and ``(x, y, z, radius)``.
    Returns ``(x, y, z, radius, original_index)``.
    """
    if isinstance(obj, (str, bytes, bytearray)):
        raise InvalidPointError(f"object {index}: expected (center, radius)")
    try:
        parts = list(obj)
    except TypeError:
        raise InvalidPointError(
            f"object {index}: expected (center, radius)"
        ) from None

    if len(parts) == 2:
        x, y, z = _coerce_point(parts[0])
        r = _coerce_radius(parts[1])
    elif len(parts) == 4:
        x = _finite_float(
            parts[0], InvalidPointError, f"object {index}: coordinates must be finite"
        )
        y = _finite_float(
            parts[1], InvalidPointError, f"object {index}: coordinates must be finite"
        )
        z = _finite_float(
            parts[2], InvalidPointError, f"object {index}: coordinates must be finite"
        )
        r = _coerce_radius(parts[3])
    else:
        raise InvalidPointError(f"object {index}: expected (center, radius)")
    return (x, y, z, r, index)


def _coerce_objects(objects):
    """Parse an iterable of objects, preserving input order."""
    if isinstance(objects, (str, bytes, bytearray)):
        raise InvalidPointError("objects must be an iterable of (center, radius)")
    try:
        items = list(objects)
    except TypeError:
        raise InvalidPointError(
            "objects must be an iterable of (center, radius)"
        ) from None
    return [_coerce_object(obj, i) for i, obj in enumerate(items)]


def _coerce_leaf_size(leaf_size):
    try:
        value = operator.index(leaf_size)
    except TypeError:
        raise ValueError("leaf_size must be a positive integer") from None
    if value < 1:
        raise ValueError("leaf_size must be a positive integer")
    return value


# ---------------------------------------------------------------------------
# Core geometry
# ---------------------------------------------------------------------------
def _sphere_outside(planes, x, y, z, radius):
    """Conservative per-sphere plane test.

    Returns ``True`` only if the sphere is strictly outside at least one
    plane.  The exact same routine is used both by the brute force path and
    by BVH leaves, which guarantees identical results.
    """
    for a, b, c, d in planes:
        if a * x + b * y + c * z + d < -radius:
            return True
    return False


class FrustumCull:
    """A frustum extracted from a 4x4 row-major projection matrix."""

    __slots__ = ("_planes", "_matrix")

    def __init__(self, matrix):
        rows = _coerce_matrix(matrix)
        r0, r1, r2, r3 = rows

        # A usable projection matrix needs a meaningful homogeneous
        # coordinate (row 3) and must not collapse any clip axis.
        for name, row in (("row 0", r0), ("row 1", r1), ("row 2", r2), ("row 3", r3)):
            if not any(v != 0.0 for v in row):
                raise DegenerateMatrixError(f"{name} of the projection matrix is zero")

        raw = []
        for axis_row, sign in (
            (r0, 1.0),  # left   : w + x
            (r0, -1.0),  # right  : w - x
            (r1, 1.0),  # bottom : w + y
            (r1, -1.0),  # top    : w - y
            (r2, 1.0),  # near   : w + z
            (r2, -1.0),  # far    : w - z
        ):
            raw.append([r3[j] + sign * axis_row[j] for j in range(4)])

        planes = []
        for coeffs in raw:
            for v in coeffs:
                if not math.isfinite(v):
                    raise InvalidMatrixValue(
                        "projection matrix produces non-finite plane coefficients"
                    )
            a, b, c, d = coeffs
            norm = math.hypot(a, b, c)
            if not math.isfinite(norm) or norm == 0.0:
                raise DegenerateMatrixError(
                    "projection matrix produces a frustum plane with a zero normal"
                )
            # Normalising by a positive length keeps the "positive inside"
            # sign convention of the raw half-space expression.
            na, nb, nc, nd = a / norm, b / norm, c / norm, d / norm
            if not (math.isfinite(na) and math.isfinite(nb) and math.isfinite(nc) and math.isfinite(nd)):
                raise InvalidMatrixValue(
                    "projection matrix produces non-finite plane coefficients"
                )
            planes.append((float(na), float(nb), float(nc), float(nd)))

        self._planes = tuple(planes)
        self._matrix = tuple(tuple(row) for row in rows)

    # -- basic accessors ---------------------------------------------------
    def planes(self):
        """Return the six normalised planes ``(a, b, c, d)``.

        Order is documented by ``plane_order``: left, right, bottom, top,
        near, far.  A plane's signed distance is positive inside the
        frustum.
        """
        return list(self._planes)

    def matrix(self):
        """Return a copy of the 4x4 projection matrix used to build this frustum."""
        return [list(row) for row in self._matrix]

    def distance(self, plane_index, point):
        """Signed distance from *point* to plane number *plane_index*.

        Positive values mean the point lies on the inside of that plane.
        """
        try:
            index = operator.index(plane_index)
        except TypeError:
            raise InvalidPlaneIndexError("plane index must be an integer") from None
        if index < 0 or index >= len(self._planes):
            raise InvalidPlaneIndexError("plane index must be in range(6)")
        x, y, z = _coerce_point(point)
        a, b, c, d = self._planes[index]
        return float(a * x + b * y + c * z + d)

    # -- culling -----------------------------------------------------------
    def cull(self, center, radius):
        """Return ``True`` if the sphere is (conservatively) culled.

        ``False`` means the sphere is visible (it is either inside the
        frustum or merely touching/overlapping its boundary).
        """
        x, y, z = _coerce_point(center)
        r = _coerce_radius(radius)
        return _sphere_outside(self._planes, x, y, z, r)

    def is_visible(self, center, radius):
        """Inverse of :meth:`cull` (``True`` means not culled)."""
        return not self.cull(center, radius)

    def visible_count(self, objects, leaf_size=8):
        """Number of visible objects, using BVH-accelerated traversal.

        *objects* is an iterable of ``(center, radius)`` pairs (flat
        ``(x, y, z, radius)`` entries are also accepted).  The result is
        exactly equal to counting objects for which :meth:`cull` returns
        ``False``.
        """
        parsed = _coerce_objects(objects)
        if not parsed:
            return 0
        tree = BVH._from_parsed(parsed, _coerce_leaf_size(leaf_size))
        return tree.visible_count(self)

    def cull_mask(self, objects, leaf_size=8):
        """Return a list of booleans (``True`` = culled) in input order."""
        parsed = _coerce_objects(objects)
        if not parsed:
            return []
        tree = BVH._from_parsed(parsed, _coerce_leaf_size(leaf_size))
        count, visible = tree._query(self._planes, collect=True)
        result = [True] * len(parsed)
        for index in visible:
            result[index] = False
        return result

    def visible_indices(self, objects, leaf_size=8):
        """Return the original indices of visible objects, in input order."""
        parsed = _coerce_objects(objects)
        if not parsed:
            return []
        tree = BVH._from_parsed(parsed, _coerce_leaf_size(leaf_size))
        _, visible = tree._query(self._planes, collect=True)
        visible.sort()
        return visible

    def __repr__(self):
        return "FrustumCull(planes={!r})".format(self._planes)


# ---------------------------------------------------------------------------
# Bounding volume hierarchy
# ---------------------------------------------------------------------------
# Node layout (tuple):
#   (minx, miny, minz, maxx, maxy, maxz, left, right, items)
# A leaf has left and right None and items a list of
# (x, y, z, radius, original_index) tuples.  An inner node stores child
# nodes and None for items.

def _build_bvh(items, leaf_size):
    n = len(items)
    inf = math.inf

    minx = miny = minz = inf
    maxx = maxy = maxz = -inf
    for x, y, z, r, _ in items:
        x0 = x - r
        x1 = x + r
        y0 = y - r
        y1 = y + r
        z0 = z - r
        z1 = z + r
        if x0 < minx:
            minx = x0
        if x1 > maxx:
            maxx = x1
        if y0 < miny:
            miny = y0
        if y1 > maxy:
            maxy = y1
        if z0 < minz:
            minz = z0
        if z1 > maxz:
            maxz = z1

    node_bounds = (minx, miny, minz, maxx, maxy, maxz)

    if n <= leaf_size:
        return node_bounds + (None, None, items)

    # Split along the axis with the largest extent at the spatial median.
    ex, ey, ez = maxx - minx, maxy - miny, maxz - minz
    if ex >= ey and ex >= ez:
        axis, lo, hi = 0, minx, maxx
    elif ey >= ez:
        axis, lo, hi = 1, miny, maxy
    else:
        axis, lo, hi = 2, minz, maxz

    pivot = 0.5 * (lo + hi)
    left_items = [o for o in items if o[axis] <= pivot]
    right_items = [o for o in items if o[axis] > pivot]

    # Fall back to an exactly balanced split when the spatial split is
    # degenerate or badly unbalanced.  Sorting first preserves locality.
    if (
        not left_items
        or not right_items
        or len(left_items) * 4 > n * 3
        or len(right_items) * 4 > n * 3
    ):
        items.sort(key=lambda o: o[axis])
        half = n // 2
        left_items = items[:half]
        right_items = items[half:]

    left = _build_bvh(left_items, leaf_size)
    right = _build_bvh(right_items, leaf_size)
    return node_bounds + (left, right, None)


class BVH:
    """A bounding-volume hierarchy over sphere-like objects.

    The tree is built once and can be queried against any number of
    frustums.  Its answers are identical to brute-force per-object plane
    tests; the hierarchy only accelerates the query thanks to a
    conservative box test.
    """

    __slots__ = ("_root", "_count")

    def __init__(self, objects, leaf_size=8):
        parsed = _coerce_objects(objects)
        self._init(parsed, _coerce_leaf_size(leaf_size))

    @classmethod
    def _from_parsed(cls, parsed, leaf_size):
        self = cls.__new__(cls)
        self._init(parsed, leaf_size)
        return self

    def _init(self, parsed, leaf_size):
        self._count = len(parsed)
        self._root = _build_bvh(parsed, leaf_size) if parsed else None

    @property
    def object_count(self):
        """Number of objects stored in the hierarchy."""
        return self._count

    def _query(self, planes, collect):
        root = self._root
        if root is None:
            return 0, ([] if collect else None)

        # Floating-point safety margin for the box-vs-plane test.  The box
        # test sums at most four rounded terms; 32 ulps covers both the
        # evaluation of those terms and the normalisation error of the
        # source data with a wide margin.  The bound depends only on the
        # terms that actually enter the sum for a node, so distant parts of
        # the scene cannot inflate it.
        ulp = sys.float_info.epsilon

        stack = [root]
        result_count = 0
        indices = [] if collect else None

        while stack:
            node = stack.pop()
            mnx, mny, mnz, mxx, mxy, mxz = node[0], node[1], node[2], node[3], node[4], node[5]

            # Conservative box test: reject the node only when the box is
            # fully outside one plane, after enlarging the right-hand side
            # by a rigorous rounding bound.
            outside = False
            for a, b, c, d in planes:
                # Pick the box corner that lies farthest along the plane
                # normal; that corner maximises a*x + b*y + c*z.
                if a >= 0.0:
                    vx = a * mxx
                else:
                    vx = a * mnx
                if b >= 0.0:
                    vy = b * mxy
                else:
                    vy = b * mny
                if c >= 0.0:
                    vz = c * mxz
                else:
                    vz = c * mnz
                err = 32.0 * ulp * (abs(vx) + abs(vy) + abs(vz) + abs(d))
                if vx + vy + vz + d + err < 0.0:
                    outside = True
                    break
            if outside:
                continue

            left = node[6]
            if left is None:
                for o in node[8]:
                    if not _sphere_outside(planes, o[0], o[1], o[2], o[3]):
                        result_count += 1
                        if collect:
                            indices.append(o[4])
            else:
                stack.append(left)
                stack.append(node[7])

        return result_count, indices

    def visible_count(self, frustum):
        """Number of visible objects for *frustum* (a FrustumCull)."""
        planes = _planes_of(frustum)
        return self._query(planes, collect=False)[0]

    def visible_indices(self, frustum):
        """Original indices of visible objects, in input order."""
        planes = _planes_of(frustum)
        count, indices = self._query(planes, collect=True)
        # The traversal visits leaves in arbitrary order; restore input
        # order for convenience while keeping the same visible set.
        indices.sort()
        return indices

    def cull_mask(self, frustum):
        """List of booleans (``True`` = culled) in the original input order."""
        planes = _planes_of(frustum)
        count, indices = self._query(planes, collect=True)
        result = [True] * self._count
        for index in indices:
            result[index] = False
        return result

    def __repr__(self):
        return "BVH(objects={})".format(self._count)


def _planes_of(frustum):
    if not isinstance(frustum, FrustumCull):
        raise TypeError("frustum must be a FrustumCull instance")
    return frustum._planes
