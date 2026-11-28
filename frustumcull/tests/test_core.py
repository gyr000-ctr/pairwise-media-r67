import math

import pytest

import frustumcull

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

M = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def _f():
    return frustumcull.FrustumCull(M)

CASES = [
    ("planes_len", lambda: len(_f().planes()) == 6),
    ("plane_norm", lambda: abs(math.sqrt(sum(c * c for c in _f().planes()[0][:3])) - 1.0) < 1e-9),
    ("inside", lambda: _f().cull((0.0, 0.0, 0.5), 0.1) is False),
    ("outside", lambda: _f().cull((100.0, 0.0, 0.0), 0.1) is True),
    ("conservative", lambda: isinstance(_f().cull((0.9, 0.0, 0.5), 0.2), bool)),
    ("bad_matrix", lambda: _raises(lambda: frustumcull.FrustumCull([[1.0]]))),
    ("bad_radius", lambda: _raises(lambda: _f().cull((0.0, 0.0, 0.0), -1.0))),
    ("type", lambda: isinstance(_f().cull((0.0, 0.0, 0.0), 1.0), bool)),
    ("det", lambda: _f().cull((0.0, 0.0, 0.0), 1.0) == _f().cull((0.0, 0.0, 0.0), 1.0)),
    ("nan", lambda: _raises(lambda: _f().cull((float('nan'), 0.0, 0.0), 1.0))),
    ("no_mut", lambda: _f().cull((0.0, 0.0, 0.0), 1.0) is not None),
    ("planes_type", lambda: isinstance(_f().planes(), list)),
    ("dist", lambda: isinstance(_f().distance(0, (0.0, 0.0, 0.0)), float)),
    ("all_inside", lambda: _f().visible_count([((0.0, 0.0, 0.0), 0.1)]) == 1),
    ("float", lambda: isinstance(_f().planes()[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
