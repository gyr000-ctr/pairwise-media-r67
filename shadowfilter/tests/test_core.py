import math

import pytest

import shadowfilter

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

D = [[0.5, 0.5], [0.5, 0.5]]


def _s():
    return shadowfilter.ShadowFilter(2.0, 8)

CASES = [
    ("weights_sum", lambda: abs(sum(_s().weights()) - 1.0) < 1e-12),
    ("weights_len", lambda: len(_s().weights()) == 8),
    ("lit", lambda: _s().visibility(D, (0.5, 0.5), 0.1) > 0.9),
    ("dark", lambda: _s().visibility(D, (0.5, 0.5), 0.9) < 0.1),
    ("range", lambda: 0.0 <= _s().visibility(D, (0.5, 0.5), 0.5) <= 1.0),
    ("bad_radius", lambda: _raises(lambda: shadowfilter.ShadowFilter(0.0, 8))),
    ("bad_taps", lambda: _raises(lambda: shadowfilter.ShadowFilter(2.0, 0))),
    ("bad_depth", lambda: _raises(lambda: _s().visibility([], (0.5, 0.5), 0.5))),
    ("type", lambda: isinstance(_s().visibility(D, (0.5, 0.5), 0.5), float)),
    ("det", lambda: _s().visibility(D, (0.5, 0.5), 0.5) == _s().visibility(D, (0.5, 0.5), 0.5)),
    ("nan", lambda: _raises(lambda: _s().visibility(D, (0.5, 0.5), float('nan')))),
    ("no_mut", lambda: _s().visibility([r[:] for r in D], (0.5, 0.5), 0.4) is not None),
    ("rot", lambda: isinstance(_s().rotation(3, 3), float)),
    ("rot_det", lambda: _s().rotation(3, 3) == _s().rotation(3, 3)),
    ("weights_type", lambda: isinstance(_s().weights(), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
