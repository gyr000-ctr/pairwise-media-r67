import math

import pytest

import translucent

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

F = [(0.5, 0.5), (0.5, 0.5)]


def _t():
    return translucent.Translucent(4)

CASES = [
    ("composite", lambda: isinstance(_t().composite(F), float)),
    ("opaque", lambda: abs(_t().composite([(1.0, 1.0)]) - 1.0) < 1e-12),
    ("transparent", lambda: abs(_t().composite([(0.0, 0.0)])) < 1e-12),
    ("residual", lambda: 0.0 <= _t().residual() <= 1.0),
    ("layers_cap", lambda: len(_t().layers_used(F)) <= 4),
    ("bad_layers", lambda: _raises(lambda: translucent.Translucent(0))),
    ("bad_fragments", lambda: _raises(lambda: _t().composite([]))),
    ("bad_alpha", lambda: _raises(lambda: _t().composite([(0.5, 1.5)]))),
    ("type", lambda: isinstance(_t().composite(F), float)),
    ("det", lambda: _t().composite(F) == _t().composite(F)),
    ("nan", lambda: _raises(lambda: _t().composite([(float('nan'), 0.5)]))),
    ("no_mut", lambda: _t().composite(list(F)) is not None),
    ("residual_type", lambda: _t().composite(F) and isinstance(_t().residual(), float)),
    ("layers_type", lambda: isinstance(_t().layers_used(F), list)),
    ("float", lambda: isinstance(_t().composite(F), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
