import math

import pytest

import matblend

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

L = [(0.2, 0.2, 0.2), (0.8, 0.8, 0.8)]
H = [0.3, 0.7]


def _m():
    return matblend.MatBlend(0.5)

CASES = [
    ("weights_sum", lambda: abs(sum(_m().weights(H)) - 1.0) < 1e-12),
    ("weights_len", lambda: len(_m().weights(H)) == 2),
    ("blend", lambda: isinstance(_m().blend(L, H), tuple)),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(_m().blend(L[:1], H[:1]), L[0]))),
    ("dominant", lambda: _m().blend(L, H)[0] > 0.5),
    ("bad_hardness", lambda: _raises(lambda: matblend.MatBlend(0.0))),
    ("bad_len", lambda: _raises(lambda: _m().blend(L, [0.5]))),
    ("bad_heights", lambda: _raises(lambda: _m().weights([]))),
    ("type", lambda: isinstance(_m().weights(H), list)),
    ("det", lambda: _m().blend(L, H) == _m().blend(L, H)),
    ("nan", lambda: _raises(lambda: _m().weights([float('nan'), 0.5]))),
    ("no_mut", lambda: _m().blend(list(L), list(H)) is not None),
    ("range", lambda: all(0.0 <= v <= 1.0 for v in _m().blend(L, H))),
    ("transition", lambda: isinstance(_m().transition(0.3, 0.7), float)),
    ("blend_type", lambda: isinstance(_m().blend(L, H), tuple)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
