import math

import pytest

import lightattenuate

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _l():
    return lightattenuate.LightAttenuate(10.0, 0.5)

CASES = [
    ("falloff", lambda: abs(_l().attenuate(2.0) / _l().attenuate(4.0) - 4.0) < 1e-6),
    ("zero", lambda: abs(_l().attenuate(0.0)) < 1e-6),
    ("edge", lambda: abs(_l().attenuate(10.0)) < 1e-12),
    ("window_edge", lambda: abs(_l().window(10.0)) < 1e-12),
    ("window_inside", lambda: _l().window(5.0) > 0.0),
    ("bad_radius", lambda: _raises(lambda: lightattenuate.LightAttenuate(0.0, 0.5))),
    ("bad_smooth", lambda: _raises(lambda: lightattenuate.LightAttenuate(10.0, 1.5))),
    ("bad_dist", lambda: _raises(lambda: _l().attenuate(-1.0))),
    ("type", lambda: isinstance(_l().attenuate(3.0), float)),
    ("det", lambda: _l().attenuate(3.0) == _l().attenuate(3.0)),
    ("nan", lambda: _raises(lambda: _l().attenuate(float('nan')))),
    ("no_mut", lambda: _l().attenuate(5.0) is not None),
    ("energy", lambda: isinstance(_l().energy(), float)),
    ("monotone", lambda: _l().attenuate(1.0) >= _l().attenuate(9.0)),
    ("window_type", lambda: isinstance(_l().window(2.0), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
