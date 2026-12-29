import math

from gpplus_gui.numfield import clean_number


def test_empty_or_bad_input_keeps_last_value():
    assert clean_number(None, 20) == 20
    assert clean_number("", 20) == 20
    assert clean_number(math.nan, 0.5) == 0.5


def test_clamps_to_limits():
    assert clean_number(1, 20, lo=2, integer=True) == 2
    assert clean_number(500, 20, lo=1, hi=100, integer=True) == 100
    assert clean_number(0.9, 0.2, lo=0, hi=0.8) == 0.8
    assert clean_number(-5, 0.0, lo=-math.inf, hi=math.inf) == -5


def test_integer_fields_round_to_int():
    v = clean_number(7.6, 1, lo=1, integer=True)
    assert v == 8 and isinstance(v, int)
