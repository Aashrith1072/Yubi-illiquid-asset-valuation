# Automated tests: rules that must never break (invariants) + edge cases.
# Run: python tests/test_yubi.py   (or: pytest tests)
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import numpy as np
from main_yubi import bond_price, get_engine, evaluate  # type: ignore

ENG = get_engine()
T = evaluate(ENG)


def test_time_split_has_no_future_leak():
    assert ENG.train.date.max() < ENG.calib.date.min() <= ENG.calib.date.max() < ENG.test.date.min()

def test_price_always_positive():
    assert (T.pred_price > 0).all() and (T.p_low > 0).all() and (T.p_high > 0).all()

def test_price_inside_bounds():
    assert ((T.p_low <= T.pred_price) & (T.pred_price <= T.p_high)).all()

def test_yield_range_symmetric():
    a = ENG.estimate("DB", 3, 6.5, 8.0, issuer="REC LTD")
    assert abs((a["y_high"] - a["predicted_yield"]) - (a["predicted_yield"] - a["y_low"])) < 1e-9

def test_deterministic():
    assert ENG.estimate("DB", 3, 6.5, 8.0, issuer="REC LTD") == ENG.estimate("DB", 3, 6.5, 8.0, issuer="REC LTD")

def test_higher_yield_lower_price():
    assert bond_price(7, 9, 5) < bond_price(7, 8, 5)

def test_coupon_equals_yield_gives_par():
    assert abs(bond_price(7, 7, 5) - 100) < 1e-9

def test_zero_coupon_formula():
    assert abs(bond_price(0, 8, 3) - 100 / 1.08 ** 3) < 1e-9

def test_maturing_today_gives_face_value():
    assert bond_price(7, 8, 0) == 100.0

def test_fractional_years():
    assert bond_price(7, 8, 2.5) > 0

def test_bad_input_rejected():
    for args in [("DB", -1, 6.5, 8.0), ("DB", 3, float("nan"), 8.0), ("DB", 3, 6.5, -2.0)]:
        try:
            ENG.estimate(*args); assert False
        except ValueError:
            pass

def test_new_issuer_gets_wider_range():
    known = ENG.estimate("DB", 3, 6.5, 8.0, issuer=next(iter(ENG.risk.mean)))
    new = ENG.estimate("DB", 3, 6.5, 8.0, issuer="NEVER SEEN LTD")
    assert not new["issuer_known"] and known["issuer_known"]
    assert (new["y_high"] - new["y_low"]) >= (known["y_high"] - known["y_low"])

def test_unknown_bond_type_still_works():
    assert ENG.estimate("ZZ", 3, 6.5, 8.0)["price"] > 0

def test_extreme_input_gives_valid_price():
    r = ENG.estimate("DB", 30, 9.0, 7.0)
    assert r["price"] > 0 and r["p_low"] <= r["price"] <= r["p_high"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in tests:
        f(); print("PASS ", f.__name__)
    print(f"All {len(tests)} tests passed!")