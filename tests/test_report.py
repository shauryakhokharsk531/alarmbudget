from alarmbudget.conformal import Threshold
from alarmbudget.report import format_calibration


def test_a_zero_threshold_is_still_listed(pooled_cal, monkeypatch):
    check = next(iter(pooled_cal.thresholds))
    monkeypatch.setitem(pooled_cal.thresholds, check, Threshold("calibrated", 0.01, 10, 5, 0.0))
    text = format_calibration(pooled_cal)
    line = [x for x in text.splitlines() if x.startswith(f"  {check[1]}")][-1]
    assert "0.00" in line
