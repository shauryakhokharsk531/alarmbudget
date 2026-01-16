import pandas as pd

from alarmbudget.rules import RuleReference, build_references, rule_alerts

SIG = "a,b,c"


def frame(checksums, decimals=None, signatures=None, start="2026-01-01"):
    n = len(checksums)
    return pd.DataFrame(
        {
            "partner": "p",
            "date": pd.date_range(start, periods=n, freq="D"),
            "checksum": checksums,
            "modal_decimals": decimals or [2.0] * n,
            "schema_signature": signatures or [SIG] * n,
        }
    )


REF = {"p": RuleReference(SIG, 2)}
START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-10")


def test_stale_resend_fires_when_checksum_equals_previous_day():
    out = rule_alerts(frame(["a", "b", "b", "c"]), REF, START, END)
    assert list(out["name"]) == ["stale_resend"]
    assert out["date"].iloc[0] == pd.Timestamp("2026-01-03")


def test_stale_resend_needs_consecutive_days():
    m = frame(["a", "b", "b", "c"]).drop(index=1)
    assert rule_alerts(m, REF, START, END).empty


def test_schema_change_and_decimals_change_are_reported():
    m = frame(["a", "b", "c"], decimals=[2.0, 2.0, 0.0], signatures=[SIG, "a,b", SIG])
    out = rule_alerts(m, REF, START, END)
    assert list(zip(out["date"].dt.day, out["name"], strict=True)) == [
        (2, "schema_change"),
        (3, "decimals_change"),
    ]


def test_clean_feed_raises_nothing_and_window_is_respected():
    assert rule_alerts(frame(["a", "b", "c"]), REF, START, END).empty
    m = frame(["a", "a", "a"])
    out = rule_alerts(m, REF, pd.Timestamp("2026-01-03"), END)
    assert list(out["date"].dt.day) == [3]


def test_references_are_the_training_window_modes():
    m = frame(list("abcde"), decimals=[0.0, 2.0, 2.0, 2.0, 0.0])
    ref = build_references(m, START, pd.Timestamp("2026-01-05"))
    assert ref["p"] == RuleReference(SIG, 2)
