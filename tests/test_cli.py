import pytest
from conftest import plain

from alarmbudget.cli import main
from alarmbudget.generate import late_partner


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("data")
    assert main(["--data", str(directory), "generate", "--seed", "9", "--rows", "40"]) == 0
    return directory


def run(capsys, *args):
    capsys.readouterr()
    code = main(list(args))
    return code, plain(capsys.readouterr().out)


def test_generate_writes_the_parquet_file(workdir):
    assert (workdir / "rows.parquet").stat().st_size > 10_000
    assert '"seed": 9' in (workdir / "meta.json").read_text()


def test_calibrate_prints_summary_and_lists_the_late_partner(capsys, workdir):
    code, out = run(capsys, "--data", str(workdir), "calibrate", "--budget", "1.0")
    assert code == 0
    assert "partners calibrated: 11 of 12" in out
    assert "alpha_i = 0.002165 (1/462)" in out
    assert "checks with a conformal threshold: 66 of 66" in out
    assert f"{late_partner()}/row_count: 15 training days < 28" in out
    assert (workdir / "calibration.json").exists()


def test_unpooled_calibration_reports_nothing_calibrated(capsys, workdir):
    code, out = run(capsys, "--data", str(workdir), "calibrate", "--unpooled")
    assert code == 0
    assert "checks with a conformal threshold: 0 of 66" in out
    assert "alder/row_count: rank k=91 > n=90" in out
    assert "sample size per check (training residuals): 90" in out


def test_check_is_identical_across_runs_and_sorted(capsys, workdir):
    run(capsys, "--data", str(workdir), "calibrate")
    args = ("--data", str(workdir), "check", "--date", "2026-05-02", "--faulted")
    _, first = run(capsys, *args)
    _, second = run(capsys, *args)
    assert first == second
    assert first.startswith("check 2026-05-02:")


def test_check_without_calibration_fails_cleanly(capsys, tmp_path):
    main(["--data", str(tmp_path), "generate", "--rows", "20"])
    code = main(["--data", str(tmp_path), "check", "--date", "2026-05-02"])
    assert code == 2
    assert "run `alarmbudget calibrate` first" in capsys.readouterr().err


def test_faulted_check_finds_the_scheduled_faults(capsys, workdir):
    from alarmbudget.faults import schedule_faults
    from alarmbudget.generate import PARTNERS

    run(capsys, "--data", str(workdir), "calibrate")
    currencies = {p.name: p.currency for p in PARTNERS}
    names = [p.name for p in PARTNERS if p.name != late_partner()]
    day = schedule_faults(9, names, currencies)[0]
    _, out = run(
        capsys, "--data", str(workdir), "check", "--date", str(day.date.date()), "--faulted"
    )
    assert day.kind == "stale_resend"
    assert f"check {day.date.date()}: 1 alert(s)" in out
    assert f"{day.partner} rule stale_resend checksum equals previous day" in out
    _, clean = run(capsys, "--data", str(workdir), "check", "--date", str(day.date.date()))
    assert f"check {day.date.date()}: 0 alert(s)" in clean


def test_missing_data_raises_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="alarmbudget generate"):
        main(["--data", str(tmp_path), "calibrate"])
