from modules.doctor import FAIL, OK, WARN, check_config, check_python, run_doctor


def test_doctor_reports_and_never_crashes(make_cfg, capsys):
    def boom(cfg): raise RuntimeError("camera exploded")
    def good(cfg): return [(OK, "thing", "fine")]
    def warn(cfg): return [(WARN, "thing", "meh")]
    assert run_doctor(make_cfg(), checks=[("A", good), ("B", warn)]) == 0
    assert run_doctor(make_cfg(), checks=[("A", good), ("B", boom)]) == 1
    out = capsys.readouterr().out
    assert "camera exploded" in out and "1 problem(s)" in out


def test_config_check_flags_retired_model(make_cfg):
    cfg = make_cfg({"brain.anthropic.model": "claude-3-5-sonnet-20241022"})
    rows = check_config(cfg)
    assert any(s == WARN and "retired" in d for s, _, d in rows)
    assert check_python(cfg)[0][0] == OK
