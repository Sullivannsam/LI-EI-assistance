import json
import time

from modules.health import Heartbeat, check_health_file


def test_heartbeat_states_and_file(make_cfg, tmp_path):
    now = [0.0]
    hb = Heartbeat(make_cfg({"health.idle_stall_seconds": 10, "health.busy_stall_seconds": 100}),
                   status_fn=lambda: {"mic_ok": True}, clock=lambda: now[0])
    hb.progress("idle")
    now[0] = 5
    assert hb.healthy
    now[0] = 11
    assert not hb.healthy                      # idle loop should tick every second
    hb.progress("thinking")
    now[0] = 60
    assert hb.healthy                          # a long LLM call is allowed
    hb.write()
    data = json.loads(hb.path.read_text())
    assert data["state"] == "thinking" and data["mic_ok"] is True


def test_exit_on_stall(make_cfg):
    exits = []
    now = [0.0]
    hb = Heartbeat(make_cfg({"health.interval_seconds": 0.05, "health.idle_stall_seconds": 1,
                             "health.exit_on_stall": True}),
                   clock=lambda: now[0], exit_fn=exits.append)
    hb.progress("idle")
    now[0] = 50
    hb.start()
    time.sleep(0.4)
    hb.stop()
    assert exits == [3]


def test_check_health_file(make_cfg, tmp_path):
    p = tmp_path / "h.json"
    assert not check_health_file(p)[0]
    p.write_text(json.dumps({"timestamp": time.time(), "healthy": True, "state": "idle"}))
    assert check_health_file(p)[0]
    p.write_text(json.dumps({"timestamp": time.time() - 500, "healthy": True}))
    assert not check_health_file(p)[0]
    p.write_text(json.dumps({"timestamp": time.time(), "healthy": False, "state": "idle", "stalled_seconds": 99}))
    ok, msg = check_health_file(p)
    assert not ok and "unhealthy" in msg
