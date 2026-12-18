"""`python -m generator_jukebox.doctor`: what it says with no key, with a saved token, without bpy, and as JSON. No network."""
import json

import pytest

from generator_jukebox import doctor
from generator_jukebox.client import TOKEN_APP_URL


@pytest.fixture
def home(tmp_path, monkeypatch):
    """No key in the environment, the token file in an empty folder of the test's own."""
    monkeypatch.delenv("PHYSICL_API_KEY", raising=False)
    monkeypatch.delenv("PHYSICL_API_URL", raising=False)
    monkeypatch.setenv("PHYSICL_TOKEN_PATH", str(tmp_path / "token"))
    found = doctor._found
    monkeypatch.setattr(doctor, "_found", lambda m: m != "isaacsim" and (m == "bpy" or found(m)))   # as if bpy were installed
    return tmp_path


def test_a_missing_renderer_is_the_next_step_unless_not_wanted(home, monkeypatch, capsys):
    found = doctor._found
    monkeypatch.setattr(doctor, "_found", lambda m: m != "bpy" and found(m))
    assert doctor.main(["--offline"]) == 1
    out = capsys.readouterr().out
    assert "not ok   render" in out and "next step:" in out and "render]" in out.split("next step:")[1]
    render = next(c for c in doctor.checks(offline=True, render=False) if c["name"] == "render")
    assert render["ok"] and "--no-render" in render["detail"]


def test_no_key_fails_and_says_where_to_get_one(home, capsys):
    assert doctor.main([]) == 1
    out = capsys.readouterr().out
    assert "not ok   api key" in out and "next step:" in out
    assert TOKEN_APP_URL in out and "generator_jukebox.login" in out


def test_a_saved_token_is_found_and_never_shown(home, capsys):
    secret = "ak_test_do_not_print_123456"
    (home / "token").write_text(secret + "\n")
    code = doctor.main(["--offline"])
    out = capsys.readouterr().out
    assert f"from {home / 'token'}" in out
    assert secret not in out
    assert "(not asked: --offline)" in out
    assert code == (0 if all(c["ok"] for c in doctor.checks(offline=True)) else 1)


def test_json_is_one_object_with_the_next_step(home, capsys):
    assert doctor.main(["--json", "--offline"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["ready"] is False
    assert TOKEN_APP_URL in d["next"]
    assert {c["name"] for c in d["checks"]} >= {"python", "package", "engine", "coacd", "render", "api key", "service"}
