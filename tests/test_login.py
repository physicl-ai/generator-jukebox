"""`python -m generator_jukebox.login`: the token checked, saved for the owner only, read back by Client(). No network."""
import io
import stat

import pytest

from generator_jukebox import Client, ParametricError, login
from generator_jukebox import client as client_module


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("PHYSICL_API_KEY", raising=False)
    monkeypatch.setenv("PHYSICL_TOKEN_PATH", str(tmp_path / "physicl" / "token"))
    return tmp_path / "physicl" / "token"


def _stdin(monkeypatch, text):
    monkeypatch.setattr("sys.stdin", io.StringIO(text))       # not a terminal: one line read, no prompt


def test_a_token_accepted_by_the_service_is_saved_for_the_owner_only(home, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(client_module.Client, "objects", lambda self, **kw: asked.append(self.api_key) or [])
    _stdin(monkeypatch, "  ak_good_token \n")
    assert login.main([]) == 0
    assert asked == ["ak_good_token"]
    assert home.read_text() == "ak_good_token\n"
    assert stat.S_IMODE(home.stat().st_mode) == 0o600
    assert "ak_good_token" not in capsys.readouterr().out
    assert Client(check_server=False).api_key == "ak_good_token"


def test_a_refused_token_is_not_saved(home, monkeypatch, capsys):
    def refuse(self, **kw):
        raise ParametricError(401, "Unauthorized")
    monkeypatch.setattr(client_module.Client, "objects", refuse)
    _stdin(monkeypatch, "ak_bad\n")
    assert login.main([]) == 1
    assert not home.exists()
    assert "not saved" in capsys.readouterr().err


def test_logout_deletes_the_token(home, monkeypatch):
    _stdin(monkeypatch, "ak_x\n")
    assert login.main(["--no-check"]) == 0 and home.exists()
    assert login.main(["--logout"]) == 0 and not home.exists()
    with pytest.raises(ValueError, match="no API key found"):
        Client(check_server=False)
