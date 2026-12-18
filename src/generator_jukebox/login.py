"""Save the API token for this user, as `hf auth login` does: `python -m generator_jukebox.login`.

The token is read from the terminal without echo (or from one line on stdin when piped), checked with one catalogue
request, and written alone to `token_path()` (~/.config/physicl/token unless PHYSICL_TOKEN_PATH or XDG_CONFIG_HOME
says otherwise), readable by the owner only. `Client()` reads it when neither `api_key=` nor PHYSICL_API_KEY is given.

    python -m generator_jukebox.login              # prompt, check, save
    python -m generator_jukebox.login --no-check   # save without asking the service
    python -m generator_jukebox.login --logout     # delete the saved token
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys

from .client import DEFAULT_BASE_URL, Client, ParametricError, token_app, token_path


def save(token: str) -> None:
    path = token_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token + "\n")
    os.chmod(path, 0o600)                                   # an existing file keeps its mode through os.open


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator_jukebox.login", description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-check", action="store_true", help="save without one request to the service")
    ap.add_argument("--logout", action="store_true", help="delete the saved token")
    a = ap.parse_args(argv)
    path = token_path()
    if a.logout:
        existed = path.exists()
        path.unlink(missing_ok=True)
        print(f"deleted {path}" if existed else f"no token saved at {path}")
        return 0

    if sys.stdin.isatty():
        token = getpass.getpass(f"API token (from {token_app(os.environ.get('PHYSICL_API_URL') or DEFAULT_BASE_URL)}): ")
    else:
        token = sys.stdin.readline()
    token = token.strip()
    if not token:
        print("no token given", file=sys.stderr)
        return 1
    try:
        pc = Client(api_key=token, check_server=False, retries=0, timeout=30)   # refuses a malformed token
        if not a.no_check:
            pc.objects()
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    except ParametricError as e:
        print(f"not saved: {e}", file=sys.stderr)
        return 1
    save(token)
    print(f"token saved to {path}" + ("" if a.no_check else f" (accepted by {pc.base_url})"))
    if os.environ.get("PHYSICL_API_KEY"):
        print("note: PHYSICL_API_KEY is set in this environment and takes precedence over the saved token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
