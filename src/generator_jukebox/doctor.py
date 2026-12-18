"""Is this Python ready to run the jukebox? `python -m generator_jukebox.doctor` checks, in order: Python, the package,
an engine (the MuJoCo extras or Isaac Sim), CoACD, the renderer (Blender's bpy, the [render] extra), the API key (where
it came from, never its value) and the service (reached, key accepted). It ends with `ready` (exit 0) or
`next step: <the first thing to fix>` (exit 1).

    python -m generator_jukebox.doctor             # everything, one catalogue request to the service
    python -m generator_jukebox.doctor --offline   # no request: the local checks and where the key was found
    python -m generator_jukebox.doctor --json      # one JSON object, for coding agents
    python -m generator_jukebox.doctor --no-render # where no picture is made (CI, a cluster): bpy is not required
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version

from . import __version__
from .client import (DEFAULT_BASE_URL, KEY_HELP, TOKEN_APP_URL, Client,
                     ParametricError, environment, stored_token, token_path)
from .colliders import COACD_MIN

MUJOCO_EXTRAS = {"pxr": "usd-core", "mujoco": "mujoco", "numpy": "numpy", "scipy": "scipy", "trimesh": "trimesh"}
INSTALL = "install the [mujoco] extra, or run inside Isaac Sim"
RENDER = "pip install 'generator-jukebox[render]' (from a clone: pip install -e '.[mujoco,render]')"


def _found(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _dotted(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in (v.split(".") + ["0", "0"])[:3] if x.isdigit())


def checks(offline: bool = False, render: bool = True) -> list[dict]:
    """Each check: {name, ok, detail, fix}; fix is what to do when it is not ok."""
    out: list[dict] = []

    def add(name, ok, detail, fix=""):
        out.append({"name": name, "ok": bool(ok), "detail": detail, "fix": "" if ok else fix})

    py = sys.version_info
    add("python", py >= (3, 10), f"{py.major}.{py.minor}.{py.micro} at {sys.executable}",
        "Python >= 3.10 required")
    add("package", True, f"generator-jukebox {__version__}")

    missing = [pip for mod, pip in MUJOCO_EXTRAS.items() if not _found(mod)]
    isaac = _found("isaacsim")
    engine = "Isaac Sim" if isaac else "MuJoCo" if not missing else None
    add("engine", engine, f"{engine} (settle and check run there)" if engine else f"missing: {', '.join(missing)}",
        INSTALL)

    try:
        v = version("coacd")
    except PackageNotFoundError:
        v = None
    need = ".".join(map(str, COACD_MIN))
    add("coacd", v and _dotted(v) >= COACD_MIN, f"coacd {v}" if v else "missing",
        f"coacd >= {need} required (Isaac Sim 6.2 pins 1.0.7)")

    if not render:
        add("render", True, "not checked: --no-render")
    elif isaac:
        add("render", True, "not checked inside Isaac Sim: render_stage.py runs from another environment with bpy")
    elif _found("bpy"):
        try:
            add("render", True, f"bpy {version('bpy')} (render_stage.py: pictures of a saved stage)")
        except PackageNotFoundError:
            add("render", True, "bpy (render_stage.py: pictures of a saved stage)")
    elif (py.major, py.minor) != (3, 11):
        add("render", False, f"bpy missing, and it ships for Python 3.11 only (this is {py.major}.{py.minor})",
            f"make the environment on Python 3.11, then {RENDER}; or --no-render where no picture is made")
    else:
        add("render", False, "bpy missing (Blender as a module: the picture every scene is checked with)", RENDER)

    key = os.environ.get("PHYSICL_API_KEY")
    where = "from the environment variable PHYSICL_API_KEY"
    if not key:
        key, where = stored_token(), f"from {token_path()}"
    add("api key", key, where if key else f"not found (PHYSICL_API_KEY unset, no {token_path()})", KEY_HELP)

    url = (os.environ.get("PHYSICL_API_URL") or DEFAULT_BASE_URL).strip()
    if offline:
        add("service", True, f"{url} (not asked: --offline)")
    elif not key:
        add("service", False, f"{url} (not asked: no key)", KEY_HELP)
    else:
        try:
            pc = Client(check_server=False, retries=0, timeout=30)
            info = pc.server_version() or {}
            every = pc.objects(status=None)
            n, ready = len(every), sum(o.status == "ready" for o in every)
            add("service", True, f"{pc.base_url} ({environment(pc.base_url)}), build {info.get('build', '?')}, {n} generators "
                f"({ready} ready), key accepted")
        except ValueError as e:                                 # a key with characters a header cannot carry
            add("service", False, str(e), "the token is malformed: run login again")
        except ParametricError as e:
            refused = e.status in (401, 403)
            add("service", False, str(e),
                (f"key refused by production: its tokens come from {TOKEN_APP_URL}; a token made in another "
                 f"deployment's app needs PHYSICL_API_URL set to that deployment" if environment(url) == "production"
                 else f"key refused by {url}: use a token made in that deployment's app") if refused
                else "service unreachable")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator_jukebox.doctor", description=__doc__.split("\n\n")[0])
    ap.add_argument("--offline", action="store_true", help="no request to the service")
    ap.add_argument("--json", action="store_true", help="one JSON object on stdout")
    ap.add_argument("--no-render", action="store_true", help="do not require bpy (CI, a cluster: no picture is made)")
    a = ap.parse_args(argv)
    results = checks(offline=a.offline, render=not a.no_render)
    bad = next((c for c in results if not c["ok"]), None)
    if a.json:
        print(json.dumps({"ready": bad is None, "next": bad["fix"] if bad else None, "checks": results}, indent=2))
    else:
        for c in results:
            print(f"{'ok' if c['ok'] else 'not ok':8} {c['name']:9} {c['detail']}")
        print("ready" if bad is None else f"next step: {bad['fix']}")
    return 0 if bad is None else 1


if __name__ == "__main__":
    sys.exit(main())
