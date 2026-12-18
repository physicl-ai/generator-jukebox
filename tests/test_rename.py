"""The package is generator_jukebox; parametric_jukebox, its old name, still works (one warning) until 2.0."""
import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": SRC},
                          timeout=120)


def test_old_name_gives_the_same_objects_with_one_warning():
    r = _run("import warnings\n"
             "with warnings.catch_warnings(record=True) as w:\n"
             "    warnings.simplefilter('always')\n"
             "    import parametric_jukebox, parametric_jukebox.place as old_place\n"
             "    from parametric_jukebox.place import Scene\n"
             "    from parametric_jukebox import Client, show_logs\n"
             "import generator_jukebox, generator_jukebox.place as new_place\n"
             "assert old_place is new_place and Scene is new_place.Scene\n"
             "assert Client is generator_jukebox.Client and show_logs is generator_jukebox.show_logs\n"
             "assert parametric_jukebox.__version__ == generator_jukebox.__version__\n"
             "ours = [x for x in w if 'renamed generator_jukebox' in str(x.message)]\n"
             "assert len(ours) == 1 and ours[0].category is FutureWarning, [str(x.message) for x in w]\n"
             "print('ok')")
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_old_name_after_new_name_is_the_same_module():
    r = _run("import generator_jukebox.colliders as c\n"
             "import parametric_jukebox.colliders as old\n"
             "assert old is c\nprint('ok')")
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_isaac_loader_help_under_both_names():
    for name in ("generator_jukebox.isaac", "parametric_jukebox.isaac"):
        r = subprocess.run([sys.executable, "-m", name, "--help"], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": SRC}, timeout=120)
        assert r.returncode == 0 and "usage" in r.stdout.lower(), (name, r.stderr[-500:])
