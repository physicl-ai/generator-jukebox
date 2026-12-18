"""show_logs(): INFO on screen, everything as JSON lines in the file, structured fields kept, root logger untouched."""
import io
import json
import logging

from generator_jukebox import show_logs


def test_screen_and_file(tmp_path):
    screen, path = io.StringIO(), tmp_path / "run.log.jsonl"
    show_logs("INFO", stream=screen, file=str(path))
    log = logging.getLogger("generator_jukebox.client")
    log.debug("GET /objects ok in 12 ms")
    log.info("service: %d objects", 3, extra={"event": "fetch_progress", "objects": 3})
    log.warning("retry 1 of 4")
    shown = screen.getvalue().splitlines()
    assert len(shown) == 2 and "service: 3 objects" in shown[0] and "WARNING" in shown[1]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["level"] for r in rows] == ["DEBUG", "INFO", "WARNING"]
    assert rows[1]["event"] == "fetch_progress" and rows[1]["objects"] == 3 and rows[1]["message"] == "service: 3 objects"
    assert not logging.getLogger("generator_jukebox").propagate


def test_called_again_replaces(tmp_path):
    a, b = io.StringIO(), io.StringIO()
    show_logs("INFO", stream=a)
    show_logs("WARNING", stream=b)
    logging.getLogger("generator_jukebox.place").info("placed 3")
    assert a.getvalue() == "" and b.getvalue() == ""


def test_log_file_holds_one_run(tmp_path):
    """A new run starts the file again; calling show_logs() twice in one run keeps the run's first lines."""
    import logging
    import os
    import subprocess
    import sys

    from generator_jukebox import show_logs

    path = tmp_path / "run.log.jsonl"
    script = ("import logging, sys; from generator_jukebox import show_logs; "
              f"show_logs(file={str(path)!r}, level=None); logging.getLogger('generator_jukebox').info(sys.argv[1]); "
              f"show_logs(file={str(path)!r}, level=None); logging.getLogger('generator_jukebox').info('again')")
    for word in ("first", "second"):
        subprocess.run([sys.executable, "-c", script, word], check=True,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})   # the package as this run finds it
    text = path.read_text()
    assert "second" in text and "again" in text and "first" not in text
    show_logs(level=logging.WARNING)


def test_the_package_root_gives_scene_and_one_version():
    """`from generator_jukebox import Scene` works, importing the package alone does not load the placing code,
    and the version is written once (pyproject reads it from the package)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    code = ("import sys, generator_jukebox as pj\n"
            "assert 'generator_jukebox.place' not in sys.modules\n"
            "from generator_jukebox import Scene, box, tray_boxes\n"
            "from generator_jukebox.place import Scene as S\n"
            "assert Scene is S and callable(box) and callable(tray_boxes)\n"
            "print(pj.__version__)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(root / "src")})
    assert out.returncode == 0, out.stderr
    project = (root / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in project and "\nversion = " not in project
    assert out.stdout.strip().count(".") == 2
