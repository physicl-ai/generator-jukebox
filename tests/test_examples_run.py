"""Every example run for real, on the service: opt-in, since it takes about 20 minutes and a token.

    JUKEBOX_RUN_EXAMPLES=1 PHYSICL_API_URL=... python -m pytest tests/test_examples_run.py

The other tests read the examples without running them, so an example broken by a change in the registry (a family
left with too few ready generators) passes them; this test does not. Each example runs at seed 1 in its own folder,
with one asset cache for all of them, and must exit 0 (enough items pass its check()) and save a stage. The saved
stages' rest in a second engine is tools/stage_checks/run_all.sh's.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p for p in (ROOT / "examples").rglob("*.py") if "robots" not in p.parts)  # robots: on a saved scene
ARGS = {"02_bins_from_registry": ["--seed", "1"]}                                            # the others: the seed first

pytestmark = pytest.mark.skipif(os.environ.get("JUKEBOX_RUN_EXAMPLES") != "1",
                                reason="runs every example on the service: JUKEBOX_RUN_EXAMPLES=1 to run it")


@pytest.fixture(scope="session")
def assets(tmp_path_factory):
    return tmp_path_factory.mktemp("assets")


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_example_runs_and_saves_its_stage(path, tmp_path, assets):
    (tmp_path / "physicl-assets").symlink_to(assets)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    run = subprocess.run([sys.executable, str(path), *ARGS.get(path.stem, ["1"])], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=1800)
    tail = "\n".join((run.stdout + run.stderr).splitlines()[-15:])
    assert run.returncode == 0, f"exit {run.returncode}:\n{tail}"
    stages = [p for p in tmp_path.rglob("*.usda") if "physicl-assets" not in p.parts]
    assert stages, f"no stage saved:\n{tail}"
