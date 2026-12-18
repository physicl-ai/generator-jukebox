# Developing generator-jukebox

For people changing the package, its docs or its examples. Using it: [README.md](README.md).

## Layout

| Path | Holds |
|---|---|
| `src/generator_jukebox/` | the package: `client.py` (the registry), `place.py` (`Scene` and the helpers), `colliders.py`, `usd_physics.py` (MuJoCo from a stage), `physx_engine.py`, `isaac.py` (the loader), `login.py`, `doctor.py`, `logs.py` |
| `examples/` | the examples, in the order they introduce concepts; `robots/` need Isaac Sim |
| `docs/` | the documentation; `api.md` is generated |
| `.claude/skills/jukebox-scene/` | the Claude Code skill; its `references/` are copies of `docs/` |
| `tests/` | the test suite |
| `tools/` | `build_docs.py`, `stage_checks/`, and internal tools (below) |

## Tests

```sh
python -m pip install -e '.[mujoco,test]'
python -m pytest -q
```

The environment needs the `[mujoco]` extra: without CoACD some tests fail. The tests use no token and no network.
`tests/test_scene.py` also holds every example to the same ending: a `MIN_PASSED`, `scene.save(...)`, then
`sys.exit(` when fewer objects pass.

## Docs are generated and copied

- `docs/api.md` is built from the package's docstrings: change the docstring, never the page.
- `docs/onboarding.md` is the one onboarding text: it is copied into `README.md` and `AGENTS.md`, between the
  `<!-- onboarding ... -->` markers.
- Every page of `docs/` is copied into the skill's `references/`, and `tools/stage_checks/render_stage.py` into its
  `scripts/`.

After changing a docstring, a page of `docs/` or the renderer: `python tools/build_docs.py`.
`python tools/build_docs.py --check` (and `tests/test_docs.py`) fails when a copy is stale.

`docs/` is what a model reads to call the package: every statement is checked against the code, and a snippet is
run as written before it goes in. Docs, examples and the skill's `templates/scene.py` follow the same conventions.

## Validating a change

The package talks to production by default. Validation runs go to the test deployment, with a test token:
`export PHYSICL_API_URL=<the test deployment's URL>` (maintainers have it) before `run_all.sh`, the examples or the
skill trials. `python -m generator_jukebox.doctor` names the environment it reached.

1. `python -m pytest -q` and `python tools/build_docs.py --check`.
2. Every example, on an empty cache, then each saved stage reopened from the file alone:
   `tools/stage_checks/run_all.sh OUT_DIR [PYTHON]` (a token is needed; about 20 minutes on MuJoCo with the default
   products). `OUT_DIR/summary.txt` has one line per example; the exit code is the number that failed. Compare the
   counts with the README's tables.
3. `python examples/4_scenes/02_conveyor_line.py 1 --products fasteners` separately: about an hour.
4. With Isaac Sim's python, the same `run_all.sh` runs the examples on PhysX and reopens each stage with the loader.

## Testing the skill as a new user

The test starts from nothing: an empty folder outside any project (no `CLAUDE.md` above it), no installed package,
no prior conversation.

1. `mkdir ~/jukebox-skill-trial && cd ~/jukebox-skill-trial && claude`. The token is the one `login` saved; for the
   no-token case, point `PHYSICL_TOKEN_PATH` at a missing file.
2. Ask it to clone `https://github.com/physicl-ai/generator-jukebox` into the folder and install the package. The
   clone brings the skill; restart `claude` if the session does not list it yet.
3. Ask for scenes as a new user would: "Build a mini-scene: a tote of groceries on a table, saved as USD", then with
   a photo: "Rebuild this setup as a generator-jukebox scene, then make six variations."
4. Check that the session installs the right extra, finds the generators, places objects with the helpers only,
   reads the reports and `check()`, saves the USD stage, looks at a render, and reports the gaps.

Scenarios and the grading rubric: `tools/skill-evals/` (`scenarios.json`, `rubric.md`).

## Internal tools

| Tool | What it is |
|---|---|
| `tools/collider_bench.py`, `tools/render_colliders.py` | the package's colliders against convex-decomposition packages on registry objects, and a render of each result |
| `tools/validation/validate_place.py`, `make_user_containers.py` | the placing helpers on a large set of registry cases, and synthetic user files for `add_file` |
| `tools/skill-evals/` | scenarios and rubric for grading the skill |

## Notes

- The client's `User-Agent` is still `parametric-jukebox/<version>`: the service's analytics reads that name.
- Requests carry the scene's name (or a hash of the script's path: no path leaves the machine) and its seed, so the
  service counts a script run again with the same seed once.
- NVIDIA's assets (robots, environments) are never committed: the robot examples load them from Isaac Sim's own
  library.
