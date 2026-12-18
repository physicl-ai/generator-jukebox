# Setup: install, configure, connect

## Setup by Claude

When Claude Code sets generator-jukebox up for a request, it does all of this itself, then goes on to the scene in the same
turn. Nothing here is handed to the user except the API token, once.

1. **The package**: if a clone of `physicl-ai/generator-jukebox` with an environment already exists in the working
   folder (`*/generator-jukebox/.venv`, or one named in a previous setup), use it. Otherwise clone it into the
   working folder (`git clone https://github.com/physicl-ai/generator-jukebox.git`; a failure here is GitHub access:
   say so).
2. **The environment**: one environment for the package and the renderer, on Python 3.11 (the only version Blender's
   `bpy` ships for). With conda: `conda create -y -p generator-jukebox/.venv python=3.11`; otherwise
   `python3.11 -m venv generator-jukebox/.venv`. Then
   `generator-jukebox/.venv/bin/python -m pip install -e "generator-jukebox[mujoco,render]"`. `bpy` is a large
   download (several hundred MB): say in one line that it is being installed, and go on. With no Python 3.11 and no
   conda, 3.10 or 3.12 runs the package (the same command; `bpy` is then skipped) and nothing can be rendered: say
   so in the report.
3. **Run everything with that interpreter by its path**: `generator-jukebox/.venv/bin/python script.py`. Never ask
   the user to activate an environment.
4. **The token and the service**: `<env>/bin/python -m generator_jukebox.doctor --json`. It says whether a token was
   found (from `PHYSICL_API_KEY` or the file saved by `login`, never its value), whether the service accepts it, and
   the first thing to fix (`next`). If no token is found, stop and tell the user, in one message: "generator-jukebox needs
   your Physicl API token: create one at https://generator.physicl.ai/api-keys, then run
   `<env>/bin/python -m generator_jukebox.login` in your terminal (it asks for the token without showing it), then
   repeat your request." Never run `login` yourself, never open or print the token file
   (`~/.config/physicl/token`), never ask for the token in the conversation or write it anywhere.
5. **Rendering** uses the same interpreter: `generator-jukebox/.venv/bin/python
   <skill>/scripts/render_stage.py STAGE.usda OUT_PREFIX eevee`. If it says `bpy` is missing (an environment made
   before the `render` extra, or not on Python 3.11), run the install line of step 2 again in a 3.11 environment.
6. **Scenes** go in their own folders next to the clone (`scenes/<name>/`), never inside the package.

## Install by hand

The package is installed from its GitHub repository (`physicl-ai/generator-jukebox`). Pick the
extra by where the script runs:

| Extra | Where | Gives |
|---|---|---|
| none | anywhere | the client: catalogue, instances, files (standard library only) |
| `[mujoco]` | standalone Python: macOS, Linux, CI | usd-core (the stage), MuJoCo (settle, check, pour), CoACD (colliders), trimesh, numpy, scipy |
| `[render]` | added to `[mujoco]`, Python 3.11 | Blender as a module (`bpy`), for `render_stage.py`: pictures of a saved stage. Skipped on other Python versions. Not for Isaac Sim's Python |
| `[isaac]` | Isaac Sim's own Python | the same without usd-core: Isaac ships its own USD, a second one clashes. MuJoCo is kept for `pour` |

```sh
python3.11 -m venv .venv && . .venv/bin/activate      # or conda; 3.10 and 3.12 also work, without [render]
pip install "generator-jukebox[mujoco,render] @ git+https://github.com/physicl-ai/generator-jukebox.git"
# from a clone, editable: pip install -e ".[mujoco,render]"
# Isaac Sim: <isaac>/python.sh -m pip install "generator-jukebox[isaac] @ git+https://github.com/physicl-ai/generator-jukebox.git"
# then, in Isaac Sim 6.2 (it ships coacd 1.0.7): <isaac>/python.sh -m pip install 'coacd>=1.0.14'
```

With CoACD 1.0.7 generator-jukebox warns once, and each object gets one convex hull instead of CoACD's pieces.

Check: `python -m generator_jukebox.doctor` prints `ready`, or the first thing to fix: a missing package (the engine's,
CoACD, `bpy`), the token, the service. Where no picture is made (CI, a cluster), `--no-render` does not require `bpy`.

Rendering a stage: `python render_stage.py STAGE.usda OUT_PREFIX [eevee|cycles] [W H]` (in the skill's `scripts/`,
and in the repository's `tools/stage_checks/`), with the `[render]` extra installed. `bpy` requires Python 3.11 and
numpy below 2; the package runs with both. Beside Isaac Sim, give `bpy` its own environment instead
(`conda create -n blender python=3.11 && conda run -n blender pip install bpy`): it is not installed into Isaac's
Python.

## Examples and tools

`pip` installs the package only. The examples and the stage tools are in the repository
(`git clone https://github.com/physicl-ai/generator-jukebox.git`):

| Folder | Holds |
|---|---|
| `examples/1_basics/`, `2_helpers/`, `3_composing/`, `4_scenes/` | the examples, in the order they introduce concepts (`2_helpers/`: one placing helper each) |
| `examples/from_photo/` | a scene rebuilt from a photo, then varied |
| `examples/robots/` | Isaac Sim scripts that add a robot to a saved scene |
| `tools/stage_checks/` | a physics check of a saved stage in MuJoCo, a Blender render, a run of every example ([stage-tools.md](stage-tools.md)) |

Run an example from an empty folder: it writes the downloaded objects (`physicl-assets/`), the stage and its log
there. `mkdir run && cd run && python ../generator-jukebox/examples/1_basics/01_first_scene.py 1`.

## Token and URL

- The token: `python -m generator_jukebox.login` saves it to `~/.config/physicl/token` (owner-only; elsewhere with
  `PHYSICL_TOKEN_PATH`); `PHYSICL_API_KEY` in the environment wins over the file; `Client(api_key=...)` over both.
  No `.env` file is read. Never read, print, store or ask for its value.
- `PHYSICL_API_URL` (environment): the API's base URL. Unset: production,
  `https://api.generator.physicl.ai/v1/jukebox`. Another deployment, when Physicl gives you one: its URL, with a
  token made in its app (a token works only with the service of the app it was made in). `doctor` names the
  environment it reached. Never switch environment on your own: only when the user asks.

```python
from generator_jukebox import Client
pc = Client()                      # the token and PHYSICL_API_URL as above; Client(parallel=8) by default
print(pc.server_version())         # {"service", "version", "build", "generators"}, or None + a warning
```

## Limits and behaviour of the service

- One object per request; `pc.instances([...])` and `pc.variations(...)` send them in parallel; `variations()` splits
  counts above 10 into several requests (same objects as one large set).
- The placing helpers download their items' files in parallel (`parallel` at a time), up to `2 x parallel` items
  ahead of the one they place: a helper that stops early (a full holder) leaves few files downloaded and unused.
  `Client(parallel=1)` downloads them one by one.
- The service rate-limits requests; 429, 500, 502, 503, 504 are retried with backoff. Keep `parallel` under ~30.
- Each request takes 0.3 to a few seconds (up to ~15 s for a heavy object); a request times out after about 30 s.
- Files come back as links to storage, downloaded once into the assets folder (cached by content hash).
- The same request (generator version, parameters, seed, format, quality) gives the same object; the service stores
  results and returns a stored one in a few tens of milliseconds, without counting usage.

## Errors

- `ParametricError` (`.status`, `.issues`): 401 token missing or wrong; 404 unknown slug; 422 parameters refused by the
  generator: read `e.issues` (which parameter, which rule), check `pc.describe(slug)` for its type, range, step and
  options, and fix the request. A value outside a generator's range for the USD twin is clamped by `to_stage` with a
  warning.
- An engine that cannot run: `Scene()` raises at once, before anything is downloaded (`engine="mujoco"` without
  MuJoCo: install the `[mujoco]` extra; `engine="isaac"` outside Isaac Sim). There is no fallback to the other engine.
- `to_stage(stage)` on a stage of your own expects it Z up (Isaac's default;
  `UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)` on a new one). Without `to_stage()`, the scene builds its own.

## Logs

```python
from generator_jukebox import show_logs
show_logs(file=True)   # progress on screen (INFO); the whole run (DEBUG) in <script>.log.jsonl (rewritten each run), one JSON object per line
```

- INFO: the connection, fetch progress (every 10 s: objects, reused, files, retries), one line per helper call
  (placed, skipped), the stage, settle, check, save.
- WARNING: each item `check()` removes and why, clamped parameters, retries.
- DEBUG (the file, or `show_logs("DEBUG")`): every request and download, why a helper skipped each item (also in its
  report's `notes`), colliders, the bump test, PhysX timings.

### A run, line by line

The table-and-tote scene of the README, run as `table_and_tote.py`, prints:

```text
15:11:00 INFO    generator_jukebox.client: connected to https://api.generator.physicl.ai/v1/jukebox: parametric-jukebox …
15:11:10 INFO    generator_jukebox.client: service: 26 objects (24 reused from storage), 8 files downloaded (7 MB), 0 retries, 10s
15:11:19 INFO    generator_jukebox.place: fill on tote: placed 24
15:11:21 INFO    generator_jukebox.client: service: 31 objects (29 reused from storage), 27 files downloaded (21 MB), 0 retries, 21s
15:11:24 INFO    generator_jukebox.place: scatter on tables: placed 5
15:11:24 INFO    generator_jukebox.place: to_stage: 2 fixed things, 29 placed objects -> /World/Setup
15:11:28 INFO    generator_jukebox.place: to_stage: 31 USD files ready (31 requested from the service)
15:11:28 INFO    generator_jukebox.place: to_stage: 2 fixed, 29 placed, 761 colliders in 4.2 s
15:11:29 INFO    generator_jukebox.place: settle (mujoco): 29 objects, moved max 76.8 mm / median 1.0 mm, 1 far, 0 start overlaps
15:11:34 INFO    generator_jukebox.place: settle (mujoco): 28 objects, moved max 1.1 mm / median 0.0 mm, 0 far, 0 start overlaps
15:11:34 INFO    generator_jukebox.place: check: rested again after taking out 1 (moved max 1.1 mm)
15:11:34 INFO    generator_jukebox.place: check: 28 passed, 1 failed (removed)
15:11:34 WARNING generator_jukebox.place: check: can_22 fell 8 cm (limit 5)
15:11:34 INFO    generator_jukebox.place: save: table_and_tote.usda (1.8 MB) in 0.0 s
```

Reading it: the service lines count objects made, those reused from earlier runs and the files downloaded (one
every 10 s during long fetches); each helper gives the count it placed and skipped (the reasons are in the file, and in the report's `notes`); `to_stage` gives
the collider count; `settle` gives how far objects moved while resting (`far`: past the limit). Here `check` took
out one can that fell, rested the rest again and kept 28. Every removal is a `WARNING` with the object's name and
the reason.

The file, `table_and_tote.log.jsonl` (named after the script, rewritten each run), keeps everything down to
`DEBUG`: each request and its time, each download, the colliders of each object and their role, the friction combine
rule, `check()`'s bump test. One JSON object per line, with `time`, `level`, `logger`, `message` and, on some
lines, an `event` and its numbers:

```json
{"time": "2026-12-08T15:11:10.196", "level": "INFO", "logger": "generator_jukebox.client", "message": "service: 26 objects (24 reused from storage), 8 files downloaded (7 MB), 0 retries, 10s", "event": "fetch_progress", "objects": 26, "reused": 24, "retries": 0, "downloads": 8, "download_mb": 6.6, "elapsed_s": 10}
```

So a batch of runs can be read back by script, for example every removal:

```python
import json
print([r["message"] for r in map(json.loads, open("table_and_tote.log.jsonl")) if r["level"] == "WARNING"])
```

| Call | Screen | File |
|---|---|---|
| `show_logs()` | `INFO` | none |
| `show_logs(file=True)` | `INFO` | `<script>.log.jsonl`, `DEBUG` |
| `show_logs("DEBUG")` | `DEBUG` | none |
| `show_logs(None, file="run.jsonl")` | off | `run.jsonl`, `DEBUG` |
| `show_logs(json=True)` | JSON lines | none |
| `show_logs(file=..., file_json=False)` | `INFO` | plain text |

Lines also show inside Isaac Sim. The token and download links are never logged.
