# generator-jukebox, for coding agents

generator-jukebox is a Python package that builds physically valid starting scenes for Isaac Sim and Isaac Lab:
objects from the Physicl registry are placed on and in fixed things by placing helpers, rested by physics, checked,
and saved as one USD stage. Claude Code has a skill for it (`.claude/skills/jukebox-scene/`): if this session does
not list `jukebox-scene` (the repository was cloned after the session started), read
`.claude/skills/jukebox-scene/SKILL.md` now and follow it. Claude Code loads the skill once, when the session starts,
from the folder it started in, and its subagents get that same copy, not the files of the clone they work in: after
`SKILL.md` changes, or to use another clone's, start a new session in that clone or read its `SKILL.md`. Its critic
agent, `jukebox-critic`, loads the same way: when the session does not list it, run each critique in a general-purpose
subagent given `.claude/agents/jukebox-critic.md` (`SKILL.md`, step 6). Every other agent starts here.

## Get started

<!-- onboarding: copied from docs/onboarding.md by tools/build_docs.py -->
Requirements:

- **Python 3.11.** 3.10 and 3.12 also run the package, but without the renderer: Blender's `bpy` ships for 3.11 only.
  Isaac Sim's own Python is 3.11 too.
- **A physics engine** to settle and check scenes: MuJoCo (the `[mujoco]` extra, on macOS and Linux) or Isaac Sim's
  own Python (the `[isaac]` extra, see [setup.md](docs/setup.md)).
- **A Physicl API token** (step 2). No account yet? [Talk to Physicl](https://www.physicl.ai/talk-to-sales).

1. **Install** into a new environment; every later command uses its `python`.

   ```sh
   git clone https://github.com/physicl-ai/generator-jukebox.git && cd generator-jukebox
   python3.11 -m venv .venv && source .venv/bin/activate    # or a conda env; Isaac Sim: its own python.sh
   python -m pip install -e '.[mujoco,render]'              # Isaac Sim: '.[isaac]'
   ```

   The `render` extra installs Blender's `bpy` (several hundred MB). Install it with the package: step 4 uses it to
   render a picture of every scene you build.

2. **Token.** Create one in the Physicl Generator app, https://generator.physicl.ai/api-keys. Then
   `python -m generator_jukebox.login`: it reads the token without echo, checks it with the service and saves it to
   `~/.config/physicl/token`, readable by you only (`--logout` deletes it).

   `Client()` takes the first of: `Client(api_key=...)`; the environment variable `PHYSICL_API_KEY` (for CI, clusters,
   containers); the saved file (elsewhere with `PHYSICL_TOKEN_PATH`, or under `$XDG_CONFIG_HOME/physicl/`). No `.env`
   file is read. The service is `https://api.generator.physicl.ai/v1/jukebox` unless `base_url=` or
   `PHYSICL_API_URL` names another.
3. **Check.** `python -m generator_jukebox.doctor` checks the packages (engine, CoACD, the renderer), the token and
   the service, and prints `ready`, or the first thing to fix, and where the token came from (never its value).
   `--json` for agents, `--offline` to skip the service.
4. **A scene and its picture.** From a new, empty folder outside the clone (`CLONE` is the clone's path):

   ```sh
   python CLONE/examples/1_basics/01_first_scene.py                                   # [SEED], 42 by default
   python CLONE/tools/stage_checks/render_stage.py first_scene_s42.usda first_scene eevee
   ```

   The first line makes a table and 16 grocery variations (cartons, cans, jars) placed upright, rested and checked,
   saved as `first_scene_s42.usda` plus a `.scene.json`; about 30 s on an empty cache. The second writes
   `first_scene_3q.png`, `first_scene_front.png`, `first_scene_top.png` and `first_scene_down.png`. Look at them: `check()` tests physics
   only, the picture shows whether the scene makes sense. No scene is finished before its picture has been looked at.
5. **Your scene.** Describe it and write its script from the closest example ([helpers.md](docs/helpers.md)), or ask a
   coding agent for it: "a tote of groceries on a table", "a fridge with stocked shelves", "a workbench with tools
   on its board", or a photo of a setup to rebuild.
<!-- /onboarding -->

## What to build

Step 4 above is for a person trying the package. An agent builds the scene the user asked for: a new script, written
from the closest example and [docs/helpers.md](docs/helpers.md), run in the scene's own folder (below). First
complete the request into a brief: every element a real instance of the setting has, including those the request
implies without naming them (the totes a rack is loaded with), their counts and real-world sizes; no positions in
words. A short request gets an enriched brief: when it gives no counts, fill level or variety, choose what makes
the scene look like a good photo of a real one (a delivered grocery tote full to its rim, a dozen kinds) and write it
as targets; ask for more items than a holder takes, and check the targets from the helper reports before the first
render (a `fill()` that skipped nothing has not filled its container; objects that moved far in `settle()` have
toppled; the distinct kinds placed, not drawn, reach the variety target: the script draws enough kinds and gives
each one item early, so a full holder skips repeats, not kinds). Say its assumptions and targets in the report. A generator whose parameter range (`describe()`: `min`, `max`) does not
reach the size the brief needs cannot make that element: look for another before shrinking the brief, and confirm
the size with `pc.dimensions(slug, params=...)` at the value used, since one size parameter may scale every dimension.

**Write down why, where it is read**: the run's report is built at the end from the script and the session, with
nothing else to write. The plan goes in the script's docstring: the element table, each element's `Fit` in one word
(`good`, `acceptable`, `poor`, `stand-in` or `missing`) and why, the placing, who decides what. After each render, a
message headed `### Critique, round N` (the list, `Overall: yes|partly|no`, `Decision: iterate|stop`, each with why),
written before changing anything (Claude Code: the `jukebox-critic` agent writes the list and `Overall`);
in the final report, `### Gaps` and `### Obstacles`. After showing the render, ask two separate questions in one
message: "How does it look: good, usable or poor? Anything to add?" and "May I send the report of this run to Physicl?"
(say what it contains: the request and its pictures, the renders, the scripts, your notes, the `.scene.json`, their
feedback). **Only an explicit yes to the second question sends it**, on every run, test or production:
`Client().report(rating=, note=)` from the scene's folder, then give the report ID. Anything else, or nobody to answer:
`python -m generator_jukebox.report build --rating <their word> --note "<their words>"`, which sends nothing, then give
its path. Never your own rating. This is the run's last step, after the final message (with Gaps and Obstacles) and the
user's answers: it reads only what is already written.

- **No scene in the request** ("discover this repository", "set it up", "run it", "try it"): install with the
  `render` extra, run `doctor`, then **stop and ask the user to describe the scene to build**: an open question in
  plain text, not a menu and not a multiple-choice tool. The user describes any scene in their own words, or gives a
  photo. One sentence may quote examples of what can be asked ("a tote of groceries on a table", "a fridge with
  stocked shelves", "a workbench with tools on its board"), never as the choices. Do not run an example in place of that question: the examples are
  scripts to read, not the result.
- **Always install the `render` extra** (`.[mujoco,render]`, Python 3.11). Never leave it out to save a download.
- **Every scene you run ends with its picture**: render the saved stage, look at the image, then show it to the
  user with the report: the three-quarter view (`OUT_PREFIX_3q.png`), with your own tool for showing a file when you
  have one, otherwise opened in the user's viewer (`open FILE.png` on macOS, `xdg-open FILE.png` on Linux). Give its
  path too. A report with no picture shown is not finished.

## Where scenes and work files go

Every scene gets its own folder, `scenes/<scene-name>/`, inside a single `scenes/` folder
that sits next to the clone and never inside it. Use that location on every run, whichever
model or session does the work.

- **Root.** `scenes/` is a sibling of the clone: if the clone is `~/dev/generator-jukebox`,
  scenes go in `~/dev/scenes/`. If the user names another scenes root, use theirs.
- **Name.** `<scene-name>` is short, lowercase, with underscores (`round_table_12`). Do not
  add the model's or the run's name to it. A second attempt at the same scene uses
  `<scene-name>_v2`, never a new top-level folder.
- **Everything for the scene lives in that folder:** the script (`<scene-name>.py`), its
  `.log.jsonl`, `physicl-assets/`, the saved stage folder (`<scene-name>_s<SEED>/`, with the
  `.usda` and `.scene.json`), and the renders (`<scene-name>_3q.png`, `_front.png`, `_top.png`, `_down.png`).
- **Run from that folder:** `cd scenes/<scene-name>`, then run the script and the renderer
  with the clone's interpreter by its path.
- **Scratch and throwaway scripts** (catalogue searches, size checks) go in
  `scenes/<scene-name>/scratch/`, not in `/tmp` or elsewhere.
- **One clone, one environment.** Reuse the existing clone and its `.venv`. Do not clone
  again for a new run unless the user asks.
- **Say the path in the report:** the scene folder, the stage and the 3q render.

## Rules

- **The token is the user's.** Never read, print, search for or ask for it, never open `~/.config/physicl/token` or
  a `.env`, never run `login` yourself. If `python -m generator_jukebox.doctor` finds no token, stop and tell the
  user to create one at https://generator.physicl.ai/api-keys and run `python -m generator_jukebox.login`.
- **A token file the user names** ("use the token in FILE") holds the Physicl API token, never a GitHub one: it is
  not sent to GitHub or to any other service, and it is not opened, printed, measured or copied. Set
  `PHYSICL_TOKEN_PATH=FILE` on every command that runs the package (`PHYSICL_TOKEN_PATH=FILE python script.py`);
  the client reads it. Cloning this repository uses the user's own GitHub sign-in (`gh`, ssh, a credential
  helper); if that fails, say so and stop.
- **Never guess a call.** Signatures are in [docs/api.md](docs/api.md) (generated from the code). Slugs, presets and
  parameter names come from `pc.objects(q=...)`, `pc.describe(slug)` and `pc.dimensions(slug, ...)`.
  Ready generators only (the default search); an element with no ready generator is a gap, reported with the hidden
  generators that would make it; never `status=None` unless the user asks.
- **Helpers place objects; the script positions holders.** No computed poses for objects. One object at an exact
  spot and direction is `stack(surface, [item], at=(x, z), yaw_deg=)`. Most arrangements take several helpers, one
  call per layer or part, in the order a person would build it ([Combining helpers](docs/helpers.md#combining-helpers)).
  When no helper gives the arrangement, run the closest one and report the gap.
- **Registry generators only, unless the user says yes.** No geometry of your own (`add_box`, `add_boxes`, a mesh the
  script writes) without asking first, with the list of elements, why no generator fits and what you would build. No
  answer: leave them out and report the gaps. The hooks `hang()` makes and the user's own files need no authorisation.
- **Scripts written for variation**, from the first version: the seed chooses what is placed and how much, the
  arrangement, and the holders (preset, size, settings, colours, where they stand). Positions are computed from the
  holders, never typed. The docstring says what varies, what stays fixed and why.
- **Every request says what it stands for:** `wanted=` (the element as the user names it), `match=` (`"match"`,
  `"close"` or `"stand-in"`, from its `Fit`) and `role=` (`"holder"` or `"object"`) on every `pc.instance()`,
  `pc.variations()` and `pc.instances()` request. They are saved with the request, for what users ask for and which
  generators to build next.
- **Always this ending:** `scene.settle()`, `check = scene.check(remove=True)`, `scene.save(path)` last. No
  `to_stage()` call: `settle()` builds the stage. Report what `check()` removed and why.
- **Do not generate objects only to look at them.** Choose from `describe()` and `dimensions()`; judge the look on
  the rendered scene.
- **Look at the result before saying it is right.** `check()` tests physics only. Render the saved stage
  (`python tools/stage_checks/render_stage.py STAGE.usda OUT_PREFIX eevee`; Blender's `bpy` comes with the `render` extra) and critique the
  three-quarter and top views as a critic who has not seen the script: list every detail that is not plausible
  (scale, spacing, orientation, location, arrangement, holders, look; [docs/photo-to-scene.md](docs/photo-to-scene.md),
  step 6), each one major (a person would not accept the scene as the setting asked for) or minor. Fix the script for
  each major item and critique again, at most 3 rounds in all. With no major item left, stop: at most one more round,
  for a quick, sure fix, kept only when the scene is no emptier. Report the final list, each item fixed, minor or a gap.
- **Run scripts from the scene's folder**, `scenes/<scene-name>/` next to the clone, never inside the package (they
  write `physicl-assets/`, the stage and a log there): see [Where scenes and work files go](#where-scenes-and-work-files-go).
- **The package's code (`src/generator_jukebox/`) is not changed** without the user's go-ahead.

## Where to read

| For | Read |
|---|---|
| The shape of every script, which helper for which arrangement, recipes | [docs/helpers.md](docs/helpers.md) |
| Every call, its arguments and what it returns | [docs/api.md](docs/api.md) |
| Install, the token, service limits, errors, logs | [docs/setup.md](docs/setup.md) |
| A scene rebuilt from a photo, then varied | [docs/photo-to-scene.md](docs/photo-to-scene.md) |
| Colliders, rest poses, what `check()` tests, engines | [docs/physics.md](docs/physics.md) |
| Frames, order of steps, known limits | [docs/pitfalls.md](docs/pitfalls.md) |
| Checking and rendering a saved stage | [docs/stage-tools.md](docs/stage-tools.md) |
| A working script close to the one you need | `examples/` (`1_basics/01_first_scene.py` first) |

## Reporting a gap

Say it in the result, in one line each: an element with no generator (left out, or which stand-in), an arrangement
no helper gives, a parameter a generator lacks. Do not work around a gap silently.
