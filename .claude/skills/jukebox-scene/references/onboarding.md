# Getting started

Requirements:

- **Python 3.11.** 3.10 and 3.12 also run the package, but without the renderer: Blender's `bpy` ships for 3.11 only.
  Isaac Sim's own Python is 3.11 too.
- **A physics engine** to settle and check scenes: MuJoCo (the `[mujoco]` extra, on macOS and Linux) or Isaac Sim's
  own Python (the `[isaac]` extra, see [setup.md](setup.md)).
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
5. **Your scene.** Describe it and write its script from the closest example ([helpers.md](helpers.md)), or ask a
   coding agent for it: "a tote of groceries on a table", "a fridge with stocked shelves", "a workbench with tools
   on its board", or a photo of a setup to rebuild.
