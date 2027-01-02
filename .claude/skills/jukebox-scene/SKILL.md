---
name: jukebox-scene
description: Build physically valid starting scenes for Isaac Sim / Isaac Lab with the generator-jukebox Python package (Physicl parametric registry objects placed on and in fixed things, rested by physics, checked, saved as one USD stage). Use when the user wants to install, configure or use generator-jukebox, create or vary a mini-scene (a tote of groceries, a fridge, a workbench, a rack of totes, boxes on a shelf...), reconstruct a scene from a photo or reference images, choose a placing helper, or debug a generator-jukebox script, its reports or check() failures.
---

# Building scenes with generator-jukebox

generator-jukebox turns registry generators into a starting scene: **fixed things** (a table, a tote, a shelf, a fridge)
are added at a pose, **placing helpers** put objects on or in them from geometry alone, the scene is **rested by
physics** on its USD stage (the engine named on the `Scene`: MuJoCo, or PhysX inside Isaac Sim), **checked**, and
**saved**. The saved USD file is the product: the scene Isaac Sim or Isaac Lab loads.

This text is the copy Claude Code loaded when the session started, from the folder it started in; a subagent gets the
same copy, whichever clone it works in. If `SKILL.md` has changed since, or the work is in another clone, read that
clone's `.claude/skills/jukebox-scene/SKILL.md` and follow it instead.

Read the reference that fits the task before writing code; signatures are in `references/api.md`, never guessed.

| Task | Read |
|---|---|
| Install, the token, Isaac Sim, examples, service limits, errors, logs | `references/setup.md` (the short path: `references/onboarding.md`) |
| Any script: every call, its arguments and what it returns | `references/api.md` (generated from the code; 50 KB: list the calls with `grep -n "^### "`, then read those you need) |
| The shape of every script, which helper for which arrangement, combining helpers, holders, `part=`, recipes | `references/helpers.md` |
| Rebuild a scene from a photo or reference images, then vary it | `references/photo-to-scene.md` |
| Colliders, rest poses, what `check()` tests, engines, options | `references/physics.md` |
| Known traps: frames, order of steps, generators, physics | `references/pitfalls.md` |
| Check a saved stage in MuJoCo, open it in Isaac Sim (`python -m generator_jukebox.isaac`), render it | `references/stage-tools.md` |
| A new script | `templates/scene.py` (runs as is; replace the marked parts) |
| Look at a saved scene | `scripts/render_stage.py STAGE.usda OUT_PREFIX eevee` (Blender's `bpy`) |
| Compare renders with a reference image | `scripts/mosaic.py OUT.png photo.jpg=photo render.png=seed 1 ...` |

The package's `examples/` are in its repository, not in the pip install (`references/setup.md`): `1_basics/`,
`2_helpers/` (one placing helper each), `3_composing/`, `4_scenes/` (whole cells), `from_photo/`. Read the closest
one before writing a new script.

## End to end, from one request

The user gives a request (a description, a photo, or both) and gets the scene: the saved USD stage, a render of it,
and a short report. Everything in between is done here, in the same turn, without handing steps back: no "activate
this environment", no "run this command", no "now ask me for the scene". The only thing the user may have to do is
save their API token once (step 1).

**No scene in the request** ("set up the jukebox", "try this repository", "show me what it does"): set up (step 1),
then ask the user to describe the scene to build: an open question in plain text, not a menu and not a
multiple-choice tool. The user describes any scene in their own words, or gives a photo. One sentence may quote
examples of what can be asked ("a tote of groceries on a table", "a fridge with stocked shelves", "a workbench with
tools on its board"), never as the choices. Do not run the
package's examples in place of a scene: they are scripts to read before writing one, not the result.

## Workflow

**Write down why, where it is read**: the run's report is built at the end from the script and the session (step 7),
with nothing else to write. The plan goes in the script's docstring (step 4): the element table, each element's
`Fit` in one word (`good`, `acceptable`, `poor`, `stand-in` or `missing`) and why, the placing, who decides what.
After each render (step 6), the `jukebox-critic` agent's critique (or yours, in a message headed
`### Critique, round N`), then `Decision: iterate|stop` and why, in a message, before changing the script. In the
final report (step 7), `### Gaps` and `### Obstacles` (what got in the way, and the time it cost).

1. **Set up, silently, when needed** (`references/setup.md`, "Setup by Claude"): find the package's environment or
   create one (clone, a dedicated environment on Python 3.11, editable install with the `[mujoco,render]` extras),
   and run every script with that environment's interpreter by its path (`<env>/bin/python script.py`), never by
   asking anyone to activate it. Check with `<env>/bin/python -m generator_jukebox.doctor --json`. Then go straight
   on to the scene. The token is the user's (`PHYSICL_API_KEY`, or the file `login` saved): doctor says only whether
   it is found and accepted; if not, stop and give the one-time instruction from `references/setup.md`, and nothing
   else to do by hand. If the user names a file holding the token, set `PHYSICL_TOKEN_PATH=FILE` on every command
   that runs the package; never open, print or measure the file, and never send it to GitHub or any other service
   (it is the Physicl API token, not a GitHub one).
2. **Complete the request into a brief**, before choosing any generator. A short request leaves out what every
   real instance of that setting has; write it down:
   - every element, including those the request implies without naming them (the totes a rack is loaded with, the items
     in each tote, the floor the rack stands on);
   - counts;
   - real-world sizes, and the size each holder needs to take what goes on or in it (a workbench is about 0.9 m
     high; a pegboard for 12 tools is about 1.2 m wide).
   **A short request gets an enriched brief.** When it gives no counts, fill level or variety, choose what makes the
   scene look like a good photo of a real one, and write it as targets:
   - fill: how full each container or shelf is (a delivered grocery tote: to its rim; a stocked fridge shelf: front
     to back);
   - variety: how many distinct kinds, and how many repeats of each;
   - order: **ordered**, unless the request asks for a mess (messy, cluttered, jumbled, after service) or the
     setting is one (a pick bin, a poured tote, a junk drawer). Ordered: each product with its repeats, side by
     side (a block of the same jar, a row of the same can), square to its holder, nothing resting on other items
     unless stacked as stock is (boxes on boxes, crates in a stack). Messy: the helpers' mixed and heaped options,
     on purpose;
   - look: what must stand, which colours, what is seen first.
   **Overfill: ask for about 3 times what a holder takes.** `fill()` skips the rest at no cost (repeats drawn from
   the shared pool: each design is requested once); too few leave the holder half full. The targets are checked
   before the first render (step 5). What the request says overrides them. Variety is the script's: draw at least as many kinds as the
   target. In an ordered scene, keep each kind's repeats together in what goes to a helper, group after group, the
   groups to be seen first. Variety shows between scenes (each seed: other presets, products, sizes, layout) and
   between groups side by side; single items of every kind shuffled over a surface are messy, not varied.
   **Compose what is seen.** The picture is the top of each holder (a tote's top layer, a shelf's front row), not
   what is inside. Plan it as a photographer would:
   - mixed: several kinds side by side, each as a group, never one kind spread over the whole surface;
   - repeats grouped: the same product side by side (a block of jars, a row of cans, loose produce in two or three
     groups), never single items strewn through the others;
   - big flat packs (trays, boxes, bags) below or along the walls, never covering the top, never on the rim.
   The last helper call into a holder decides its top: give it the mix to be seen, in proportion. The repeats'
   weights set what is inside; they do not decide the top.
   **Fill the bottom for the top.** The items meant to be seen rarely fill a holder alone. Fill the bottom first
   with filler that no view shows (compact items: cans, boxes, cartons), with `fill(..., height_limit=)` at the rim
   minus the height of the top layer; then put the visible items in last, standing where they stand in reality
   (`rotations="standing"`: a carton, a cereal box, a bottle, a loaf rise above the rim), with filler packed around
   them up to the rim to hold them up. The recipe, in five `fill()` calls: `references/helpers.md`, "A packed
   container, in layers", and `examples/3_composing/03_packed_tote.py`.
   Elements, counts, sizes and targets only: placement is not written out in words, it is judged on the render
   (step 6). Say the brief's assumptions and targets in the report.
   Then **describe the scene** as a table: each element of the brief (holder or object), the registry generator for
   it, its size or preset, and the helper that places it. Elements with no generator are listed as gaps from the
   start and left out; to make one yourself, ask the user first (Rules, "Registry generators only"). From a photo: `references/photo-to-scene.md`.
3. **Find the generators**: `pc.objects(q=...)`, `pc.objects(tag=...)`, `pc.families()`; then `pc.describe(slug)`
   for its parameters and presets, and `pc.dimensions(slug, preset=..., params=...)` to confirm a size without
   downloading anything.
   **Ready generators only**: the default search (`status="ready"`). An element with no ready generator is a gap,
   reported with the hidden generators that would make it, if any; never `status=None` unless the user asks.
   **A generator that cannot reach the size the brief needs cannot make that element.** Each number parameter's
   range is in `describe()` (`min`, `max`); a value outside it is refused (422). When the brief's size is outside
   the range, look for another generator before changing the brief; shrink the size only when none reaches it, and
   report that as a gap. Then confirm the result with `pc.dimensions(slug, params=...)` at the value the script will
   use, not only at the default: a generator with one size parameter may scale every dimension with it.
   **Before the first run, check every size the script will ask for**, those drawn from the seed too (both ends of each
   draw), against `min` and `max`: one value outside stops the whole build.
4. **Write the script** from `templates/scene.py`: a docstring with the element table, constants for sizes and
   positions, `show_logs(file=True)`, a named `Scene(pc, engine=engine_here(), seed=SEED, name=...)` (PhysX where
   Isaac Sim is installed, else MuJoCo), holders with `scene.add`, objects from the client placed with the helpers,
   then `release([...])` for holders a robot or a conveyor will move (cups, totes, a pallet) -> `settle` ->
   `check(remove=True)` -> `save` (always last; it also writes `<name>.scene.json` for the mini-scenes app). No
   `to_stage()` call: `settle()` builds the stage. No robots in the script: the saved scene is what a robot is
   added to. Repeated items (products on shelves, cans, fruit, parts) come from one shared pool, requested once and
   drawn again for every holder (`rng.choices(pool, k=n)`; `references/helpers.md`, "Many objects: a shared pool").
   Size it to the setting: as many distinct products as a real one holds (a dozen in a home fridge, hundreds along a
   supermarket aisle), each with one or a few variations, repeated as it would be (a pack of identical cans, a row
   of the same bottle). A `variations()` call per lane or bin makes every item a new object: each one made, billed
   and downloaded, placed or not.
   **Write it for variation from the first version**, even when one scene is asked for. Before coding, list what the
   seed may change at each level, and what stays fixed and why:

   | Level | What the seed can choose |
   |---|---|
   | seed | every free choice, through one `random.Random(SEED)` and a small `draw()` that prints what it chose (the template has it) |
   | helpers | what goes in each place (families, designs, their mix), how many, how full, which arrangement |
   | holders | generator or preset, size, settings (door angle, number of shelves, drawers pulled out), colours, where each one stands |

   The seed decides what is there, not only its size: several families per place, a new pool per seed. Positions are
   computed from the holders (sizes, `shelves()`, `compartments()`), never typed, so that a holder can change or move.
   What the user asked for stays fixed, and what makes the setting real (the sink under the window). A low amount is a
   choice, written in the docstring. Colours and products alone are not enough: the seed also changes the size or the
   model of some holders, and an arrangement; if it cannot, the docstring says why.
   **Every request says what it stands for**: `wanted=` (the element as the user names it: "conveyor belt"),
   `match=` from its `Fit` (good: `"match"`; acceptable or poor: `"close"`; stand-in: `"stand-in"`) and `role=`
   (`"holder"` or `"object"`), on every `pc.instance()` and `pc.variations()` call and in every `pc.instances()`
   request. They are saved with the request, for what users ask for and which generators to build next.
5. **Run it** with the clone's interpreter, from the scene's folder, `scenes/<scene-name>/` next to the clone,
   never inside the package (see "Where scenes and work files go" below; it writes `physicl-assets/`, the stage and
   its log there).
   Read every helper report (`placed`, `skipped`, `notes`), the settle result (`engine`, `moved_far`,
   `start_overlaps`) and the check result (`passed`, `failed` with reasons, `holders` for every released holder:
   did it stay put and keep its items, and `unsettled`). Then read the run's log, `<script>.log.jsonl` (one JSON
   record per line, the whole run at DEBUG): its WARNING lines first, then whatever explains them (`jq -c
   'select(.level=="WARNING")'`, or grep). A start overlap or a check failure names its cause there: find it in
   the log before changing the script, and say it in the report.
   **Before the first render, check the targets** (step 2) from these reports: a container whose `fill()` skipped
   nothing is not full (add items); objects that moved far in `settle()` have toppled or fallen (find which in the
   log); the distinct kinds placed (`scene.placed()`, by slug and preset), not those drawn, reach the variety
   target; the last call into each holder holds the kinds meant to be seen and no large flat pack, and the
   filler below it stops under the rim, leaving room for them. Fix and rerun
   first: the first render shows a scene that already meets its targets.
   Never remove an object, a choice of the seed or a check only to make a run shorter. What you fix or leave out while
   testing goes back before the last build, or is listed in the report as left out, with the reason.
   To stop a run, kill the process id you started (`kill PID`), never by name (`pkill -f run.sh`): a name also
   matches other people's and other sessions' programs.
6. **Look at it**: render the saved stage (`<env>/bin/python scripts/render_stage.py`; Blender's `bpy` is in the
   same environment, `references/setup.md`) and compare with the request or the reference image (`scripts/mosaic.py`).
   Look at the image before saying the scene is right; fix and rerun what does not match. The registry has no
   picture of a generator or preset: generators are chosen from `describe()` and `dimensions()`, and the look is
   judged here, on the scene; do not generate objects only to look at them.
   `check()` tests physics only: a scene can pass it and still make no sense. **Each round is, in this order:**
   1. run the script, render, wait until the render command has ended (views of two builds mixed make a wasted
      critique), look at the renders (the three-quarter view, and for a container its down view: what is inside,
      under the rim), and check that the last fix did not empty another place;
   2. **critique**: call the `jukebox-critic` agent (`.claude/agents/jukebox-critic.md`; the Agent tool,
      `subagent_type: "jukebox-critic"`, `run_in_background: false`: wait for its answer) with the request word for
      word, the user's photo or reference images (their paths) when there are some, the brief's assumptions (its order:
      ordered or messy, included), its
      known gaps (elements no generator or helper can make: the critic counts them apart, never as major) and the
      paths of all four renders, never the script. It answers with the list of what is not plausible, each item **major**
      or **minor**, and `Overall: yes|partly|no` (yes: no major item). When `jukebox-critic` is not among your agents (the repository was cloned after
      the session started: agents load with the session), call a new general-purpose agent instead, each round
      (`subagent_type: "general-purpose"`; never a message to an earlier one: the critic sees each round fresh), its
      prompt the whole of `.claude/agents/jukebox-critic.md` below its front matter, then the same request,
      assumptions and paths. Only without subagents, write the critique
      yourself, as a critic who has not seen the script and knows the real setting, in a message headed
      `### Critique, round N`;
   3. **decide**, in a message of its own, before any command: its first line is `Decision: iterate` or
      `Decision: stop`, then why: what you fix now, the items furthest from the request first, and what you leave and
      why (a gap, or the critic is wrong). In an ordered scene, "more variety" is answered with more kinds, as
      groups, and "not full" with more items placed, never by shuffling items one by one or piling them on others;
   4. only then change the script.

   Every round has its critique, the first and the last included, even when the fault is obvious: a critique only
   thought is lost, and a script change with no critique since the last render is a skipped round. A render only to
   check one fix is not a round: say so in a line before it ("checking the fix, no critique"). Look at least for:
   <!-- checklist: copied from .claude/agents/jukebox-critic.md by tools/build_docs.py -->
   - scale: objects the right size next to each other and to their holder;
   - orientation: what should stand is standing (bottles, cartons, glasses), unless the request asks otherwise;
   - location: objects where the request says (the right shelf, the right bin), not all in one corner;
   - arrangement: no holder empty that should be full, nothing alone on a large surface, nothing hidden under or
     behind the rest, repeated products as a real one would repeat them;
   - order: in an ordered scene, each product grouped with its repeats and square to its holder, nothing resting on
     other items unless stacked as stock is. Single items of many kinds shuffled together, or items piled on items,
     are a mess, not variety; grouped repeats are normal stock, not low variety. In a scene asked to be messy, neat
     rows are as wrong;
   - holders: facing the right way (a fridge's door, a shelf's open side) and standing on something;
   - look: colours and materials as asked; each stand-in acceptable as what it replaces;
   - anything the request asks for that is missing, and anything present that does not belong.
   <!-- /checklist -->
   Each **major** item: fix the script and rerun, then critique the new renders; at most 3 critique rounds in all,
   the last one on the renders you deliver (what the third finds is reported, not fixed). What cannot be fixed (no
   generator, no helper) stays on the list as a gap.
   **`Overall: yes`, with no major item: stop**, and report the minor items as they are. At most one more round, for a
   minor item whose fix is quick and sure: first keep a copy of the script, the stage and the renders the critic
   accepted, and deliver the new build only when it is no emptier (each holder keeps at least as many items and kinds,
   and `check()` removes no more). Otherwise deliver the copy.
   **The delivered scene comes from the delivered script.** After any change to the script, its constants included,
   build and render the delivered seed again; otherwise undo the change.
   **Build only the seed asked for**, and do not offer another: the script is written to vary (step 4), running its
   other seeds is the user's choice.
7. **Report, with the picture shown**: show the user the final three-quarter render (`OUT_PREFIX_3q.png`), not only
   its path: with a tool that sends or displays a file when the session has one, otherwise by opening it in their
   viewer (`open FILE.png` on macOS, `xdg-open FILE.png` on Linux). Then the report: the scene folder, the stage and
   the 3q render, the brief's assumptions, what is in the scene (placed versus asked, what `check()` removed and why), the critic's list for the final
   renders (each item fixed, minor or a gap), stand-ins and gaps, and the
   command that makes a variation (`<env>/bin/python script.py SEED`).
   When the main element of the request has no generator and is assembled from others (a snooker table from planks,
   turned legs and slabs), the report's first lines say so, with the generators used and those the registry marks
   `hidden` (not reviewed).
   In the gaps and obstacles, separate what you measured from what you suppose: name a generator or a helper as the
   cause only after a test that shows it, otherwise write "probably". Every build lost is an obstacle, the first included.
   Then ask, in one message, two separate questions in plain text:
   1. "How does it look: good, usable or poor? Anything to add?"
   2. "May I send the report of this run to Physicl? It contains your request and its pictures, the renders, the
      scripts, my notes on the run, the `.scene.json` and your feedback. Without your yes, nothing is sent."

   **Send only after an explicit yes to the second question.** A rating, a comment, silence or an unclear answer is
   not a yes. The same for every run and every service, test or production: a yes given for an earlier run does not
   count. From the scene's folder:
   - **yes**: `<env>/bin/python -c 'from generator_jukebox import Client; print(Client().report(rating="<their word>", note="<their words>"))'`.
     It builds `report/index.html` and sends it to Physicl as a feedback report, through the API (the service holds
     the tracker's access, never the agent). Give the path of `report/index.html` and the report ID (`id`). If the call
     fails, say so and give the page's path.
   - **anything else, or nobody to answer**: `<env>/bin/python -m generator_jukebox.report build --rating <their word> --note "<their words>"`,
     which sends nothing. Give the page's path and say that nothing was sent.

   Never your own rating: without one of the three words, leave `rating` out (another answer goes in `note`).
   **This is the run's last step**: it reads only what is already written, so everything comes before it: the last
   critique, the final message with `### Gaps` and `### Obstacles`, and the user's answers. Nothing after it but its
   result: a later change is missing from the report.
8. **Vary it** (when asked, or when the request is a family of scenes): sizes, counts, presets and arrangement drawn
   from the seed in the same script, so thousands of setups come from `script.py SEED` with no model in the loop.
   Before a series, build two seeds and compare them: look at both renders, count the designs they share; above half,
   widen the draws first. In a short series, spread the most visible choices (layout, main colour): each option once
   before any repeats. Report what a seed left empty apart from what was asked for and did not fit.
   Run each new seed to the end and look at its render before delivering it: a seed can be refused an object or leave
   a holder empty. Fix the script, not the seed.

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

- **Helpers only.** Place objects with the library's helpers and their documented arguments, as a user who knows
  nothing about the geometry would. No hand-written placement (computed poses for items, custom layouts, a separate
  physics script). When a helper cannot do what the scene needs, run the natural call, show its result, and report
  the gap (what is missing, which helper or parameter would close it); a workaround only when the user asks, and
  labelled as outside generator-jukebox. Fixed things (holders) are positioned by the script: that is scene layout, not
  placement. A holder that stands on another holder (a tote on a station or a rack deck, a cup on a table) must fit
  where it is put: its footprint inside the space it is given (a lane, a deck, between dividers), turned so it fits
  (a rectangular tote runs along its lane), and clear of every fixed thing. Check it from the sizes
  (`pc.dimensions`, the holder's parts) before running; two fixed things are never tested against each other, so an
  overlap only shows once the holder is released. A container that stays empty can be placed with `fill()` on its
  holder instead, which fits it against the colliders.
- **Registry generators only, unless the user says yes.** Never make geometry yourself without the user's explicit
  authorisation: no `add_box`, `add_boxes` or `tray_boxes`, no mesh written by the script, no mesh file you made.
  Before writing the script, ask once, in plain text, with the full list: each element, why no generator fits (what
  was searched), what you would build (how many boxes or meshes), what the scene loses without it. Build only what the
  user accepts. No answer, or nobody to ask: leave them out and report them as gaps. A need found later: stop and ask
  then. Each accepted part is a `stand-in` in the table and in the report. No authorisation needed for the hooks
  `hang()` makes, nor for a file the user gave (`add_file`).
- **Model once, script for the variations.** Claude may design a scene (its table, script and parameter ranges);
  every variation then comes from the script and its seed alone.
- **The USD stage is the scene.** `settle()` and `check()` build it and run on it; `scene.save(path)` is always the last
  step, inside Isaac or not (`self_contained=True` when the folder will move). Never make saving conditional.
- **Say who decided what.** The script's docstring separates what generator-jukebox found from the geometry from what the
  script decides by hand, above all parts picked by a generator's own part names (they are that generator's, not a
  standard: another generator or a renamed part breaks the script). See "Who decides what" in `templates/scene.py`.
- **Report honestly**: placed versus asked, what `check()` removed and why, what was left out (registry gaps), what
  is a stand-in. Never present a stand-in as the real element.
- **Library changes**: the package's own code (`src/generator_jukebox/`) is not modified without telling the user
  and getting a go-ahead; a missing capability is reported as a gap first.
- **Secrets**: never open, print, search, copy or edit the token file (`~/.config/physicl/token`), a `.env` or any
  file holding the token, never run `login` for the user, and never ask for the token in the conversation; the
  client reads it by itself.
- **External service**: one object per request; batches go through `pc.instances([...])` or `pc.variations(...)`
  (parallel, 8 at a time by default, retried on 429); keep `Client(parallel=...)` under about 30. The helpers
  download their items' files themselves, `parallel` at a time, ahead of the one they place: never download items
  in a loop of your own before calling them, and never set `parallel=1` (one file at a time).
