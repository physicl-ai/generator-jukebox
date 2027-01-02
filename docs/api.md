# API reference

Generated from the code by `tools/build_docs.py`: do not edit by hand. Signatures and descriptions are the package's
own docstrings. How to choose between the helpers: [helpers.md](helpers.md); install and configuration:
[setup.md](setup.md); rebuilding a scene from a photo: [photo-to-scene.md](photo-to-scene.md); known traps:
[pitfalls.md](pitfalls.md).

## The client: objects from the registry

`from generator_jukebox import Client`. One object per request; files are downloaded once into an assets folder, cached by content hash.

### `Client`

*class, `generator_jukebox.client`*

Client for the parametric object service.

>>> pc = Client()          # token: api_key=, else PHYSICL_API_KEY, else the file python -m generator_jukebox.login wrote
>>> pc.objects(q="carton")                                   # find generators; pc.describe(slug): parameters, presets
>>> cartons = pc.variations("containers/packaging/cartons-milk-juice", 12, seed=1)
>>> Scene(pc).scatter(table, cartons, region=...)            # the scene downloads what it places

### `Client.__init__(api_key: str | None = None, base_url: str | None = None, timeout: float = 300.0, retries: int = 4, parallel: int = 8, check_server: bool = True)`

*method, `generator_jukebox.client`*

`api_key`: the API token; else the environment variable PHYSICL_API_KEY, else the file
`python -m generator_jukebox.login` saved. None of them: ValueError. `base_url`: the API's base URL; else
PHYSICL_API_URL, else the hosted API (production). `timeout`: seconds per request. `retries`: how many times a
throttled or failed request (429, 500, 502, 503, 504) is sent again, with backoff. `parallel`: requests sent
at once by `instances()` and `variations()` (keep it under about 30: the service rate-limits requests).
`check_server`: ask the server's version once now and log it (`server_version()`).

### `Client.server_version() -> dict[str, Any] | None`

*method, `generator_jukebox.client`*

The API server's identity (GET /version): service, version, build (the commit it runs), number of
generators; logged at INFO. None, with a warning, when the server cannot be reached or is too old to say.

### `Client.objects(*, category: str | None = None, q: str | None = None, tag: str | None = None, usage: str | None = None, status: str | Iterable[str] | None = 'ready') -> list[ObjectType]`

*method, `generator_jukebox.client`*

The object types available, filtered by top-level category, free text, tag, usage category and review
status: by default the generators reviewed as ready only. `status`: "ready", "beta", "hidden", "none" (no
status yet), several (`status=("ready", "beta")`), or None for every generator whatever its status.

### `Client.families(*, category: str | None = None, status: str | Iterable[str] | None = 'ready') -> dict[str, dict[str, list[ObjectType]]]`

*method, `generator_jukebox.client`*

The registry as a tree: family (the slug's first part, e.g. "containers") -> sub-family (the first two
parts, e.g. "containers/packaging") -> its generators (ObjectType: slug, title, version, tags, usage
categories, preset count), each level sorted, largest families first. `category` keeps one family; `status`
as in `objects()` (default: ready only; None: all). `format_families(pc.families())` gives a readable summary.

### `format_families(tree: Mapping[str, Mapping[str, Sequence['ObjectType']]], examples: int = 4) -> str`

*function, `generator_jukebox.client`*

A readable summary of `Client.families()`: one line per family with its count, one per sub-family with its
count and a few generator names.

### `Client.describe(slug: str) -> dict[str, Any]`

*method, `generator_jukebox.client`*

Parameters (type, unit, min/max/step, options, default) and presets (name, label, values) of a type, and
its `status` (as `ObjectType.status`).

### `Client.dimensions(slug: str, *, preset: str | None = None, params: Mapping[str, Any] | None = None, seed: int | None = None) -> Dimensions`

*method, `generator_jukebox.client`*

Bounding box of an object of this type with these parameters, without downloading a model.

### `Client.instance(slug: str, *, preset: str | None = None, params: Mapping[str, Any] | None = None, seed: int | None = None, jitter: float | None = None, random: bool = False, format: str = 'glb', quality: str = 'preview', wanted: str | None = None, match: str | None = None, role: str | None = None, mass: float | None = None, density: float | None = None, _batch: int = 1) -> Instance`

*method, `generator_jukebox.client`*

One object. Without `params`: the generator's defaults, or `preset`, with a small variation drawn from
`seed` (sizes within ±jitter of their value, angles and shape factors within ±jitter of their range; colours
kept; jitter defaults to 0.08, at most 0.5; 0 gives the exact defaults or preset). With `params`: exactly those, on the defaults or
preset. `random=True` draws every parameter within its limits: valid, not necessarily realistic.

`wanted`, `match`, `role` (optional, usage statistics only): what the object stands for in the scene, as the
user would name it ("conveyor belt"), how well this generator matches it ("match", "close", "stand-in"), and
whether it is a "holder" (something things are placed on or in) or an "object" (something placed).

`mass` (kg) or `density` (kg/m³ over its colliders: about 2300 for stoneware, 1000-1200 for plastic,
600 for wood): its mass when it moves in a simulation (placed, or a released holder), instead of the one its
USD file carries. For an object whose file has none or the 1 kg placeholder some generators write (`to_stage`
warns). Not sent to the service: the object made is the same.

### `Client.instances(requests: Iterable[tuple[str, Mapping[str, Any]]], *, on_error: str = 'raise') -> list[Instance]`

*method, `generator_jukebox.client`*

Several single objects at once: `requests` = [(slug, {preset, params, seed, jitter, format, quality,
wanted, match, role, mass, density}), ...], sent in parallel (`parallel` at a time); the instances come back in the same
order. One request per object, as the hosted API expects; a whole scene's objects in one call.

`on_error`: "raise" (default), one refused object fails the call, once every request was sent; "reseed", an
object the service finds no valid variation for at its seed is asked for again with up to 5 other seeds,
derived from its own (the same run gives the same objects), with a WARNING naming it; `Instance.seed` is the
seed used. Any other error (a value out of range, an unknown preset) is raised either way.

### `Client.variations(slug: str, count: int | None = None, *, kind: str = 'around', seed: int | None = None, preset: str | None = None, params: Mapping[str, Any] | None = None, vary: Mapping[str, Sequence[Any]] | None = None, items: Iterable[Mapping[str, Any]] | None = None, jitter: float | None = None, format: str = 'glb', quality: str = 'preview', wanted: str | None = None, match: str | None = None, role: str | None = None, mass: float | None = None, density: float | None = None) -> list[Instance]`

*method, `generator_jukebox.client`*

Several objects of one type, reproducible from `seed`.

kind="around"         (default) the defaults, or `preset`, each object with every continuous number within
                      ±`jitter` (default 0.08; above 0, at most 0.5: the service refuses 0, which would
                      make n copies: for copies, `[pc.instance(slug, jitter=0)] * n`) of it: colours,
                      options and counts kept. Or `vary` instead:
                      only those keys drawn, {"key": (min, max)} or {"key": [value, ...]}
kind="around-preset"  the same, with `preset` required
kind="random"         every parameter drawn within its limits: valid, not necessarily realistic
kind="seed-only"      same `preset`/`params`, a new seed per object (the generator's own variation)
kind="list"           one object per entry of `items`: [{"preset": ...}, {"params": {...}}, ...]

`wanted`, `match`, `role`, `mass`, `density`: as in `instance()`, for the whole set.

### `Client.set_scene(name: str | None = None, seed: int | None = None) -> None`

*method, `generator_jukebox.client`*

Say which scene the next requests are for (usage statistics only: how objects are used and reused across
scenes): `name` (else the running script, by a hash of its path: no path leaves the machine) and the run's
`seed`. `Scene(client, seed=..., name=...)` calls it; the same script run again with the same seed counts once.

### `Client.download(instance: Instance, directory: str | os.PathLike[str] = 'physicl-assets') -> Path`

*method, `generator_jukebox.client`*

Save `instance`'s file into `directory` and return its path: as `Instance.download()`. A scene script
does not call it: `Scene` downloads what it adds and places.

### `Client.report(scene: str | os.PathLike[str] | None = None, *, rating: str | None = None, note: str | None = None, transcript: str | os.PathLike[str] | None = None) -> dict[str, str]`

*method, `generator_jukebox.client`*

Send a run's report to Physicl as a feedback report: the report page's content (the scene folder's renders,
the agent's sections and scripts, the run's properties), redacted (home paths, emails, tokens), the renders
uploaded, the `.scene.json` attached. The renders and the `.scene.json` go straight from this machine to
Physicl's issue tracker (Linear), where the report is filed. `scene`: the scene folder (default: the working
folder); `rating`: good, usable or poor; `transcript`: the Claude Code session file (default: the newest that
worked there).
Returns {"id"}: the report ID, which Physicl finds the report by. Nothing is sent without this call.

### `Instance`

*class, `generator_jukebox.client`*

One generated object: what it is, how it was made, and where its file is.

### `Instance.download(directory: str | os.PathLike[str] = 'physicl-assets') -> Path`

*method, `generator_jukebox.client`*

Save the file into `directory` (cached by content hash). GLB: the .glb path. USD: the package is
unzipped into its own folder and the path of its root layer is returned.

### `Dimensions`

*class, `generator_jukebox.client`*

Axis-aligned bounding box in metres, registry frame: Y up, front +Z, base on y = 0.

### `ObjectType`

*class, `generator_jukebox.client`*

A generator of the registry, as `Client.objects()` and `Client.families()` list it: `slug` (what `instance()`
and `variations()` take, e.g. "containers/packaging/can"), `title`, `category` (the slug's first part),
`version`, `description`, `tags`, `usage_categories`, `preset_count`, `status` (the registry's review: "ready",
"beta" or "hidden", not reviewed or not for use; None when it has none). Its parameters and presets:
`Client.describe(slug)`.

### `ParametricError`

*class, `generator_jukebox.client`*

An error from the service: `status` is the HTTP status, `issues` the generator's validation issues.

## A scene and its fixed things

`from generator_jukebox.place import Scene, box, tray_boxes`. Registry frame everywhere: Y up, front +Z, metres; an object's origin is at the middle of its base.

### `Scene.__init__(client: 'Client', assets: str | os.PathLike[str] = 'physicl-assets', res: float = 0.004, seed: int = 0, item_parts: int = 32, fixed_parts: int = 512, name: str | None = None, engine: str = 'mujoco')`

*method, `generator_jukebox.place`*

A scene: fixed things (`add`), objects placed on and in them by the helpers, rested, checked and saved.
`client`: where objects come from. `assets`: the folder their files are downloaded into and cached in
(colliders too), shared by every scene run from the same working folder. `seed`: the helpers' own random
choices (where `scatter` puts things, `pour`'s drop, `settle(shake=)`): the same seed gives the same scene.
`res`: the grid the helpers place on, metres.
`engine`: the physics settle() and check() run, "mujoco" (default; pip install 'generator-jukebox[mujoco]')
or "isaac" (PhysX, inside a running Isaac Sim). Checked here, before anything is downloaded or placed: an
engine that cannot run raises an error, there is no fallback to the other one.
`item_parts` / `fixed_parts`: the most colliders a placed item / a fixed holder gets (colliders.py);
about convex items get one hull, hung items and `colliders="fine"` things keep fine pieces. `name`: the scene's
name for usage statistics (else the running script); with `seed`, it tells the service which scene and run
the objects are for, so the same script run again with the same seed counts once.

### `engine_here(headless: bool = True) -> str`

*function, `generator_jukebox.physx_engine`*

The physics engine for a script run here: "isaac" where Isaac Sim is installed, else "mujoco".

`Scene(pc, engine=engine_here())`: with Isaac Sim's python the script runs on PhysX. Isaac Sim is started headless
now (SimulationApp) unless it already runs (Script Editor, a started SimulationApp); call this before anything
imports `omni` (importing generator_jukebox is fine). Elsewhere (no `isaacsim` package) it is "mujoco".
Once Isaac Sim is started here, an uncaught error prints its traceback and ends the process with exit code 1
(Isaac Sim's own shutdown would end it with 0); `sys.exit(code)` keeps its code.

### `Scene.add(instance: 'Instance', position=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, name: str | None = None, static: bool = True, colliders: str = 'auto') -> Body`

*method, `generator_jukebox.place`*

A registry object things go on or in (a container, an appliance, furniture) at a pose. Its colliders
are decided now, and every placing policy places against them. `colliders`: "auto" = "fixed", the holder
shapes (colliders.py), whether it is static or not: what decides them is that things rest on or in it (a tote
filled, then moved, keeps its inside), not whether it moves; "fine" keeps thin features such as a wire rack's
wires; "item" gives it an object's shapes (fewer pieces, for something nothing goes in).

### `Scene.add_box(size, position, name: str = 'table') -> Body`

*method, `generator_jukebox.place`*

A fixed box (a table top, a counter), `position` = its centre.

### `Scene.add_boxes(boxes, position=(0.0, 0.0, 0.0), name: str = 'tray') -> Body`

*method, `generator_jukebox.place`*

A fixed object made of boxes, [(size, centre), ...] in its own frame (see `tray_boxes`): a tray, an
organiser, shelving. Each box is an exact collider in MuJoCo and on the Isaac stage.

### `tray_boxes(size, columns: int = 4, rows: int = 1, wall: float = 0.006, floor: float = 0.004)`

*function, `generator_jukebox.place`*

A tray with `columns` x `rows` compartments, as boxes for `Scene.add_boxes`: size = (x, height, z) outside,
origin at the middle of its underside. A cutlery organiser is a (0.40, 0.05, 0.32) tray with 4 columns.

### `Scene.add_file(path: str | os.PathLike[str], position=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, name: str | None = None, up: str = 'auto', units: str | float = 'auto', static: bool = True) -> Body`

*method, `generator_jukebox.place`*

A fixed thing from the user's own 3D file (not from the registry): GLB/glTF, USD (usd, usda, usdc, usdz),
OBJ, STL or PLY. `up`: "y", "z" or "auto" (USD says; glTF is Y up by its spec; OBJ/STL/PLY taken as Y up
unless given). `units`: "m", "cm", "mm", a scale to metres, or "auto" (USD's metersPerUnit, else metres).
Its origin goes to `position`, turned `yaw_deg` about the vertical. Every placing policy then works on it;
parts keep the file's node names, and `part=box(lo, hi)` selects by region where names don't help.

### `Body`

*class, `generator_jukebox.place`*

Something in the scene: a registry object (its file) or a box, with its pose (4 x 4, registry frame).

### `Body.mesh(part: str | Callable[[str], bool] | None = None, world: bool = True, visual: bool = False)`

*method, `generator_jukebox.place`*

Points and triangles of the body (or of the parts whose node name starts with `part`, for which `part`
returns True, whose indices are in `part`, or inside a `box()` region), in the world frame by default. Its
colliders (the geometry the physics sees) when it has them, so placing agrees with the physics;
`visual=True` gives the visible mesh (hang() reads holes and handles there).

### `box(lo, hi) -> Region`

*function, `generator_jukebox.place`*

A region for `part=`: a body's geometry inside the box from `lo` to `hi` (its own frame, Y up, metres), its
triangles cut at the box's faces.

### `Region`

*class, `generator_jukebox.place`*

A box in a body's own frame (registry convention: Y up, metres): `part=box(lo, hi)` selects the body's
geometry inside it, its triangles cut at the box's faces, so a corner of a floor slab made of two large
triangles is that corner. Picks "the drawer" or "the basin" of a model by where it is, not by its names.

### `Scene.placed() -> list[Body]`

*method, `generator_jukebox.place`*

The movable bodies: every placed item, and the holders freed with `release()`.

## Finding where to place

Read the holder's geometry: its supports, its pockets, a part by name. `part=` on every helper takes a name prefix, a predicate on part names, a list of part indices, or `box(lo, hi)`.

### `Scene.shelves(container: Body, part=None, min_area: float = 0.01) -> list[dict]`

*method, `generator_jukebox.place`*

The horizontal supports inside a container, bottom up: each with its height (world y), its x/z extent and
the clear height above it (to the next level; on the top level, to the holder's lowest geometry over it, all
of its parts, or `inf` where nothing of it is: a counter, a rack's or a fridge's top); lowered, on the scene
map, to a fixed thing of any body over most of the level (a board the script added, a cabinet over a
counter). Found from
the geometry: each level is a connected area of the holder's surfaces with open space over them (a wall, a
rail or a thick board's underside is none; a tilted deck is one level, `y` its low edge and `rise` how much
higher its back is), of at least `min_area`, a 5 cm square fitting in it; areas at one height are one level (the halves of a
shelf a post splits) when they cover a quarter of their outline. Extents are in the holder's frame: the
scene's x/z turned with the holder about its origin, so along its sides however it is turned. A front lip is looked for at the holder's front, its +Z.

### `Scene.compartments(container: Body, part=None, min_area: float = 0.002, min_width: float = 0.02, level: dict | None = None) -> list[dict]`

*method, `generator_jukebox.place`*

The separate pockets of a container (the compartments of a cutlery tray, the cells of a crate, the bins
of a produce table), found from the scene map: areas of floor that walls enclose, its own walls and those of
any fixed thing set in it (an organiser in a drawer). A pocket's floor is one continuous surface, at its own
height: level or sloping (a raked bin), slatted (gaps up to about 1.2 cm are closed), each pocket as deep as
it is. What stands higher than the floor around it (a divider's top, a rim board) is no pocket. Items
already placed are not walls. A pocket is at least `min_area` and holds a `min_width` square (not the strip
between an insert and the walls). Each: id, x/z extent, area, floor height (its median), depth (its lowest
walls over its floor), level (the one it was found on: `fill(region=)` fills it there), sorted left to right then back to front. `fill(region=)` heaps a pocket up to a level
top set from its own floor and walls. Seen from above: a pocket under another level of the holder (a rack's lower
tiers) is found only where nothing covers it, unless `level` (from shelves()) names that level: then the
pockets of that level, under whatever is over it.

### `Scene.tallest(body: Body, prefix: str) -> list[int]`

*method, `generator_jukebox.place`*

Index of the tallest part whose name starts with `prefix` (the lower basket of a dishwasher, say).

## Placing helpers

Each returns a `Report` (`placed`, `skipped`, `notes`). They place against the colliders physics uses, never into a fixed thing or an object already placed (by any helper), and keep clear of anything overhead. Choosing one: docs/helpers.md.

### `Report`

*class, `generator_jukebox.place`*

What a placing helper did, returned by each of them: `policy` (the helper's name), `placed` and `skipped`
(how many items), `notes` (one line per skipped item or remark: why), `seconds` (wall time of the call), `on`
(the holder it placed on or in). `kept`: None until a `check()`, then how many of the `placed` items are still
in the scene (check(remove=True) takes out those that fail). `covered` and `filled` (fill() only): the share of
the container's floor under an item, and of the room up to its top, after the call; a skip with the floor far
from covered means gaps between items, not a full container. `Scene.reports` keeps them all, in order.

### `Scene.fill(container: Body, items: Iterable['Instance'], part=None, max_items: int | None = None, height_limit: float | None = None, turns: int = 4, stop_after_misses: int | None = None, min_support: float = 0.0, region: dict | None = None, rotations: str | None = None, inset: float = 0.0, heap: str | float = 'piled', arrange: str = 'neat', level='all', spread: str = 'area', _left: list | None = None) -> Report`

*method, `generator_jukebox.place`*

Pack items into a container (or one of its parts): each where its middle rests lowest, nearer the wall
among equals; items that don't fit are skipped. `level`: which levels of the holder (from `shelves()`: a shelf,
a tier of a rack, a tilted deck, the top): "all" (the default: its top layer and every level under it with
room, a table's lower shelf, a rack's tiers), "top" (the top layer only), "bottom", a position (0 the lowest,
-1 the top), a level from `shelves()`, a list of either, or a rule on a level (`lambda s: s["y"] < 1.0`). On a
level, items stay under what is over it, held in by its walls and dividers, spanning its gaps (slats, wires),
resting at its own height cell by cell (a tilted deck). On several, `spread` shares the items: "area" (in
proportion to each level's floor, what does not fit one passed on to the next) or "in turn" (the lowest level
first, what does not fit passed up); the report says what went on each. With `part` or `region` the call
is aimed already: its top layer, unless `level` names levels. `height_limit` (world y) replaces the rim, for open
supports such as a pallet. `min_support`: share of each footprint that must rest on something (0.4 for
boxes on a pallet: no box on a corner). `region`: one compartment from `compartments()`, the rest of the
container blocked, heaped up to a level top over the highest point of its own floor (the back of a raked
bin), or its lowest wall where that is higher. `heap` (with `region`) sets that top: "neat" (1 item height
over it), "piled" (1.5), "overpiled" (3), or a number of item heights; ask for more items than it holds and
let `check(remove=True)` take away what does not stay (`height_limit` sets another top). `rotations`: "upside-down" (glasses and cups on a rack), "standing" (long axis up:
cutlery in a basket) or "flat" (shortest axis up, on its largest face: books, flat boxes; with `min_support`
0.4, a flat item that finds no room on the floor rests on the ones there) instead of the packer's own poses.
`inset` (with `height_limit`, an open support such as a wire rack): keep objects that far inside the
support's outline. `arrange`: "neat" (packed as a person packs: each item standing as it was made, a bottle
or a carton upright, another pose only where that one does not fit; with no `height_limit` or `region`, a
tall item may stand out of the top with 60% of it inside, under whatever is overhead) or "heap" (each item in whichever pose rests lowest, inside the rim: a poured
look, a bin to pick from). Items keep clear of the rest of the scene: the
holder's other parts when `part` selects some (a dispenser's magazine over its discharged pallet), every other
fixed thing (a shelf overhead, rollers poking through the floor) and objects other helpers placed, on any
holder (items rest on what stands in the container, stay under what is over it). Several calls fill the same
container further. Where several spots or poses are equally good (which corner or wall first, which way round),
the scene's seed picks one: the same seed, the same arrangement; another seed, another one.

### `Scene.pour(holder: Body, items: Iterable['Instance'], region=None, part=None, drop_height: float = 0.3, spread: float | None = None, batch: int = 1, orientation: str = 'random', tumble: float = 0.0, seconds: float = 3.0, height_limit: float | None = None, timestep: float = 0.002, density: float | None = None, friction: float | None = None, rolling: float | None = None, jostle: float = 1.5, level: dict | None = None) -> Report`

*method, `generator_jukebox.place`*

Pour items onto or into a holder, as a bin of parcels is tipped out or a handful of screws is dropped into a
tote: each item starts at a random orientation `drop_height` above what is already under it, falls, tumbles
and comes to rest against the holder, the other items and anything fixed around (a wall, an upright): a loose
heap made by physics, not by the packer. The physics runs now, on the scene's USD stage (MuJoCo on the
stage's own shapes, masses and materials: the physics settle() and check() use, so a heap at rest here is at
rest there), so the rested poses are the placed poses, and later helpers see the heap. If to_stage() was not
called, the stage is built here with its defaults, as settle() does.

`region` = (xmin, xmax, zmin, zmax) where items start (in the holder's frame; default: the holder's support, or a
container's inside). `spread` (metres): items start around the region's centre within that radius (a tighter
pile) instead of anywhere in it. `batch`: how many fall at once (more is messier). `orientation`: "random"
(any), "upright" (as made, turned about the vertical). `tumble` (rad/s): a spin as they fall. `height_limit`
(world y): no item starts above it (else: under anything overhead, fixed or placed by another helper). An item that comes to rest off the
holder's support (a margin of 5 cm) or below it is taken out and counted as skipped. Items already placed
nearby move if hit (a poured one keeps its new pose as placed; any other keeps its placed pose, so check()
reports it disturbed); one knocked off its holder is named in the notes and in the log, and check() fails it. `jostle` (m/s²): after each batch comes to rest, a short push in four directions (as a pour
shakes the heap) and a rest again, so an item balanced where it would not stay falls before its pose is kept
(0: no jostle). `density`, `friction` and `rolling` do nothing since the stage became the source of physics,
and go in 2.0 (a DeprecationWarning when given): mass by `to_stage(density=)`, friction by the stage's
materials. Always MuJoCo, also with engine "isaac" (PhysX then rests and checks the heap, on the same stage).
`level` (from shelves()): pour onto that level (a shelf under another, a rack's tier), under what is over it.
Needs MuJoCo (pip install 'generator-jukebox[mujoco]', or [isaac] inside Isaac Sim).

### `Scene.scatter(surface: Body, items: Iterable['Instance'], region, gap: float = 0.03, tries: int = 200, part=None, min_tilt: float = 15.0, orientation: str = 'any', level: dict | None = None) -> Report`

*method, `generator_jukebox.place`*

Spread items on a flat surface inside `region` = (xmin, xmax, zmin, zmax) in the holder's frame, random turn about the vertical,
on the holder's top layer or on one `level` from shelves() (a shelf under another, a rack's tier),
at least `gap` apart (footprint to footprint), never on top of each other. Each item rests in one of its
stable poses, drawn by how often a dropped object lands that way: physics decides them (`_stable`), the item
set down alone on a flat floor, kept in a pose it comes to rest in and stays in through a push it would have
to tilt `min_tilt` degrees to resist. `orientation` chooses among those poses by where the item's own up (+y,
as every registry object is made) points, within UPRIGHT degrees: "any" (upright, upside down or on its side,
as physics keeps them: a glass on its rim, a jar on its side), "upright" (a glass with wine in it, a tidy
scene), "upside-down" (glasses drying, a turn-it-over task), "on-side" (a knocked-over can). The surface is
the support's most common height in `region` (a box's floor, not its rim or flap tips). Every item keeps
`gap` from anything standing there and fits under anything above it: fixed things (walls, a shelf overhead)
and every object already placed, whichever helper put it there and on whatever holder.

### `Scene.rows(container: Body, lanes: Sequence[Sequence['Instance']], shelf: dict, gap: float = 0.006, front_margin: float = 0.01, side_margin: float = 0.01) -> Report`

*method, `generator_jukebox.place`*

Front-facing rows on a shelf (see `shelves()`): lane k holds `lanes[k]`, front to back, pushed to the
front edge (+Z); lanes side by side from the left, each as wide as its widest item. Items standing as made
(the registry's packaging stands upright). Each item is checked against the scene's fixed geometry, the
container's and any other fixed body's (lips, rails, housings, a box set on the shelf, up to the shelf above),
and against the objects other helpers placed there: it rests on what is under it, and moves further back where
something stands or juts out over it. On an open top (`clear` inf: a counter, a checkout belt) items may be
any height, under whatever else of the scene is over them. Lanes that don't fit across, items too tall for the clear height or past the back are skipped.
The front is the holder's own +Z (in its frame), however the holder is turned about the vertical.

### `Scene.stack(surface: Body, items: Iterable['Instance'], at, part=None, yaw_deg: float = 0.0, level: dict | None = None) -> Report`

*method, `generator_jukebox.place`*

One item on top of the other at `at` = (x, z) in the holder's frame, on the holder's top layer or on one `level` from shelves():
each comes to rest on what is already there, so plates
stack and bowls nest by their own shapes. `yaw_deg` turns the items about the vertical from as made, in the
holder's frame (the holder's turn added), the same way as `add(yaw_deg=)`: a single item with `at` and `yaw_deg` is how a script sets one object at an
exact spot and direction (a fork beside a plate, its handle towards the seat). The footprint of the turned
item is centred on `at`. Each item rests on what the scene's map has under it there (the surface, objects
already placed by any helper, other fixed things); one that something overhead would hold down is skipped.

### `Scene.palletize(pallet: Body, boxes: Iterable['Instance'], height_limit: float = 1.2, gap: float = 0.002, tolerance: float = 0.15) -> Report`

*method, `generator_jukebox.place`*

Build boxes up in flat layers on a pallet, as a palletizing robot does: biggest first; each layer made of
boxes of about the same height (within `tolerance`), packed as rectangles on the deck's footprint (found from
the pallet's geometry), each turned 0 or 90 degrees and aligned with the pallet's edges (each layer the
arrangement that holds the most: mixed turns, or all turned the same way); the next layer on
top, until `height_limit` above the deck. A box in an upper layer needs 70% of its footprint on boxes of the
layer below. Anything over the pallet (fixed, or objects other helpers put there) must clear the boxes. Boxes that fit nowhere are skipped (the next
pallet's).

### `Scene.slots(rack: Body, items: Iterable['Instance'], part=None) -> Report`

*method, `generator_jukebox.place`*

Upright items (plates) in the gaps between the tines of a wire rack, found from the rack's geometry:
a plate dropped between two rows of tines comes down to the floor wires; on a tine it stays high. The
rack's heightmap (highest wire per column) gives where each plate would rest; a gap is a run where it
reaches the floor, with tines on at least one side. A slot something is already in (a plate of an earlier
call, an object another helper put there, a fixed thing) is skipped. The rack may be turned any way about the vertical.

### `Scene.hang(board: Body, items: Iterable['Instance'], part=None, style: str = 'tidy', spacing: float = 0.02) -> Report`

*method, `generator_jukebox.place`*

Hang items on a vertical board (a pegboard, a workbench back wall, a plain wall), each resting on hooks under
gravity, from geometry alone. The board's face is its largest vertical flat area facing the open side (the
board's own front, +Z, among equals); `part` (indices or `box(lo, hi)`) narrows the search. Holes in the face (a
pegboard) are found and hooks go into them; a face without holes takes hooks anywhere. Each item hangs flat
against the face, long side vertical, from what its outline offers: a through-hole near one end (one hook
through it), a gap open at the bottom (one hook in its top, between plier handles), or a narrowing under a
wider part (two hooks under the wider part, a hammer's head). Items with none of these are skipped, with the
reason in the report's notes. `style`: "tidy" (rows from the top left) or "loose" (random places). Hooks
are added as one fixed body of square 3 mm pegs with a tip turned up. Items start 2 mm above their hooks;
`settle()` lets them drop onto them, and `hang_check()` tells which ones stayed.

## The stage, physics and checks

Order: `settle()` -> `check(remove=True)` (and `hang_check()` after `hang`) -> `save()`; the stage is built by the first of them (`to_stage()` puts the scene on a stage of your own). For holders a robot will move (a cup to pick up, a tote to carry): `release(holders)` after placing, then `settle()` and `check()` again with them free.

### `Scene.to_stage(stage, root: str = '/World/Setup', position=(0.0, 0.0, 0.0), density: float = 900.0, physics: bool = True, colliders: str = 'parts', piece: float = 0.008, hollow_piece: float = 0.02, fine: Iterable[Body] = (), timestep: float = 0.002, instanceable: bool = True) -> dict[str, list[str]]`

*method, `generator_jukebox.place`*

Put the scene on a USD stage (Isaac Sim's, or a usd-core stage), Z up: every object is a reference to its
USD file from the service (the same object as the GLB the policies placed: same parameters and seed), at its
settled pose, under `root` moved to `position`. With `physics`, placed objects are rigid bodies and fixed
things are static (their rigid body switched off), on a static ground at z = 0.

`colliders` = "parts" (default): every object's colliders, decided when it entered the scene (see
colliders.py: the shapes the helpers placed it against), written into the stage as explicit convex meshes of
at most 64 vertices. Isaac (PhysX) and MuJoCo (usd_physics.mujoco_from_stage) then simulate exactly those
shapes. `piece` and `hollow_piece` are no longer used (the budgets are `Scene(item_parts=, fixed_parts=)`);
`fine` still works but warns: pass `colliders="fine"` to `add()` so placing uses the same shapes.
"approximations": the previous behaviour (PhysX's own convex hull or decomposition, triangle meshes for
fixed things), which MuJoCo cannot reproduce. With "parts", PhysX also gets MuJoCo's conditions: the time step
settle() rests with (`timestep`), explicit contact offsets, more solver iterations, GPU buffers sized for the
parts. Returns the prim paths, {"fixed": [...], "placed": [...]}.

`instanceable` (with physics and colliders="parts"): identical objects (same file, same colliders, both
fixed or both placed; objects that appear once are written as before) share one prototype under `<root>/Prototypes` (a class prim: neither drawn nor
simulated), holding the object's meshes and colliders; each copy is an instanceable prim referencing it,
with its own pose, rigid body and mass on that prim. Isaac then loads the geometry once per prototype instead of
once per copy (1000 identical screws: one prototype). False: every object carries its own copy, as before.

### `Scene.settle(seconds: float = 2.0, timestep: float = 0.002, piece: float | None = None, density: float | None = None, friction: float | None = None, fine: Iterable[Body] | None = None, hollow_piece: float | None = None, rolling: float | None = None, shake: float = 0.0, engine: str | None = None, _pulls=None, _hold=()) -> dict`

*method, `generator_jukebox.place`*

Drop the placed objects under gravity until they rest, against the fixed things' colliders and a
floor at y = 0, for `seconds`.
`shake` (m/s², 0 = none): after the drop, the fixed things take a trip (a drive robot carrying a pod, a cart, a
conveyor): three legs on a grid, each starting at `shake`, braking harder, bumping on the way and turning,
then everything rests for `seconds`. In the fixed things' frame a trip is a pull that changes over time, so it
is applied as gravity tilting and jolting; items slide, lean and tip as they would on the trip. The trip
comes from the scene's seed. Updates each placed body's pose; returns how far they moved.

`piece`, `density`, `friction`, `fine`, `hollow_piece` and `rolling` do nothing since the stage became the
source of physics, and go in 2.0 (a DeprecationWarning when given): shapes are set by `add(colliders=)` and
`Scene(item_parts=, fixed_parts=)`, mass by `to_stage(density=)`, friction by the stage's materials.

The scene is rested on its USD stage (the stage is the source of physics): if to_stage() was not called, it is
built here with its defaults (Isaac Sim's open stage with engine "isaac", a stage in memory otherwise).
`engine`: the scene's (Scene(engine=)) unless given ("mujoco" or "isaac"). PhysX steps the stage itself at its
authored rate (to_stage's `timestep`); `timestep` here is MuJoCo's. The result says which engine ran
("engine"). With MuJoCo it also says whether things came to rest ("still_moving": how many objects are faster
than 5 cm/s at the end, "max_speed") and what the simulation itself reported ("sim_warnings": an unstable
state, a full contact buffer), each with a WARNING in the log.

### `Scene.check(push: float = 1.5, max_overlap: float = 0.003, max_drop: float = 0.05, max_move: float = 0.08, max_turn: float = 30.0, probe_move: float = 0.02, probe_turn: float = 10.0, remove: bool = False, engine: str | None = None, explain: bool | None = None, rest: float = 2.0) -> dict`

*method, `generator_jukebox.place`*

After `settle()`: every placed item tested, whatever policy placed it. An item fails when it still
overlaps something by more than `max_overlap` m; when it fell (`max_drop` m below where it was placed) or,
except hung items which swing on their hooks, moved more than `max_move` m while settling, or, for arranged
items (rows, shelves, stacks, pallet layers), turned more than `max_turn` degrees (loose items, filled or
scattered, may turn as they settle); when it left the thing it was placed on or in (its centre no longer over
it); and when the simulation became unstable (nothing was tested). An item `fill()` placed is judged by its
bin (the container, part or compartment of that call): still inside it, it passes however far it sank into
the pile or rolled; in another bin or under its own, it fails ("left the bin it was placed in"). For a round object (a screw, a bolt, a can:
round about one of its axes) rolling about that axis does not count as turning, only the tilt of the axis.

Then the scene is bumped (a short push of `push` m/s² in four directions) and rests again, and it is KEPT as
the bump leaves it: the saved scene is one a bump has already shaken down, so a bump in the simulation moves
nothing. A loose item that shifts or turns in its pile is fine; an item the bump tips over, drops or takes out
of its holder fails ("after a bump: ..."). Round loose items (filled, scattered or poured: an egg, an apple, a
can on its side) are held through the bump, gravity only: any push rolls a ball, which says nothing of a
starting scene. A second bump then only verifies: an item it still moves more than
`probe_move` m or `probe_turn` degrees is reported in "unsettled" (not failed, not removed), and that bump is
undone. Each bump ends with `rest` seconds of rest (the scene is kept only at rest). `remove=True` takes the
failing items out of the scene, then rests it again (`rest` s) so nothing is left leaning on a removed item (what that rest makes fail is taken out too, and the scene rests again). `engine` as in `settle()`. `explain`: when the bump makes items fail, it is run
again one push at a time to say which way each is thrown (four more short simulations; they change no
result). By default only in scenes of up to
EXPLAIN_UP_TO (300) placed objects, where they take seconds; True or False decides. Returns {"ok": bool, "passed": [...], "failed": {name: reason}, "holders": {...},
"unsettled": {name: what the second bump did}, "calls": {...}}.
"calls" names each helper call that lost items here, as "<helper> #<n> on <holder>" (n: its place in
`Scene.reports`, from 1): {"kept", "of", "removed": {cause: count}}; that call's report gets `kept`. A call
that keeps few of what it placed (eggs off a shallow tray, cartons out of a door bin) is a fault in how it was
used, not a detail: fix the call.

Holders freed with `release()` are tested as well, from where they were released: one fails when it fell,
slid more than `max_move` m or tipped more than `max_turn` degrees, the bump included; the items placed in it
fail when they left it. "holders" gives each released holder's result: {"ok", "moved_cm", "turned_deg",
"kept", "of", "why"}. A failing holder is reported, never removed (its items would be left in the air).

### `Scene.hang_check(max_drop: float = 0.05, max_turn: float = 45.0) -> dict`

*method, `generator_jukebox.place`*

After `settle()`: which hung items stayed on their hooks. An item swinging on its hooks (a hammer tilting
towards its claw) is fine; one that dropped more than `max_drop` metres or turned more than `max_turn`
degrees fell off. Returns {"held": [...], "failed": {name: reason}}.

### `Scene.release(holders: Iterable[Body]) -> list[Body]`

*method, `generator_jukebox.place`*

Holders the helpers placed against (a cup filled with letters, a tote, a tray) become movable from now on:
in the saved scene a robot can push, lift and carry them, and `settle()` and `check()` run with them free.
The helpers need still holders, so call it after placing; then `settle()` and `check()` again: `check()` also
tests every released holder (it must not fall, slide or tip over, and the items placed in it must stay in it).

A released holder keeps the colliders it was placed against and, like a placed item, the mass its USD
file gives it (the registry computes one per object: a mug 0.2-0.4 kg, a tote 2-3 kg, a pallet 33 kg), or the
one given when it was requested (`pc.instance(mass=, density=)`). After `to_stage()` the stage is changed at once (its rigid body switched on, with the PhysX settings
of every movable body); before it, `to_stage()` writes it that way, under `<root>/Released`. Registry objects
only: a box (`add_box`) or a user's file stays fixed (ValueError). Returns the released holders.

## Output

`save()` is always the last step.

### `Scene.export_glb(path: str | os.PathLike[str], hide: Callable[[Body, str], bool] | None = None) -> Path`

*method, `generator_jukebox.place`*

The whole scene as one GLB (materials kept), for viewing or rendering. `hide(body, node)` leaves parts out.

### `Scene.to_app(folder: str | os.PathLike[str], name: str | None = None, source: str = '') -> dict[str, Any]`

*method, `generator_jukebox.place`*

Save the scene as a folder the parametric app (mini-scenes) imports:

    <folder>/<name>_Scene/scene.json       File > Import JSON...: one entry per object, by registry generator
                                           id, with its parameters and pose in the app's frame (Y up, metres,
                                           rotation as Euler XYZ in radians); fixed things are marked fixed
    <folder>/<name>_Scene/manifest.json    what the folder holds, where it came from, what was left out
    <folder>/<name>_Scene/usd/<name>.usda  the Isaac stage of to_stage (Z up, physics)
    <folder>/assets/<hash>/...             the USD files the stage references, copied; references relative

so the folder can be moved or shared. Boxes (hang's hooks, add_box) have no generator in the app: they stay on
the stage and are left out of scene.json (listed in the manifest). `source` is a free note for the manifest
(for example the script and seed). Returns the paths written and what was left out.

### `Scene.save(path: str | os.PathLike[str], self_contained: bool = False) -> dict[str, Any]`

*method, `generator_jukebox.place`*

The jukebox's last step: write the scene's USD stage (built by to_stage(), rested by settle() and
check()) to `path`, inside Isaac Sim or not. This file is the scene to use afterwards (Isaac Sim, Isaac Lab).
The format follows the extension: .usda text, .usdc or .usd binary (smaller, faster to write and load).
The objects are references to the service's USD files in the assets folder. By default by absolute path:
the file works on this machine. `self_contained=True` copies those files into an `assets/` folder next to
`path` (shared by the scenes saved in the same folder) and makes the references relative: the folder can be
moved or uploaded as is (another machine, S3, Isaac Lab). A stage with no default prim gets the scene's top
prim (/World), so the file can itself be referenced. If to_stage() was not called, the stage is built here
with its defaults. Next to the USD, `<name>.scene.json` is the same scene for the parametric app (mini-scenes:
File > Import JSON...): one entry per object by registry generator, with its parameters and pose, and only the
fields the app reads. Returns {"path", "scene_json", "left_out", "bytes", "seconds"} (and "assets", the folders
copied, when self-contained); "left_out" lists what the app cannot show (boxes, your own files), with why.

## A run's report

`python -m generator_jukebox.report build` from the scene's folder (the same function from Python), at the end of a run: the report built from the folder and the agent's Claude Code session; nothing is sent.

### `build(scene: str | os.PathLike[str] | None = None, transcript: str | os.PathLike[str] | None = None, rating: str | None = None, note: str | None = None) -> Path`

*function, `generator_jukebox.report`*

Write the run's report, `report/index.html` (one self-contained page, images embedded) and
`report/feedback.md`, redacted, from the scene folder `scene` (default: the working folder) and `transcript`
(the Claude Code session file; default: the newest session that names the folder). From the session: the
request, what the user said, the agent's sections (Brief, Selection, Helpers, Critique, Gaps, Obstacles), each
round (the renders looked at, the critique, the script then and its changes, the placing), the failed calls, the
docs read, time and cost. From the folder: the final renders, script, `.scene.json`, seeds and log. The user's
verdict: `rating` ("good", "usable" or "poor") and `note`, kept in `report/run.json` for later builds. Returns
the page's path.

## Opening a saved scene in Isaac Sim

`python -m generator_jukebox.isaac scene.usda [--headless] [--cpu] [--seconds S] [--max-drift M]` opens a saved stage in Isaac Sim, steps it and reports how far each object drifted; the same from Python:

### `load(scene: str | os.PathLike[str], seconds: float = 3.0, headless: bool = False, cpu: bool = False, max_drift: float | None = None) -> dict`

*function, `generator_jukebox.isaac`*

The loader as a function (see USAGE): open `scene` in Isaac Sim, step its physics `seconds`, report drift.
Starts Isaac Sim (SimulationApp) itself, so it must run with Isaac Sim's python, before any omni import.
The report has "ok": False when the scene has no rigid body PhysX can read, or, with `max_drift` (metres), when
a body moves further than that. An error after Isaac Sim started ends the process at once with exit code 1,
without going through Isaac Sim's own shutdown (which can end the process with its own exit code).

## Lower level (rarely needed in a scene script)

Used by `Scene`; useful to inspect a stage or a collider.

### `mujoco_from_stage(stage, root: str = '/World/Setup', timestep: float = 0.002, iterations: int = 40, margin: float = 0.0005, solref: str = '0.004 1') -> tuple[str, list[str], dict]`

*function, `generator_jukebox.usd_physics`*

MJCF for the physics described in the stage under `root`: dynamic rigid bodies (RigidBodyAPI, enabled, not
kinematic) as free bodies, every enabled collider elsewhere as static geometry, colliders as MuJoCo geoms (Cube
-> box, Sphere -> sphere, Mesh "convexHull" -> mesh), mass and centre of mass from MassAPI (inertia from the
colliders, scaled to the mass, as PhysX does), friction from the bound physics material (the lower of static
and dynamic), gravity from the physics scene. Contacts use sliding friction only (condim 3): PhysX has no rolling
or torsional friction. Returns (xml, body prim paths in body order b0, b1, ..., report).

### `compute(parts: Sequence[tuple[str, Any, Any]], role: str, budget: int | None = None) -> list[tuple[int, Any, Any]]`

*function, `generator_jukebox.colliders`*

The colliders of an object from its parts [(name, points, triangles)] in its own frame:
[(part index or -1, vertices, triangles)], each shape convex with at most 64 vertices (-1: one hull of a whole
object made of several parts).

### `load_user_file(path: Path, up: str = 'auto', units: str | float = 'auto')`

*function, `generator_jukebox.place`*

Meshes of a user's 3D file as [(name, points, triangles)] in the registry frame (Y up, metres), and what was
assumed: {"format", "up", "scale"}.

### `load_parts(path: Path)`

*function, `generator_jukebox.place`*

Every mesh node of a GLB file with its name, in the file's frame (registry frame for the service's files).

## Deprecated (removed in 2.0)

The single-container path from before `Scene`, kept for existing scripts: each call warns (`DeprecationWarning`). New scripts use `Scene` and its helpers.

### `Client.fill(container: str, contents: str, *, max_items: int = 30, container_preset: str | None = None, container_params: Mapping[str, Any] | None = None, container_seed: int | None = None, kind: str = 'around', seed: int | None = None, preset: str | None = None, params: Mapping[str, Any] | None = None, vary: Mapping[str, Sequence[Any]] | None = None, items: Iterable[Mapping[str, Any]] | None = None, jitter: float | None = None, distinct: int | None = None, resolution: float | None = None, turns: int | None = None, format: str = 'glb', quality: str = 'preview', directory: str | os.PathLike[str] = 'physicl-assets') -> Fill`

*method, `generator_jukebox.client`*

Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

A container filled with variations of `contents`, packed on this machine: the service makes the container
and the objects, then each object is packed where its middle rests lowest (long ones may lean or stand),
until `max_items` (at most 500) or the container is full. The container must open upwards. The poses are
packed, not settled: `physics.settle(fill)` drops them under gravity. The variation arguments are those of
`variations()`; `distinct` makes only that many different objects and repeats them; `resolution` is the
packing grid (metres, default 4 mm), `turns` the turns about the vertical tried (default 4). Files are
downloaded into `directory`. Needs numpy (the `mujoco` extra).

### `Fill`

*class, `generator_jukebox.client`*

A container and the objects packed into it (on the client, see `pack`).

### `Placement`

*class, `generator_jukebox.client`*

One object of a fill, at rest: its origin's position (metres) and rotation (quaternion x, y, z, w), in the
registry frame (Y up, front +Z) relative to the container's origin. `moved`: how far `physics.settle` moved it from
where it was packed (metres; 0 before settling).

### `settle(fill: Fill, directory: str | os.PathLike[str] = 'physicl-assets', *, seconds: float = 4.0, friction: float = 0.6, density: float = 900.0, piece: float = 0.025, thickness: float = 0.004, timestep: float = 0.002, max_hull: int = 48) -> Fill`

*function, `generator_jukebox.physics`*

Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

Drop `fill`'s objects into its container under gravity until they rest (or `seconds` of simulated time) and
return the same Fill with their resting poses; `moved` says how far each one went. Objects that end outside the
container are left out, and `stats["settle"]` reports the run. Needs USD instances (`format="usd"`). Each object's
hull keeps at most `max_hull` vertices; "still" means no object moves faster than 5 mm/s for a quarter second.

### `add_fill(stage, fill: Fill, path: str, *, position: tuple[float, float, float] = (0.0, 0.0, 0.0), yaw_deg: float = 0.0, directory: str | os.PathLike[str] = 'physicl-assets') -> list[str]`

*function, `generator_jukebox.isaac`*

Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

Put a filled container (from `Client.fill`) on a Z-up stage: the container at `position` (where its origin
goes, metres) turned by `yaw_deg` about Z, and each object at its resting pose inside, under `path`/Contents.
Returns the prim paths of the contents.

### `add_to_stage(stage, instances: Sequence[Instance], *, directory: str | os.PathLike[str] = 'physicl-assets', root: str = '/World/Objects', origin: tuple[float, float, float] = (0.0, 0.0, 0.0), gap: float = 0.02, per_row: int | None = None, units: str = 'stage') -> list[str]`

*function, `generator_jukebox.isaac`*

Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

Reference each instance's USD into `root` and lay them out on a grid on the ground, using their dimensions.

Objects are Y up in the registry; the grid follows the stage's up axis (Isaac Sim stages are usually Z up).
`units="stage"` scales metres to the stage's metersPerUnit. Returns the prim paths.
