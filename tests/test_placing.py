import math
"""Placing helpers on made-up geometry: no service, no download. A holder is a GLB written here (named parts, holder
collision shapes as for a registry object); items are small GLBs served by a stand-in for an Instance (fakes.py)."""
import numpy as np
import pytest

from generator_jukebox.place import tray_boxes
from fakes import Item as _Item, balls as _balls, drawer as _drawer, glb as _glb


def test_fill_one_part_puts_items_only_in_that_part(scene, tmp_path):
    """Two drawers side by side in one holder (as a fridge's crisper drawers): filling one drawer by part puts the
    items in that drawer, and filling the other next puts them in the other, as many each time."""
    parts = {**_drawer("drawer_a", -0.20), **_drawer("drawer_b", 0.20)}
    holder = scene.add_file(_glb(tmp_path / "two_drawers.glb", parts), name="drawers")
    ra = scene.fill(holder, _balls(tmp_path, 12), part="drawer_a")
    in_a = [b for b in scene.placed()]
    rb = scene.fill(holder, _balls(tmp_path, 12), part="drawer_b")
    in_b = [b for b in scene.placed() if b not in in_a]
    assert ra.placed == 12 and rb.placed == 12, (ra, rb)
    for bodies, (lo, hi) in ((in_a, (-0.35, -0.05)), (in_b, (0.05, 0.35))):
        xs = np.array([b.pose[0, 3] for b in bodies])
        assert np.all((xs > lo) & (xs < hi)), xs



def test_fill_by_throwaway_lambdas_gives_each_part_its_own_grid(scene, tmp_path):
    """The fridge's crisper drawers, filled in a loop with a new lambda for each (part=lambda n, d=d: ...): each
    drawer gets its own grid. A lambda is freed after its call and the next one often gets the same id(); a cache
    keyed on it handed the second drawer the first drawer's grid, already filled (2 items instead of 21)."""
    from generator_jukebox.place import _part_key

    parts = {**_drawer("drawer_a", -0.20), **_drawer("drawer_b", 0.20)}
    holder = scene.add_file(_glb(tmp_path / "two_drawers.glb", parts), name="drawers")
    # the key is what is selected, not the function: two lambdas selecting the same parts share it, others don't
    assert _part_key(holder, lambda n: n.startswith("drawer_a")) == _part_key(holder, lambda n: "drawer_a" in n)
    assert _part_key(holder, lambda n: n.startswith("drawer_a")) != _part_key(holder, lambda n: n.startswith("drawer_b"))
    # The freed lambda and its successor share an id() only when memory happens to be reused; one function object
    # whose selection changes between the calls reproduces that every time.
    which = {"d": None}
    select = lambda n: n.startswith(which["d"])                       # noqa: E731 - the selector under test
    reports, before = [], []
    for d, (lo, hi) in (("drawer_a", (-0.35, -0.05)), ("drawer_b", (0.05, 0.35))):
        which["d"] = d
        reports.append(scene.fill(holder, _balls(tmp_path, 12), part=select))
        new = [b for b in scene.placed() if b not in before]
        before += new
        xs = np.array([b.pose[0, 3] for b in new])
        assert len(new) == 12 and np.all((xs > lo) & (xs < hi)), (d, reports[-1], xs)

def test_fill_keeps_clear_of_another_fixed_thing_coming_up_through_the_floor(scene, tmp_path):
    """A tote standing on a station whose pins poke 8 mm up through the tote's floor (a pick station's rollers under
    a tote): no item is placed into a pin."""
    tote = _drawer("tote", 0.0, w=0.24, d=0.24, h=0.10)
    holder = scene.add_file(_glb(tmp_path / "tote.glb", tote), name="tote")
    pins = {f"pin_{i}_{j}": ((0.012, 0.03, 0.012), (x, 0.008 + 0.008 - 0.015, z))      # top 8 mm above the floor
            for i, x in enumerate(np.linspace(-0.09, 0.09, 4)) for j, z in enumerate(np.linspace(-0.09, 0.09, 4))}
    scene.add_file(_glb(tmp_path / "station.glb", pins), name="station")
    r = scene.fill(holder, _balls(tmp_path, 20, r=0.015), part="tote")
    assert r.placed > 0, r
    tops = {n: (np.array(c) - np.array(s) / 2, np.array(c) + np.array(s) / 2) for n, (s, c) in pins.items()}
    for b in scene.placed():
        c, rad = b.pose[:3, 3] + [0, 0.015, 0], 0.015                  # the ball's centre (made with its base at 0)
        for lo, hi in tops.values():
            gap = np.linalg.norm(c - np.clip(c, lo, hi))
            assert gap > rad - 0.002, f"{b.name} {1000 * (rad - gap):.1f} mm into a pin"


def test_fill_rests_on_or_keeps_off_an_object_another_helper_put_in_the_container(scene, tmp_path):
    """A tote with a block in one corner that the script put there, not on the tote (as another helper would on
    another holder): fill() packs cubes around it or on it, never into it. The scene's map has every placed object."""
    holder = scene.add_file(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0, w=0.24, d=0.24, h=0.10)), name="tote")
    scene.add_file(_glb(tmp_path / "block.glb", {"block": ((0.1, 0.05, 0.1), (0, 0.025, 0))}), (-0.065, 0.008, -0.065),
                   name="block", static=False)
    cube = _glb(tmp_path / "cube.glb", {"cube": ((0.04, 0.04, 0.04), (0, 0.02, 0))})
    r = scene.fill(holder, [_Item(cube, "test/cube") for _ in range(30)], part="tote")
    assert r.placed >= 10, r
    blo, bhi = np.array([-0.115, 0.008, -0.115]), np.array([-0.015, 0.058, -0.015])
    for b in scene.placed():
        if b.name.startswith("cube"):
            lo, hi = _world_box(b)
            depth = np.minimum(hi, bhi) - np.maximum(lo, blo)
            assert depth.min() < 0.002, f"{b.name} {1000 * depth.min():.1f} mm into the block"


def test_rows_slab_samples_only_the_shelf_slice(scene, tmp_path):
    """rows()' height map of one shelf in a tall cabinet: from the cabinet's surface in the shelf's slice only (the
    side walls are two big triangles each, 2 m tall), the same as sampling everything, in bounded memory."""
    import tracemalloc

    from generator_jukebox import pack

    scene.res = 0.002
    w, d, t = 0.6, 0.4, 0.01
    cab = {"side_l": ((t, 2.0, d), (-w / 2 - t / 2, 1.0, 0)), "side_r": ((t, 2.0, d), (w / 2 + t / 2, 1.0, 0)),
           "back": ((w, 2.0, t), (0, 1.0, -d / 2 - t / 2)), "shelf": ((w, t, d), (0, 1.0, 0)),
           "top": ((w, t, d), (0, 1.6, 0)), "lip": ((w, 0.03, t), (0, 1.0 + 0.015, d / 2 - t / 2))}
    holder = scene.add_file(_glb(tmp_path / "cabinet.glb", cab), name="cabinet")
    shelf = [s for s in scene.shelves(holder) if abs(s["y"] - (1.0 + t / 2)) < 0.01][0]
    tracemalloc.start()
    g = scene._slab(holder, shelf)
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    S = pack.surface_samples(*holder.mesh(), scene.res)
    y0, y1 = shelf["y"] - 0.006, shelf["y"] + min(0.04, shelf["clear"] - 0.01)
    o = pack.rasterize(S[(S[:, 1] > y0) & (S[:, 1] < y1)], scene.res)
    assert (o.nx, o.nz) == (g.nx, g.nz)
    same = np.isfinite(o.top) == np.isfinite(g.top)
    both = np.isfinite(o.top) & np.isfinite(g.top)
    assert same.mean() > 0.995 and np.percentile(np.abs(o.top[both] - g.top[both]), 99) < 0.001
    assert peak < 600, f"{peak:.0f} MB"                          # sampling the whole cabinet: 2.4 GB


def test_scatter_again_keeps_off_what_is_already_there(scene, tmp_path):
    """A second scatter() on a surface: nothing lands on the first call's items, and its gap to them holds."""
    table = scene.add_box((1.0, 0.04, 1.0), (0.0, -0.02, 0.0))        # top at y = 0
    big = _Item(_glb(tmp_path / "big.glb", {"big": ((0.10, 0.10, 0.10), (0, 0.05, 0))}), "test/big")
    cube = _glb(tmp_path / "cube.glb", {"cube": ((0.04, 0.04, 0.04), (0, 0.02, 0))})
    region, gap = (-0.3, 0.3, -0.3, 0.3), 0.03
    first = scene.scatter(table, [big] * 3, region, gap=gap)
    second = scene.scatter(table, [_Item(cube, "test/cube") for _ in range(25)], region, gap=gap)
    assert first.placed == 3 and second.placed >= 10, (first, second)
    bodies = scene.placed()
    lows = np.array([(b.pose[:3, :3] @ b.parts[0][1].T).T[:, 1].min() + b.pose[1, 3] for b in bodies])
    assert np.all(np.abs(lows) < 0.003), lows                          # every item on the table, none on another
    from scipy.spatial import cKDTree

    from generator_jukebox import pack

    prints = []                                                        # each footprint, as points 2 mm apart
    for b in bodies:
        p = pack.surface_samples(b.parts[0][1], b.parts[0][2], 0.002)
        prints.append(((b.pose[:3, :3] @ p.T).T + b.pose[:3, 3])[:, [0, 2]])
    for a in range(len(prints)):
        tree = cKDTree(prints[a])
        for c in range(a + 1, len(prints)):
            apart = tree.query(prints[c])[0].min()
            assert apart > gap - 2 * scene.res, (bodies[a].name, bodies[c].name, apart)


def test_same_name_twice_gets_a_suffix_and_reaches_the_stage(scene, tmp_path):
    """Two holders added under one name (a tote in a loop, two add_box()): the second is renamed, and the stage
    takes both."""
    from pxr import Usd, UsdGeom

    a, b = scene.add_box((0.4, 0.04, 0.4), (0.0, -0.02, 0.0)), scene.add_box((0.4, 0.04, 0.4), (1.0, -0.02, 0.0))
    tote = _glb(tmp_path / "tote.glb", _drawer("tote", 0.0))
    c, d = scene.add_file(tote, position=(0, 0, 0)), scene.add_file(tote, position=(1, 0, 0))
    assert [x.name for x in (a, b, c, d)] == ["table", "table_2", "tote", "tote_2"]
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    out = scene.to_stage(stage)
    assert len(set(out["fixed"])) == 4


def test_rows_slab_cache_tells_supports_at_one_height_apart(scene, tmp_path):
    """Two supports at the same height with different room above them: each gets its own ceiling."""
    cab = {"shelf": ((0.6, 0.01, 0.4), (0, 1.0, 0)), "top": ((0.6, 0.01, 0.4), (0, 1.6, 0))}
    holder = scene.add_file(_glb(tmp_path / "cab.glb", cab), name="cab")
    low, high = dict(y=1.005, clear=0.10), dict(y=1.005, clear=0.50)
    assert scene._slab(holder, low).rim == pytest.approx(1.105)
    assert scene._slab(holder, high).rim == pytest.approx(1.505)


def test_settle_counts_every_start_overlap(scene, tmp_path):
    """Twelve blocks each sunk 6 mm into a table: the settle report counts all twelve start overlaps (its list keeps
    the deepest 8), and check() sees every pair, not only the listed ones."""
    scene.add_box((1.0, 0.04, 0.6), (0.0, -0.02, 0.0))               # a table top, its top at y = 0
    block = _glb(tmp_path / "block.glb", {"block": ((0.04, 0.04, 0.04), (0, 0.02, 0))})
    for k in range(12):
        scene.add_file(block, position=(-0.4 + 0.07 * k, -0.006, 0.0), name=f"block_{k}", static=False)
    out = scene.settle(seconds=0.2)
    assert out["objects"] == 12 and out["overlap_count"] >= 12, out
    assert len(out["start_overlaps"]) == 8
    assert sum("block_" in n for n in scene._all_overlaps) >= 12


def test_user_file_holder_stays_hollow_in_the_settle(scene, tmp_path):
    """A user's open bin, filled and settled: physics sees the bin's own shapes (hollow, the ones the items were
    placed against), so the items rest on its floor, inside it."""
    bin_ = scene.add_file(_glb(tmp_path / "bin.glb", _drawer("bin", 0.0)), name="bin")
    r = scene.fill(bin_, _balls(tmp_path, 8))
    out = scene.settle(seconds=0.5)
    assert r.placed == 8 and out["objects"] == 8 and out["not_reproducible"] == 0, (r, out)
    for b in scene.placed():
        x, y, z = b.pose[:3, 3]
        assert abs(x) < 0.15 and abs(z) < 0.15 and 0.005 < y < 0.12, (b.name, x, y, z)
    assert out["max_moved"] < 0.03, out


def test_items_placed_after_a_settle_are_simulated_and_saved(scene, tmp_path):
    """fill, settle, fill again, settle, save: the later items are on the stage too, simulated and in the file."""
    from pxr import Usd

    bin_ = scene.add_file(_glb(tmp_path / "bin.glb", _drawer("bin", 0.0)), name="bin")
    scene.fill(bin_, _balls(tmp_path, 4))
    assert scene.settle(seconds=0.3)["objects"] == 4
    scene.fill(bin_, _balls(tmp_path, 3))
    assert scene.settle(seconds=0.3)["objects"] == 7
    saved = scene.save(tmp_path / "out" / "scene.usda")
    stage = Usd.Stage.Open(str(saved["path"]))
    placed = stage.GetPrimAtPath("/World/Setup/Placed").GetChildren()
    assert len(placed) == 7 == len(scene.placed())


def test_bad_input_is_refused_with_the_helper_and_holder_named(scene, tmp_path):
    table = scene.add_box((1.0, 0.04, 1.0), (0.0, -0.02, 0.0))
    cab = scene.add_file(_glb(tmp_path / "cab.glb", {"shelf": ((0.6, 0.01, 0.4), (0, 1.0, 0))}), name="cab")
    with pytest.raises(ValueError, match="rows: cab has no surface at y 0.500"):
        scene.rows(cab, [_balls(tmp_path, 2)], dict(y=0.5, clear=0.3, x=(-0.3, 0.3), z=(-0.2, 0.2)))
    with pytest.raises(ValueError, match="scatter: region must be"):
        scene.scatter(table, _balls(tmp_path, 1), (0.3, -0.3, -0.3, 0.3))
    with pytest.raises(ValueError, match="fill: region= must come from compartments"):
        scene.fill(cab, _balls(tmp_path, 1), region={"id": 1})


def _world_box(b):
    p = np.concatenate([(b.pose[:3, :3] @ q.T).T + b.pose[:3, 3] for _, q, _ in b.parts])
    return p.min(0), p.max(0)


def _no_two_overlap(bodies, slack=0.001):
    boxes = [_world_box(b) for b in bodies]
    for a in range(len(boxes)):
        for c in range(a + 1, len(boxes)):
            inside = np.minimum(boxes[a][1], boxes[c][1]) - np.maximum(boxes[a][0], boxes[c][0])
            assert inside.min() < slack, (bodies[a].name, bodies[c].name, inside)


def test_helpers_see_what_other_helpers_placed(scene, tmp_path):
    """One record of what stands on a holder, shared by every helper: palletize twice builds on the first layers,
    and stack() on a spot a scatter()ed block took rests on the block."""
    pallet = scene.add_box((0.8, 0.02, 0.6), (0.0, -0.01, 0.0), name="pallet")
    carton = _glb(tmp_path / "carton.glb", {"carton": ((0.38, 0.2, 0.28), (0, 0.1, 0))})
    first = scene.palletize(pallet, [_Item(carton, "test/carton") for _ in range(4)])
    second = scene.palletize(pallet, [_Item(carton, "test/carton") for _ in range(4)])
    assert first.placed == 4 and second.placed == 4, (first, second)
    _no_two_overlap(scene.placed())
    boxes = [_world_box(b) for b in scene.placed()]
    assert min(lo[1] for lo, _ in boxes[4:]) > max(hi[1] for _, hi in boxes[:4]) - 0.002     # the second lot, on top

    table = scene.add_box((1.0, 0.04, 1.0), (3.0, -0.02, 0.0))
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.2, 0.1, 0.2), (0, 0.05, 0))}), "test/block")
    assert scene.scatter(table, [block], (2.95, 3.05, -0.05, 0.05), gap=0.0).placed == 1
    on_table = scene.placed()[-1]
    cube = _Item(_glb(tmp_path / "cube.glb", {"cube": ((0.04, 0.04, 0.04), (0, 0.02, 0))}), "test/cube")
    at = (float(on_table.pose[0, 3]), float(on_table.pose[2, 3]))
    assert scene.stack(table, [cube], at).placed == 1
    assert _world_box(scene.placed()[-1])[0][1] == pytest.approx(0.10, abs=0.003)     # on the block, not inside it


def test_an_item_on_the_shelf_above_does_not_fill_the_shelf_below(scene, tmp_path):
    """Two shelves of one holder, one above the other, filled by part: what stands on the upper one is no obstacle
    on the lower one."""
    unit = {"low_floor": ((0.4, 0.01, 0.3), (0, 0.005, 0)), "high_floor": ((0.4, 0.01, 0.3), (0, 0.405, 0))}
    for name, y in (("low", 0.0), ("high", 0.4)):
        unit |= {f"{name}_{k}": v for k, v in _drawer(name, 0.0, w=0.38, d=0.28, h=0.05, t=0.01).items() if "floor" not in k}
        for k in list(unit):
            if k.startswith(name + "_") and "floor" not in k:
                size, c = unit[k]
                unit[k] = (size, (c[0], c[1] + y, c[2]))
    holder = scene.add_file(_glb(tmp_path / "unit.glb", unit), name="unit")
    up = scene.fill(holder, _balls(tmp_path, 6), part="high")
    down = scene.fill(holder, _balls(tmp_path, 6), part="low")
    assert up.placed == 6 and down.placed == 6, (up, down)
    ys = sorted(round(float(b.pose[1, 3]), 2) for b in scene.placed())
    assert ys == [0.01] * 6 + [0.41] * 6, ys


def test_fill_puts_nothing_under_an_item_that_overhangs_the_floor(scene, tmp_path):
    """A plank resting on a block at one end overhangs the bin's floor at the other: the map holds one height per
    cell, so the space under the overhang is closed. Left open, fill() put items there, through the plank (18 Dec
    2026: bananas started 5 cm inside jars resting half on a lying carton in a grocery tote, then blew out of it)."""
    bin_ = scene.add_file(_glb(tmp_path / "bin.glb", _drawer("bin", 0.0, w=0.30, d=0.30, h=0.20)), name="bin")
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.08, 0.06, 0.28), (0, 0.03, 0))}), "test/block")
    plank = _Item(_glb(tmp_path / "plank.glb", {"plank": ((0.22, 0.02, 0.28), (0, 0.01, 0))}), "test/plank")
    assert scene.stack(bin_, [block], at=(-0.10, 0.0)).placed == 1
    assert scene.stack(bin_, [plank], at=(-0.03, 0.0)).placed == 1    # on the block, 14 cm over the floor beyond it
    scene.fill(bin_, _balls(tmp_path, 40))
    under = 0.008 + 0.06                                              # the plank's underside (floor top + block)
    for b in scene.placed():
        if b.name.startswith("ball"):
            x, y = b.pose[0, 3], b.pose[1, 3]
            assert not (-0.14 < x < 0.08 and y < under), (b.name, round(x, 3), round(y, 3))


def _height(b):
    lo, hi = _world_box(b)
    return hi[1] - lo[1]


def test_fill_neat_stands_a_tall_item_as_made(scene, tmp_path):
    """A bottle-shaped box (20 cm tall, 6 cm wide) in a 25 cm deep bin stands with "neat"; "heap" lays it down."""
    tall = _glb(tmp_path / "tall.glb", {"tall": ((0.06, 0.20, 0.06), (0, 0.10, 0))})
    neat = scene.add_file(_glb(tmp_path / "a.glb", _drawer("a", 0.0, h=0.25)), name="a")
    scene.fill(neat, [_Item(tall, "test/tall")])
    assert _height(scene.placed()[-1]) > 0.19
    heap = scene.add_file(_glb(tmp_path / "b.glb", _drawer("b", 0.6, h=0.25)), name="b")
    scene.fill(heap, [_Item(tall, "test/tall")], arrange="heap")
    assert _height(scene.placed()[-1]) < 0.07


def test_fill_neat_lets_a_tall_item_stand_out_of_the_top(scene, tmp_path):
    """A 25 cm item in an 18 cm deep bin, nothing overhead: it stands with 17 cm (more than 60%) inside. With a
    height_limit at the rim, the rim is the top again and it lies."""
    tall = _glb(tmp_path / "tall.glb", {"tall": ((0.06, 0.25, 0.06), (0, 0.125, 0))})
    a = scene.add_file(_glb(tmp_path / "a.glb", _drawer("a", 0.0, h=0.18)), name="a")
    scene.fill(a, [_Item(tall, "test/tall")])
    assert _height(scene.placed()[-1]) > 0.24
    b = scene.add_file(_glb(tmp_path / "b.glb", _drawer("b", 0.6, h=0.18)), name="b")
    scene.fill(b, [_Item(tall, "test/tall")], height_limit=0.18)
    assert _height(scene.placed()[-1]) < 0.07


def test_fill_neat_lays_an_item_only_on_the_floor(scene, tmp_path):
    """A 25 cm item in an 18 cm deep bin, the rim its top: it cannot stand. On the bare floor it is laid down; over a
    slab that covers the floor "neat" skips it, and "heap" lays it on the slab."""
    tall = _glb(tmp_path / "tall.glb", {"tall": ((0.06, 0.25, 0.06), (0, 0.125, 0))})
    slab = _glb(tmp_path / "slab.glb", {"slab": ((0.27, 0.04, 0.27), (0, 0.02, 0))})
    placed = {}
    for k, (name, under, arrange) in enumerate((("bare", 0, "neat"), ("neat", 1, "neat"), ("heap", 1, "heap"))):
        bin_ = scene.add_file(_glb(tmp_path / f"{name}.glb", _drawer(name, 0.6 * k, h=0.18)), name=name)
        assert scene.fill(bin_, [_Item(slab, "test/slab")] * under, height_limit=0.18).placed == under
        placed[name] = scene.fill(bin_, [_Item(tall, "test/tall")], arrange=arrange, height_limit=0.18).placed
    assert placed == {"bare": 1, "neat": 0, "heap": 1}


def test_fill_arrange_is_neat_or_heap(scene, tmp_path):
    bin_ = scene.add_file(_glb(tmp_path / "a.glb", _drawer("a", 0.0)), name="a")
    with pytest.raises(ValueError, match="arrange: 'neat' or 'heap'"):
        scene.fill(bin_, _balls(tmp_path, 1), arrange="tidy")


def test_helpers_take_a_turned_holder_and_refuse_a_tilted_one(scene, tmp_path):
    cab = _glb(tmp_path / "cab.glb", {"shelf": ((0.6, 0.01, 0.4), (0, 1.0, 0))})
    turned = scene.add_file(cab, yaw_deg=90, name="turned")                  # along its own sides, as made
    assert scene.rows(turned, [_balls(tmp_path, 1)], dict(y=1.005, clear=0.3, x=(-0.2, 0.2), z=(-0.15, 0.15))).placed == 1
    carton = _Item(_glb(tmp_path / "carton.glb", {"carton": ((0.3, 0.2, 0.2), (0, 0.1, 0))}), "test/carton")
    skew = scene.add_file(_glb(tmp_path / "deck.glb", {"deck": ((0.8, 0.02, 0.6), (0, -0.01, 0))}), (2, 0, 0),
                          yaw_deg=30, name="skew")
    assert scene.palletize(skew, [carton]).placed == 1
    tilted = scene.add_file(_glb(tmp_path / "deck.glb", {"deck": ((0.8, 0.02, 0.6), (0, -0.01, 0))}), (4, 0, 0),
                            name="tilted")
    a = math.radians(10)                                                     # leaning 10 degrees about x
    tilted.pose[:3, :3] = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    with pytest.raises(ValueError, match="palletize: tilted is tilted 10 degrees"):
        scene.palletize(tilted, [carton])


def test_an_item_of_the_bin_below_leaves_the_map_of_the_bin_above_alone(scene):
    """The shared record raises a map only under an item standing on what that map sees. An item wholly under the
    map's floor (the bin below, in a pod of bins) changes nothing, not even the cells where the map has no floor;
    an item standing on the floor raises its cells, the gaps it spans included."""
    from types import SimpleNamespace

    surface = np.full((4, 6), 1.0)
    surface[:, 3:] = -np.inf                                          # no floor there
    grid = SimpleNamespace(x0=0.0, z0=0.0, nx=6, nz=4, res=0.01, surface=surface.copy())
    x, z = np.meshgrid((np.arange(6) + 0.5) * 0.01, (np.arange(4) + 0.5) * 0.01)
    x, z = x.ravel(), z.ravel()
    scene._raise(grid, [None, x, z, np.full(24, 0.6), np.full(24, 0.5)])       # in the bin below
    assert np.array_equal(grid.surface, surface)
    scene._raise(grid, [None, x, z, np.full(24, 1.6), np.full(24, 1.5)])       # on the shelf above
    assert np.array_equal(grid.surface, surface)
    scene._raise(grid, [None, x, z, np.full(24, 1.1), np.full(24, 1.0)])       # standing on it
    assert (grid.surface == 1.1).all()


def test_a_body_is_known_by_its_own_number_not_its_address(scene):
    """What the scene keeps per body (maps, prims, labels) is keyed by the body's number: each body gets a new one,
    where an address is handed to the next body once the first is freed."""
    from generator_jukebox.place import Body

    seen = set()
    for _ in range(50):
        body = Body("b", True, np.eye(4))
        assert body.uid not in seen
        seen.add(body.uid)
        del body
    a, b = scene.add_box((0.2, 0.02, 0.2), (0, -0.01, 0)), scene.add_box((0.2, 0.02, 0.2), (1, -0.01, 0))
    assert a.uid != b.uid


def test_a_box_region_of_a_one_mesh_holder_has_the_rest_of_it_as_ceiling(scene, tmp_path):
    """part=box() on a holder made of one mesh: its own board above the region is a ceiling, so fill() with a height limit
    above it refuses an item too tall for the gap instead of standing it through the board."""
    import trimesh

    from generator_jukebox.place import box

    boxes = dict(_drawer("tray", 0.0, w=0.38, d=0.28, h=0.05, t=0.01)) | {"board": ((0.4, 0.01, 0.3), (0, 0.125, 0))}
    one = trimesh.util.concatenate([trimesh.creation.box(extents=size).apply_translation(c) for size, c in boxes.values()])
    sc = trimesh.Scene()
    sc.add_geometry(one, node_name="cabinet", geom_name="cabinet")
    sc.export(tmp_path / "cabinet.glb")
    holder = scene.add_file(tmp_path / "cabinet.glb", name="cabinet")
    tray = box((-0.21, -0.01, -0.16), (0.21, 0.06, 0.16))                    # the tray, not the board over it
    tall = _Item(_glb(tmp_path / "tall.glb", {"tall": ((0.15, 0.15, 0.15), (0, 0.075, 0))}), "test/tall")
    short = _Item(_glb(tmp_path / "short.glb", {"short": ((0.08, 0.08, 0.08), (0, 0.04, 0))}), "test/short")
    assert scene.fill(holder, [tall], part=tray, height_limit=0.5).placed == 0      # an open support: no rim limit
    assert scene.fill(holder, [short], part=tray, height_limit=0.5).placed == 1


def test_a_box_region_over_a_corner_of_a_floor_made_of_big_triangles(scene, tmp_path):
    """part=box() over one corner of a slab whose top is two triangles spanning it all (a room's floor): the corner
    is that corner of the slab, cut from its triangles, not "no triangle inside" because no triangle's centre is in
    it; the rest of the slab is not a ceiling over it. fill() piles two blocks there, inside the corner."""
    import trimesh

    from generator_jukebox.place import box

    sc = trimesh.Scene()
    sc.add_geometry(trimesh.creation.box(extents=(2.0, 0.02, 2.0)).apply_translation((0, -0.01, 0)), node_name="floor",
                    geom_name="floor")
    sc.export(tmp_path / "floor.glb")
    floor = scene.add_file(tmp_path / "floor.glb", name="floor")
    corner = box((0.7, -0.05, 0.7), (0.9, 0.3, 0.9))                         # 20 x 20 cm, far from every centre
    pts, tris = floor.mesh(corner)
    assert len(tris) and np.allclose(pts[:, [0, 2]].min(0), 0.7) and np.allclose(pts[:, [0, 2]].max(0), 0.9)
    blocks = [_Item(_glb(tmp_path / f"b{k}.glb", {"b": ((0.15, 0.1, 0.15), (0, 0.05, 0))}), f"test/b{k}") for k in range(2)]
    r = scene.fill(floor, blocks, part=corner, height_limit=0.25)
    assert r.placed == 2, r.notes
    for b in scene.bodies[-2:]:                                              # inside it, to a grid cell
        lo, hi = b.mesh()[0].min(0), b.mesh()[0].max(0)
        assert min(lo[0], lo[2]) >= 0.7 - scene.res and max(hi[0], hi[2]) <= 0.9 + scene.res


@pytest.mark.parametrize("mode", [dict(physics=False), dict(colliders="approximations")])
def test_the_stage_given_to_to_stage_is_the_one_saved(scene, tmp_path, mode):
    """A stage written without physics (or with PhysX's approximations) is still the scene's stage: save() writes it,
    and settle() refuses it by name instead of resting a second, hidden one."""
    from pxr import Usd, UsdGeom

    table = scene.add_box((0.6, 0.02, 0.6), (0, -0.01, 0), name="table")
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.1, 0.1, 0.1), (0, 0.05, 0))}), "test/block")
    assert scene.scatter(table, [block], (-0.2, 0.2, -0.2, 0.2)).placed == 1
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World/Mine")                               # something of the user's on their stage
    scene.to_stage(stage, **mode)
    with pytest.raises(RuntimeError, match="settle: the scene's stage was written by to_stage"):
        scene.settle(seconds=0.1)
    scene.save(tmp_path / "out.usda")
    saved = Usd.Stage.Open(str(tmp_path / "out.usda"))
    assert saved.GetPrimAtPath("/World/Mine").IsValid()


def test_settle_says_what_has_not_come_to_rest(scene, tmp_path, caplog):
    """settle() reports how fast things still move when it stops: a block let go half a metre up is still falling
    after 0.1 s, and is at rest after 2 s."""
    table = scene.add_box((0.6, 0.02, 0.6), (0, -0.01, 0), name="table")
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.1, 0.1, 0.1), (0, 0.05, 0))}), "test/block")
    assert scene.stack(table, [block], (0.0, 0.0)).placed == 1
    scene.placed()[0].pose[1, 3] += 0.5
    with caplog.at_level("WARNING", logger="generator_jukebox"):
        out = scene.settle(seconds=0.1)
    assert out["still_moving"] == 1 and out["max_speed"] > 0.5, out
    assert "1 of 1 objects still moving after 0.1 s" in caplog.text
    out = scene.settle(seconds=2.0)
    assert out["still_moving"] == 0 and "sim_warnings" not in out, out


def test_check_fails_an_item_that_left_its_holder_and_an_untested_scene(scene, tmp_path):
    """check(): an item resting next to the thing it was placed on has left it, even when it neither fell nor moved
    past the limit; and when the simulation went unstable nothing passes."""
    scene.add_box((0.3, 0.02, 0.3), (0.3, -0.01, 0), name="next")
    table = scene.add_box((0.3, 0.02, 0.3), (0, -0.01, 0), name="table")
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.08, 0.02, 0.08), (0, 0.01, 0))}), "test/block")   # flat: no bump tips it
    assert scene.stack(table, [block], (0.0, 0.0)).placed == 1 and scene.stack(table, [block], (0.1, 0.0)).placed == 1
    scene.settle(seconds=0.5)
    stays, leaves = scene.placed()
    assert scene.check(max_move=1.0)["ok"]
    leaves.pose[0, 3] = 0.25                                                 # onto "next", at the same height
    scene.settle(seconds=0.5)
    out = scene.check(max_move=1.0)
    assert out["failed"] == {leaves.name: "left table, where it was placed"}, out
    scene._unstable = True
    out = scene.check(max_move=1.0)
    assert set(out["failed"]) == {stays.name, leaves.name} and "unstable" in out["failed"][stays.name], out


def _two_bins(scene):
    """A tray of two bins side by side (each 0.2 x 0.2 m inside, walls 0.1 m high) on a wide floor."""
    scene.add_box((2.0, 0.02, 2.0), (0, -0.01, 0), name="ground")
    return scene.add_boxes(tray_boxes((0.42, 0.1, 0.2), columns=2), name="tray")


def test_check_keeps_a_filled_item_that_sank_in_its_bin_and_fails_one_in_the_next_bin(scene, tmp_path):
    """check(): an item fill() placed is judged by its bin. Sunk or rolled far inside it, it passes; in the next
    bin (same holder, neither fallen nor moved past the limits) it has left the bin it was placed in."""
    tray = _two_bins(scene)
    left, right = scene.compartments(tray)
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.04, 0.02, 0.04), (0, 0.01, 0))}), "test/block")
    assert scene.fill(tray, [block, block], region=left).placed == 2
    scene.settle(seconds=0.5)
    sinks, strays = scene.placed()
    assert sinks.meta["bin"] is strays.meta["bin"]
    sinks.meta["placed_at"] = sinks.pose.copy()
    sinks.meta["placed_at"][1, 3] += 0.30                                   # as if placed 30 cm up on a pile
    sinks.meta["placed_at"][0, 3] += 0.10                                   # and rolled 10 cm, still in the bin
    assert scene.check()["ok"]
    strays.pose[0, 3] = (right["x"][0] + right["x"][1]) / 2                 # over the divider, into the next bin
    strays.meta["placed_at"] = strays.pose.copy()                           # neither fell nor moved, by the numbers
    strays.meta["placed_at"][0, 3] -= 0.05
    scene.settle(seconds=0.5)
    out = scene.check()
    assert out["failed"] == {strays.name: "left the bin it was placed in"}, out
    assert out["calls"] == {"fill #1 on tray": {"kept": 1, "of": 2, "removed": {"left": 1}}}, out["calls"]


def test_check_fails_a_filled_item_under_its_bin_and_keeps_other_helpers_rules(scene, tmp_path):
    """A filled item that ends under its bin's floor has left it; an item another helper placed keeps the drop
    limit, wherever it is."""
    scene.add_box((2.0, 0.02, 2.0), (0, -0.01, 0), name="ground")
    table = scene.add_box((0.4, 0.02, 0.4), (0, 0.39, 0), name="table")     # top at 0.4 m, open underneath
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.04, 0.02, 0.04), (0, 0.01, 0))}), "test/block")
    assert scene.fill(table, [block], height_limit=0.5).placed == 1
    assert scene.stack(table, [block], (0.1, 0.1)).placed == 1
    scene.settle(seconds=0.5)
    filled, stacked = scene.placed()
    assert scene.check()["ok"]
    filled.pose[1, 3] = 0.0                                                 # on the ground, under the table
    stacked.meta["placed_at"] = stacked.pose.copy()
    stacked.meta["placed_at"][1, 3] += 0.30
    scene.settle(seconds=0.5)
    out = scene.check()
    assert out["failed"][filled.name].startswith("fell 4"), out             # the drop limit applies outside the bin
    assert out["failed"][stacked.name].startswith("fell 30 cm"), out


def test_check_counts_the_gaps_between_floor_slats_as_the_bin(scene, tmp_path):
    """A floor of slats with 3 cm gaps: an item whose centre rests over a gap is still in the bin."""
    scene.add_box((2.0, 0.02, 2.0), (0, -0.03, 0), name="ground")
    slats = scene.add_boxes([((0.05, 0.02, 0.4), (x, -0.01, 0.0)) for x in (-0.16, -0.08, 0.0, 0.08, 0.16)], name="slats")
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.08, 0.02, 0.08), (0, 0.01, 0))}), "test/block")
    assert scene.fill(slats, [block], height_limit=0.2).placed == 1
    scene.settle(seconds=0.5)
    (b,) = scene.placed()
    b.pose[0, 3], b.pose[2, 3] = 0.04, 0.0                                  # centred over the gap between two slats
    b.meta["placed_at"] = b.pose.copy()
    b.meta["placed_at"][1, 3] += 0.30
    scene.settle(seconds=0.5)
    assert scene.check()["ok"]


def test_check_rests_again_after_each_removal(scene, tmp_path, caplog):
    """remove=True: what the rest after a removal makes fail is taken out too, and the scene rests again; the saved
    scene always follows a rest."""
    scene.add_box((2.0, 0.02, 2.0), (0, -0.01, 0), name="ground")
    table = scene.add_box((0.4, 0.02, 0.4), (0, 0.39, 0), name="table")
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.08, 0.02, 0.08), (0, 0.01, 0))}), "test/block")
    assert scene.stack(table, [block, block], (0.0, 0.0)).placed == 2      # one on the other
    scene.settle(seconds=0.5)
    lower, upper = scene.placed()
    lower.meta["placed_at"] = lower.pose.copy()
    lower.meta["placed_at"][1, 3] += 0.30                                   # the lower one fails; the upper then drops 2 cm
    with caplog.at_level("INFO", logger="generator_jukebox"):
        out = scene.check(remove=True, max_drop=0.01)
    assert out["failed"][lower.name].startswith("fell 30 cm"), out
    assert out["failed"][upper.name].startswith("after the final rest: fell 2 cm"), out
    assert sum("rested again" in r.message for r in caplog.records) == 2, [r.message for r in caplog.records]
    assert scene.placed() == []


@pytest.mark.parametrize("orientation, keep", [
    ("upright", lambda up: up >= np.cos(np.radians(10))),
    ("upside-down", lambda up: up <= -np.cos(np.radians(10))),
    ("on-side", lambda up: abs(up) <= np.sin(np.radians(10))),
])
def test_scatter_orientation_keeps_only_poses_with_the_items_up_where_asked(scene, tmp_path, orientation, keep):
    """A tall block rests standing, upside down or on a side; orientation= keeps only the asked ones: its own up
    (+y as made) within 10 degrees of up, of down, or of horizontal."""
    table = scene.add_box((1.0, 0.04, 1.0), (0.0, -0.02, 0.0))        # top at y = 0
    tall = _glb(tmp_path / "tall.glb", {"tall": ((0.04, 0.12, 0.05), (0, 0.06, 0))})
    r = scene.scatter(table, [_Item(tall, "test/tall") for _ in range(4)], (-0.3, 0.3, -0.3, 0.3),
                      orientation=orientation)
    assert r.placed == 4, r
    for b in scene.placed():
        up = float((b.pose[:3, :3] @ [0.0, 1.0, 0.0])[1])
        assert keep(up), (orientation, b.name, up)


def test_scatter_refuses_an_unknown_orientation(scene, tmp_path):
    table = scene.add_box((1.0, 0.04, 1.0), (0.0, -0.02, 0.0))
    with pytest.raises(ValueError, match="orientation"):
        scene.scatter(table, _balls(tmp_path, 1), (-0.3, 0.3, -0.3, 0.3), orientation="sideways")


def _open_box(h, w=0.50, d=0.36, t=0.004, slot=0.02, angle=120.0):
    """An open shipping box: floor, four walls h tall, four flaps d/2 long opened to `angle` (90: straight up), each
    stopping `slot` short of the corners, as a real box's flaps do."""
    import trimesh

    parts = [trimesh.creation.box(extents=e).apply_translation(c) for e, c in (
        ((w, t, d), (0, t / 2, 0)), ((w, h, t), (0, h / 2, d / 2)), ((w, h, t), (0, h / 2, -d / 2)),
        ((t, h, d), (w / 2, h / 2, 0)), ((t, h, d), (-w / 2, h / 2, 0)))]
    a, f = np.radians(angle - 90), d / 2
    for s in (1, -1):
        m = trimesh.creation.box(extents=(w - 2 * slot, f, t)).apply_translation((0, f / 2, 0))
        m.apply_transform(trimesh.transformations.rotation_matrix(s * a, (1, 0, 0)))
        parts.append(m.apply_translation((0, h, s * d / 2)))
        m = trimesh.creation.box(extents=(t, f, d - 2 * slot)).apply_translation((0, f / 2, 0))
        m.apply_transform(trimesh.transformations.rotation_matrix(-s * a, (0, 0, 1)))
        parts.append(m.apply_translation((s * w / 2, h, 0)))
    m = trimesh.util.concatenate(parts)
    return np.asarray(m.vertices), np.asarray(m.faces)


@pytest.mark.parametrize("h, yaw", [(0.12, 0), (0.16, 0), (0.18, 0), (0.20, 0), (0.24, 0), (0.12, 5), (0.24, 5), (0.18, 30)])
def test_an_open_box_is_read_by_its_walls_not_its_flaps(h, yaw):
    from generator_jukebox import pack

    p, t = _open_box(h)
    a = np.radians(yaw)                                       # a box turned on the table: the grid is not square to it
    p = p @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T
    g = pack.container_grid(p, t, 0.005)
    assert g.floor == pytest.approx(0.004, abs=0.005)        # the floor, not the flaps (below 20 cm before the fix)
    assert h - 0.005 <= g.rim <= h + 0.025                    # the wall top, not the flap tips (16 to 20 cm higher)


def test_a_table_top_with_a_groove_is_all_inside():
    import trimesh

    from generator_jukebox import pack

    top = trimesh.creation.box(extents=(1.2, 0.03, 0.6)).apply_translation((0, 0.735, 0))
    groove = trimesh.creation.box(extents=(0.30, 0.01, 0.02)).apply_translation((0, 0.745, 0.25))
    ridge = [trimesh.creation.box(extents=(0.30, 0.012, 0.005)).apply_translation((0, 0.756, 0.25 + s * 0.0125)) for s in (1, -1)]
    m = trimesh.util.concatenate([top, groove, *ridge])
    g = pack.container_grid(np.asarray(m.vertices), np.asarray(m.faces), 0.005)
    assert g.inside == g.nx * g.nz and g.rim == pytest.approx(0.762, abs=0.002)    # a small pocket is no inside


def test_scatter_on_an_open_box_uses_its_floor_not_its_flap_tips(scene, tmp_path):
    """An open box whose flaps stand up above its walls: scatter() reads its surface at the floor, where most of
    the region is, so a book too long for the floor is left out, never laid across the walls under the flap tips;
    a small block lands on the floor."""
    scene.add_box((1.0, 0.04, 1.0), (0.0, -0.02, 0.0))                 # a table, its top at y = 0
    parts = {"floor": ((0.2, 0.004, 0.2), (0, 0.002, 0))}
    for k, (sx, sz, x, z) in enumerate(((0.004, 0.2, -0.1, 0), (0.004, 0.2, 0.1, 0), (0.2, 0.004, 0, -0.1),
                                        (0.2, 0.004, 0, 0.1))):
        parts[f"wall{k}"] = ((sx, 0.15, sz), (x, 0.075, z))
        parts[f"flap{k}"] = ((sx, 0.1, sz), (x * 1.3, 0.2, z * 1.3))      # flaps open outwards, above the walls
    box = scene.add_file(_glb(tmp_path / "box.glb", parts), name="box")
    book = _Item(_glb(tmp_path / "book.glb", {"book": ((0.24, 0.03, 0.15), (0, 0.015, 0))}), "test/book")
    r = scene.scatter(box, [book], (-0.15, 0.15, -0.15, 0.15), gap=0.0, min_tilt=0)
    assert r.placed == 0, r
    block = _Item(_glb(tmp_path / "blk.glb", {"blk": ((0.05, 0.05, 0.05), (0, 0.025, 0))}), "test/blk")
    r = scene.scatter(box, [block], (-0.12, 0.12, -0.12, 0.12), gap=0.0, min_tilt=0)
    b = scene.placed()[0]
    low = (b.pose[:3, :3] @ b.parts[0][1].T).T[:, 1].min() + b.pose[1, 3]
    assert r.placed == 1 and low < 0.01, (r, low)                       # on the floor (its top at y 0.004)


def test_scatter_keeps_off_an_object_another_helper_put_on_another_holder(scene, tmp_path):
    """A small tray on a table, and on it a board wider than the tray (an object the script put there, not on the
    table), overhanging the table 1 cm up. scatter() on the table keeps its blocks out from under the board: the
    scene's map has every placed object, whatever it was put on."""
    table = scene.add_box((1.0, 0.04, 1.0), (0.0, -0.02, 0.0))        # top at y = 0
    tray = scene.add_box((0.1, 0.01, 0.1), (0.0, 0.005, 0.0), name="tray")
    scene.add_file(_glb(tmp_path / "board.glb", {"board": ((0.4, 0.01, 0.4), (0, 0.005, 0))}), (0, 0.01, 0),
                   name="board", static=False)
    cube = _glb(tmp_path / "cube.glb", {"cube": ((0.04, 0.04, 0.04), (0, 0.02, 0))})
    scene.scatter(table, [_Item(cube, "test/cube") for _ in range(20)], (-0.4, 0.4, -0.4, 0.4), gap=0.01,
                  min_tilt=0)
    xz = np.array([b.pose[[0, 2], 3] for b in scene.placed() if b.name.startswith("cube")])
    assert len(xz) >= 5, xz
    assert (np.abs(xz).max(1) >= 0.2 + 0.02 - 0.004).all(), xz        # every block clear of the board's footprint


def test_stack_stops_under_a_shelf_and_rests_on_other_fixed_things(scene, tmp_path):
    """stack() reads the scene's map: under a shelf 10 cm above the table only three 3 cm slabs fit (the fourth
    is skipped, not pushed through the shelf); on a spot where another fixed thing (a 5 cm riser) stands, the
    slab rests on the riser, not inside it."""
    table = scene.add_box((1.0, 0.04, 1.0), (0.0, -0.02, 0.0))        # top at y = 0
    scene.add_box((0.3, 0.01, 0.3), (-0.25, 0.105, 0.0), name="shelf")  # its underside at y 0.10
    slab = _Item(_glb(tmp_path / "slab.glb", {"slab": ((0.1, 0.03, 0.1), (0, 0.015, 0))}), "test/slab")
    r = scene.stack(table, [slab] * 4, (-0.25, 0.0))
    assert r.placed == 3 and r.skipped == 1, r
    scene.add_box((0.12, 0.05, 0.12), (0.25, 0.025, 0.0), name="riser")
    assert scene.stack(table, [slab], (0.25, 0.0)).placed == 1
    lo, _ = _world_box(scene.placed()[-1])
    assert lo[1] == pytest.approx(0.05, abs=0.002), lo


def test_palletize_lays_four_cartons_a_layer_where_four_fit(scene, tmp_path):
    """38 x 28 cm cartons on an 80 x 60 cm pallet: four a layer (2 x 2, all turned the same way), not three of mixed
    turns, so twelve make three full layers."""
    pallet = scene.add_box((0.8, 0.02, 0.6), (0.0, -0.01, 0.0), name="pallet")
    carton = _glb(tmp_path / "carton.glb", {"carton": ((0.38, 0.2, 0.28), (0, 0.1, 0))})
    r = scene.palletize(pallet, [_Item(carton, "test/carton") for _ in range(12)])
    assert r.placed == 12 and "3 layers" in r.notes, r


def test_palletize_keeps_under_an_object_another_helper_put_over_the_pallet(scene, tmp_path):
    """A board some other call put over half of a pallet, 25 cm above its deck (on a stand, not on the pallet):
    palletize() builds a full first layer of 20 cm boxes, half of it under the board, and goes on up beside it: no
    box under the board tops 25 cm, and every box is placed."""
    pallet = scene.add_box((0.8, 0.02, 0.6), (0.0, -0.01, 0.0), name="pallet")
    scene.add_box((0.02, 0.25, 0.02), (-0.6, 0.125, 0.0), name="stand")
    scene.add_file(_glb(tmp_path / "board.glb", {"board": ((0.6, 0.01, 0.8), (0, 0.005, 0))}), (-0.4, 0.25, 0.0),
                   name="board", static=False)
    carton = _glb(tmp_path / "carton.glb", {"carton": ((0.38, 0.2, 0.28), (0, 0.1, 0))})
    r = scene.palletize(pallet, [_Item(carton, "test/carton") for _ in range(12)])
    assert r.placed == 12, r                                            # 4 in the first layer, then 2 a layer beside it
    for b in scene.placed():
        if b.name.startswith("carton"):
            lo, hi = _world_box(b)
            if lo[0] < -0.1 + 0.001:                                    # under the board (x -0.7..-0.1)
                assert hi[1] <= 0.25 + 0.002, (b.name, lo, hi)


def _fill_boxes(tmp_path, seed, n=6, sub="s"):
    """n small cartons (8 x 4 x 5 cm) filled into an empty 30 x 30 cm bin of a new scene with this seed: their
    world positions, in placing order, and the report."""
    from fakes import Client
    from generator_jukebox.place import Scene

    scene = Scene(Client(), assets=tmp_path / sub / "assets", res=0.004, seed=seed)
    box = _glb(tmp_path / "box.glb", {"box": ((0.08, 0.04, 0.05), (0, 0.02, 0))})
    bin_ = scene.add_file(_glb(tmp_path / "bin.glb", _drawer("a", 0.0)), name="a")
    report = scene.fill(bin_, [_Item(box, "test/box") for _ in range(n)])
    return [tuple(np.round(b.pose[:3, 3], 6)) for b in scene.placed()], report


def test_fill_same_seed_same_layout_another_seed_another(tmp_path):
    """Spots and poses that are equally good (which corner, which way round) are the seed's choice."""
    a, _ = _fill_boxes(tmp_path, 1, sub="a")
    again, _ = _fill_boxes(tmp_path, 1, sub="b")
    assert a == again
    others = [_fill_boxes(tmp_path, s, sub=f"c{s}")[0] for s in (2, 3, 4)]
    assert any(o != a for o in others)


def test_fill_reports_the_floor_covered_and_how_far_up(tmp_path):
    """covered: the share of the floor under items; filled: how far up the bin the top of what is in it reaches.
    A few items: both low, no note. Too many: items skipped, the bin is full, and a note says how full."""
    _, few = _fill_boxes(tmp_path, 1, n=2, sub="few")
    assert 0 < few.covered < 0.2 and 0 < few.filled < 0.6
    assert not few.notes
    _, many = _fill_boxes(tmp_path, 1, n=200, sub="many")
    assert many.skipped
    assert many.covered > 0.8 and many.filled > 0.6
    assert any("covered" in n and "of the way up" in n for n in many.notes)
    assert all(0 <= v <= 1 for v in (few.covered, few.filled, many.covered, many.filled))
