import math
"""A scene from start to finish without the service: helpers, settle(), check(), save(), and the saved stage read
back (by USD and by usd_physics.mujoco_from_stage). The objects are small GLBs written by the test (fakes.py)."""
import ast
from pathlib import Path

import numpy as np
import pytest

from fakes import Item as _Item, balls as _balls, drawer as _drawer, glb as _glb
from generator_jukebox.place import tray_boxes

ROOT = Path(__file__).resolve().parents[1]


def _world_box(b):
    p = np.concatenate([(b.pose[:3, :3] @ q.T).T + b.pose[:3, 3] for _, q, _ in b.parts])
    return p.min(0), p.max(0)


def _block(tmp_path, size=(0.06, 0.06, 0.06), name="block"):
    return _Item(_glb(tmp_path / f"{name}.glb", {name: (size, (0, size[1] / 2, 0))}), f"test/{name}")


def _placed_prims(stage):
    return sorted(p.GetName() for p in stage.Traverse() if p.GetPath().GetParentPath().name == "Placed")


# -- end to end ---------------------------------------------------------------------------------------------------
def test_a_scene_from_helpers_to_a_saved_stage_that_reads_back(scene, tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    from generator_jukebox.usd_physics import mujoco_from_stage

    tote = scene.add_file(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0)), name="tote")
    table = scene.add_box((0.6, 0.02, 0.4), (0.8, -0.01, 0.0), name="table")
    assert scene.fill(tote, _balls(tmp_path, 8)).placed == 8
    assert scene.scatter(table, [_block(tmp_path)] * 3, (0.55, 1.05, -0.15, 0.15)).placed == 3
    rest = scene.settle(seconds=1.0)
    assert rest["objects"] == 11 and rest["overlap_count"] == 0 and rest["still_moving"] == 0, rest
    assert rest["max_moved"] < 0.02, rest                                    # placed at rest: the settle barely moves them
    out = scene.check()
    assert out["ok"] and len(out["passed"]) == 11, out
    written = scene.save(tmp_path / "scene.usda")
    assert Path(written["path"] if isinstance(written, dict) and "path" in written else tmp_path / "scene.usda").exists()

    stage = Usd.Stage.Open(str(tmp_path / "scene.usda"))
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    names = _placed_prims(stage)
    assert names == sorted(b.name for b in scene.placed()) and len(names) == 11
    for b in scene.placed():                                                 # each where the scene has it, Z up
        prim = stage.GetPrimAtPath(scene._prims[b.uid])
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
        x, y, z = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
        assert (x, y, z) == pytest.approx((b.pose[0, 3], -b.pose[2, 3], b.pose[1, 3]), abs=1e-5)

    # The file alone gives the same physics back: as many free bodies, and they stay where they were saved.
    import mujoco

    xml, paths, report = mujoco_from_stage(stage, "/World/Setup")
    assert len(paths) == 11 and not report["not_reproducible"], report
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    start = data.xpos[1:].copy()
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert np.linalg.norm(data.xpos[1:] - start, axis=1).max() < 0.005


# -- check() ------------------------------------------------------------------------------------------------------
def test_check_names_what_fell_moved_or_overlaps_and_can_take_it_out(scene, tmp_path):
    table = scene.add_box((0.8, 0.02, 0.4), (0, 0.49, 0), name="table")     # its top at y = 0.5
    block = _block(tmp_path)
    for x in (-0.3, -0.1, 0.1, 0.3):
        assert scene.stack(table, [block], (x, 0.0)).placed == 1
    good, falls, moves, overlaps = scene.placed()
    scene.settle(seconds=0.5)
    falls.pose[0, 3], falls.pose[1, 3] = -0.1, 0.2                           # ends 30 cm lower, under the table
    falls.pose[2, 3] = 0.4
    moves.pose[2, 3] += 0.12                                                 # 12 cm along the table
    partner = _block(tmp_path, name="partner")
    assert scene.stack(table, [partner], (0.3, 0.0)).placed == 1             # on the fourth block...
    scene.placed()[-1].pose[1, 3] -= 0.02                                    # ...then pushed 2 cm into it
    scene._stage_poses_in() if getattr(scene, "_stage", None) is not None and len(scene._on_stage) == len(scene.bodies) else None
    out = scene.check(remove=True)
    failed = out["failed"]
    assert not out["ok"] and good.name in out["passed"], out
    assert failed[falls.name].startswith("fell 30 cm"), failed
    assert failed[moves.name].startswith("moved 12 cm while settling"), failed
    assert "overlaps by" in failed[overlaps.name], failed
    calls = out["calls"]                                                     # what each helper call kept
    assert calls["stack #2 on table"] == {"kept": 0, "of": 1, "removed": {"fell": 1}}, calls
    assert calls["stack #3 on table"] == {"kept": 0, "of": 1, "removed": {"moved": 1}}, calls
    assert calls["stack #4 on table"]["removed"] == {"overlaps": 1}, calls
    assert "stack #1 on table" not in calls and scene.reports[0].kept == 1 and scene.reports[1].kept == 0
    left = {b.name for b in scene.placed()}
    assert good.name in left and not left & set(failed)                      # remove=True took the failing ones out
    scene.save(tmp_path / "kept.usda")
    from pxr import Usd

    assert set(_placed_prims(Usd.Stage.Open(str(tmp_path / "kept.usda")))) == left


# -- helpers: where things are put --------------------------------------------------------------------------------
def test_stack_puts_each_item_on_the_one_below(scene, tmp_path):
    table = scene.add_box((0.4, 0.02, 0.4), (0, -0.01, 0), name="table")
    assert scene.stack(table, [_block(tmp_path, (0.1, 0.03, 0.1), "slab")] * 4, (0.05, -0.05)).placed == 4
    poses = np.array([b.pose[:3, 3] for b in scene.placed()])
    assert poses[:, 1] == pytest.approx([0.0, 0.03, 0.06, 0.09], abs=0.002)
    assert np.abs(poses[:, [0, 2]] - (0.05, -0.05)).max() < 0.005


def test_stack_turns_an_item_about_the_vertical_like_add(scene, tmp_path):
    from generator_jukebox.place import _pose
    table = scene.add_box((0.6, 0.02, 0.6), (0, -0.01, 0), name="table")
    bar = _block(tmp_path, (0.2, 0.02, 0.04), "bar")                          # long along x as made
    for yaw, at in ((0, (-0.15, -0.15)), (90, (0.15, -0.15)), (180, (-0.15, 0.15)), (30, (0.15, 0.15))):
        assert scene.stack(table, [bar], at, yaw_deg=yaw).placed == 1
        pose = scene.placed()[-1].pose
        assert pose[:3, :3] == pytest.approx(_pose(yaw_deg=yaw)[:3, :3], abs=1e-9)   # the same turn as add(yaw_deg=)
        assert pose[[0, 2], 3] == pytest.approx(at, abs=0.005) and pose[1, 3] == pytest.approx(0.0, abs=0.002)
    assert abs(scene.placed()[1].pose[:3, 0] @ [1, 0, 0]) < 1e-9             # at 90 degrees its long axis is along z


def test_shelves_and_rows_find_the_boards_and_line_items_up_from_the_front(scene, tmp_path):
    boards = {"low": ((0.5, 0.02, 0.3), (0, 0.29, 0)), "high": ((0.5, 0.02, 0.3), (0, 0.69, 0)),
              "top": ((0.5, 0.02, 0.3), (0, 1.09, 0)), "back": ((0.5, 1.1, 0.01), (0, 0.55, -0.155))}
    unit = scene.add_file(_glb(tmp_path / "unit.glb", boards), name="unit")
    found = scene.shelves(unit)
    assert [round(s["y"], 3) for s in found] == pytest.approx([0.3, 0.7, 1.1], abs=0.002)    # the top of each board
    found = found[:2]                                                         # the two with a board above
    assert all(s["clear"] == pytest.approx(0.4, abs=0.005) and "lip" not in s for s in found), found
    # The whole board, to its edges (a grid cell at most beyond them), never the back panel behind it.
    assert all(s["x"][0] == pytest.approx(-0.25, abs=0.005) and s["x"][1] == pytest.approx(0.25, abs=0.005)
               and s["z"][0] == pytest.approx(-0.15, abs=0.005) and s["z"][1] == pytest.approx(0.15, abs=0.005)
               for s in found), found
    can = _block(tmp_path, (0.06, 0.1, 0.06), "can")
    report = scene.rows(unit, [[can] * 3, [can] * 3], found[0])
    assert report.placed == 6
    p = np.array([b.pose[:3, 3] for b in scene.placed()])
    assert np.allclose(p[:, 1], 0.3, atol=0.002)                             # standing on the lower board
    assert len(set(np.round(p[:, 0], 2))) == 2                               # two lanes side by side
    for lane in set(np.round(p[:, 0], 2)):
        z = np.sort(p[np.round(p[:, 0], 2) == lane][:, 2])[::-1]
        assert z[0] == pytest.approx(found[0]["z"][1] - 0.01 - 0.03, abs=0.006)      # the first at the front margin
        assert np.diff(z) == pytest.approx([-0.066, -0.066], abs=0.008)             # the next behind (4 mm cells)
    tall = _block(tmp_path, (0.06, 0.5, 0.06), "tall")
    report = scene.rows(unit, [[tall]], found[1])
    assert report.placed == 0 and report.skipped == 1 and "1 too tall for the 400 mm" in report.notes[0], report


def test_the_scene_map_never_splits_without_end_for_a_band_thinner_than_its_step():
    # A band of zero height (two levels 6 cm apart made one, by rounding) had every triangle across it split again on
    # each of 24 passes, doubling them: a counter in a kitchen scene took 84 GB. Now: nothing in an empty band, and
    # no split below the sampling step.
    import time

    from generator_jukebox.place import FixedMap

    fm = FixedMap([])
    fm.T = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])   # one wall triangle, 2 m high
    fm.uid, fm.part = np.array([7]), np.array([0])
    fm.lo, fm.hi = fm.T.min(1), fm.T.max(1)
    t = time.time()
    assert len(fm.samples(0.004, (-1, 2), (-1, 1), (0.098, 0.098))) == 0
    assert len(fm.samples(0.004, (-1, 2), (-1, 1), (0.098, 0.098 + 1e-15))) == 0
    assert len(fm.samples(0.004, (-1, 2), (-1, 1), (0.098, 0.0981), with_tag=True)) < 1000
    assert time.time() - t < 5
    band = fm.samples(0.004, (-1, 2), (-1, 1), (0.5, 0.52))                 # a usual band still gets its samples
    assert len(band) and band[:, 1].min() > 0.5 and band[:, 1].max() < 0.52


@pytest.mark.parametrize("y0", [0.0, 0.031, 0.068, 0.2, 0.7331])
def test_shelves_with_levels_six_centimetres_apart_end_quickly(scene, tmp_path, y0):
    # Half way between two levels 6 cm apart is 3 cm above the lower one, where the band looked for overhangs starts:
    # the band is empty whatever the rounding, at any height.
    import time

    boards = {"low": ((0.5, 0.02, 0.3), (0, y0 + 0.01, 0)), "mid": ((0.5, 0.02, 0.3), (0, y0 + 0.07, 0)),
              "top": ((0.5, 0.02, 0.3), (0, y0 + 0.4, 0)), "side": ((0.02, y0 + 0.42, 0.3), (0.26, (y0 + 0.42) / 2, 0))}
    unit = scene.add_file(_glb(tmp_path / "unit.glb", boards), name="unit")
    t = time.time()
    found = scene.shelves(unit)
    assert time.time() - t < 30
    assert [round(s["y"], 3) for s in found] == pytest.approx([y0 + 0.02, y0 + 0.08, y0 + 0.41], abs=0.003)


def test_shelves_measures_clear_height_to_a_board_the_script_set_in_the_unit(scene, tmp_path):
    """A unit with two boards 40 cm apart, and a third board the script set between them as its own fixed body (a
    shelf added to a cabinet): the lower board's clear height ends at the added board, read from the scene map, and
    rows() leaves out an item too tall for it instead of standing it through the board."""
    boards = {"low": ((0.5, 0.02, 0.3), (0, 0.29, 0)), "top": ((0.5, 0.02, 0.3), (0, 0.69, 0)),
              "back": ((0.5, 0.7, 0.01), (0, 0.35, -0.155))}
    unit = scene.add_file(_glb(tmp_path / "unit.glb", boards), name="unit")
    scene.add_box((0.5, 0.02, 0.3), (0.0, 0.45, 0.0), name="added")             # underside at y 0.44
    low = next(s for s in scene.shelves(unit) if abs(s["y"] - 0.3) < 0.003)
    assert low["clear"] == pytest.approx(0.14, abs=0.005), low
    tall = _block(tmp_path, (0.06, 0.25, 0.06), "tall")
    report = scene.rows(unit, [[tall] * 2], low)
    assert report.placed == 0, report
    for b in scene.placed():
        lo, hi = _world_box(b)
        assert hi[1] <= 0.44 + 0.002, (b.name, lo, hi)


def test_shelves_measures_each_shelf_to_the_walls_around_it(scene, tmp_path):
    """A cabinet: two sides, a back, three shelves between them. Each shelf is found from wall to wall and back to
    front (not cut to the middle 80 % of the cabinet), and its walls are not part of it."""
    boxes = {"left": ((0.02, 1.0, 0.4), (-0.31, 0.5, 0)), "right": ((0.02, 1.0, 0.4), (0.31, 0.5, 0)),
             "back": ((0.6, 1.0, 0.01), (0, 0.5, -0.195))}
    boxes.update({f"s{k}": ((0.6, 0.02, 0.39), (0, y, 0.005)) for k, y in enumerate((0.09, 0.39, 0.69))})
    found = scene.shelves(scene.add_file(_glb(tmp_path / "cabinet.glb", boxes), name="cabinet"))
    found = [s for s in found if min(abs(s["y"] - y) for y in (0.1, 0.4, 0.7)) < 0.003]   # not the walls' bottom edges
    assert len(found) == 3, found
    for s in found:
        assert s["x"] == pytest.approx((-0.30, 0.30), abs=0.005), s                    # 0.60 m between the sides
        assert s["z"] == pytest.approx((-0.19, 0.20), abs=0.005), s                    # from the back to the front


def test_rows_moves_an_item_further_back_where_something_stands(scene, tmp_path):
    """A post in the lane: the can that would stand on it goes behind it, and is not left out."""
    boards = {"low": ((0.5, 0.02, 0.3), (0, 0.29, 0)), "top": ((0.5, 0.02, 0.3), (0, 0.69, 0)),
              "back": ((0.5, 0.7, 0.01), (0, 0.35, -0.155)), "post": ((0.04, 0.1, 0.04), (-0.21, 0.35, 0.044))}
    unit = scene.add_file(_glb(tmp_path / "unit.glb", boards), name="unit")
    shelf = next(s for s in scene.shelves(unit) if abs(s["y"] - 0.3) < 0.003)
    report = scene.rows(unit, [[_block(tmp_path, (0.06, 0.1, 0.06), "can")] * 2], shelf)
    assert report.placed == 2 and report.skipped == 0, report
    z = np.sort([b.pose[2, 3] for b in scene.placed()])[::-1]
    assert z[0] > 0.064 + 0.03 - 0.006 and z[1] < 0.024 - 0.03 + 0.006, z      # one before the post, the next behind
    assert np.allclose([b.pose[1, 3] for b in scene.placed()], 0.3, atol=0.002)          # all on the board


def test_shelves_and_rows_on_an_open_counter_top(scene, tmp_path):
    """A 4 cm counter top with nothing above it: one level, its top, open (clear inf), not its
    underside as a second level 40 mm "clear"; rows() lines items of any height up on it."""
    counter = scene.add_box((1.0, 0.04, 0.5), (0.0, 0.88, 0.0), name="counter")       # top at y 0.90
    levels = scene.shelves(counter)
    assert len(levels) == 1 and levels[0]["y"] == pytest.approx(0.90, abs=0.003) and levels[0]["clear"] == np.inf, levels
    can = _Item(_glb(tmp_path / "can.glb", {"can": ((0.066, 0.12, 0.066), (0, 0.06, 0))}), "test/can")
    assert scene.rows(counter, [[can] * 4] * 3, levels[0]).placed == 12


def test_rows_keeps_behind_an_object_another_helper_put_on_the_counter(scene, tmp_path):
    """A crate some other call put at the front of the counter, not on the counter as holder: rows() starts the
    lane behind it, as it does behind a fixed box."""
    counter = scene.add_box((1.0, 0.04, 0.5), (0.0, -0.02, 0.0), name="counter")      # top at y 0
    scene.add_file(_glb(tmp_path / "crate.glb", {"crate": ((0.2, 0.1, 0.1), (0, 0.05, 0))}), (-0.35, 0.0, 0.19),
                   name="crate", static=False)                                         # z 0.14..0.24, x -0.45..-0.25
    can = _Item(_glb(tmp_path / "can.glb", {"can": ((0.066, 0.12, 0.066), (0, 0.06, 0))}), "test/can")
    level = dict(y=0.0, x=(-0.5, 0.5), z=(-0.25, 0.25), clear=0.5)                    # as given, not read
    assert scene.rows(counter, [[can] * 3], level, side_margin=0.05).placed == 3
    for b in scene.placed():
        if b.name.startswith("can"):
            lo, hi = _world_box(b)
            assert hi[2] <= 0.14 + 0.002, (b.name, lo, hi)                             # behind the crate


def test_rows_keeps_tall_items_out_from_under_a_housing_on_the_back_wall(scene, tmp_path):
    """A box hanging from the back wall 8 cm above the shelf (a fridge's fan housing): a 6 cm can stands under it,
    a 12 cm one is set in front of it."""
    boards = {"low": ((0.3, 0.02, 0.3), (0, 0.29, 0)), "top": ((0.3, 0.02, 0.3), (0, 0.69, 0)),
              "back": ((0.3, 0.7, 0.01), (0, 0.35, -0.155)), "housing": ((0.3, 0.05, 0.1), (0, 0.405, -0.1))}
    unit = scene.add_file(_glb(tmp_path / "unit.glb", boards), name="unit")
    shelf = next(s for s in scene.shelves(unit, part=lambda n: n in ("low", "top")) if abs(s["y"] - 0.3) < 0.003)
    assert shelf["clear"] == pytest.approx(0.4, abs=0.005), shelf            # the housing is not a shelf
    low, tall = _block(tmp_path, (0.06, 0.06, 0.06), "low"), _block(tmp_path, (0.06, 0.12, 0.06), "tall")
    scene.rows(unit, [[low] * 4, [tall] * 4], shelf)
    p = np.array([b.pose[:3, 3] for b in scene.placed()])
    x = np.round(p[:, 0], 2)
    low_z, tall_z = p[x == x.min()][:, 2], p[x == x.max()][:, 2]
    assert len(low_z) == 4 and low_z.min() < -0.05 - 0.03 + 0.006, low_z      # the last one under the housing
    assert len(tall_z) == 2 and tall_z.min() >= -0.05 + 0.03 - 0.006, tall_z   # all in front of it


def test_shelves_and_rows_keep_off_rails_the_script_set_on_a_table(scene, tmp_path):
    """A checkout belt: a table, and two side rails added as their own boxes along its edges. The table's top is
    measured between the rails, not under them, and rows() keeps every item off them: the other fixed bodies count."""
    table = scene.add_file(_glb(tmp_path / "belt.glb", {"top": ((0.6, 0.02, 0.8), (0, 0.29, 0))}), name="belt")
    for side in (-1, 1):
        scene.add_box((0.02, 0.04, 0.8), (side * 0.29, 0.32, 0.0), name=f"rail_{side}")
    top = next(s for s in scene.shelves(table) if abs(s["y"] - 0.3) < 0.003)
    assert top["x"] == pytest.approx((-0.28, 0.28), abs=0.005), top                  # between the rails' inner faces
    can = _block(tmp_path, (0.06, 0.1, 0.06), "can")
    scene.rows(table, [[can] * 3] * 12, dict(top, clear=0.5))
    x = np.array([b.pose[0, 3] for b in scene.placed()])
    assert len(x) and (np.abs(x) + 0.03 <= 0.28 + 0.002).all(), x                     # none over a rail


def test_shelves_ends_a_door_bin_at_the_bar_over_its_edge(scene, tmp_path):
    """A door bin, one body of several parts: a floor, 3 cm walls, and the bar that holds bottles in, 5 mm wide along
    its left wall, 5 cm up. The floor is measured from the bar's inner face to the right wall, so a lane of 11 cm cans
    stands clear of the bar."""
    parts = {"floor": ((0.14, 0.006, 0.5), (0, 0.497, 0)),
             "wall_l": ((0.004, 0.03, 0.5), (-0.072, 0.515, 0)), "wall_r": ((0.004, 0.03, 0.5), (0.072, 0.515, 0)),
             "wall_b": ((0.14, 0.03, 0.004), (0, 0.515, -0.252)), "wall_f": ((0.14, 0.03, 0.004), (0, 0.515, 0.252)),
             "rail": ((0.005, 0.005, 0.5), (-0.0675, 0.5525, 0))}
    bin_ = scene.add_file(_glb(tmp_path / "bin.glb", parts), name="bin")
    floor = next(s for s in scene.shelves(bin_, min_area=0.005) if abs(s["y"] - 0.5) < 0.003)
    assert floor["x"] == pytest.approx((-0.065, 0.07), abs=0.004), floor            # from the bar to the wall
    can = _block(tmp_path, (0.07, 0.11, 0.07), "can")
    report = scene.rows(bin_, [[can] * 5], dict(floor, clear=0.3), side_margin=0.003)
    assert report.placed >= 5 and report.skipped == 0, report
    x = np.array([b.pose[0, 3] for b in scene.placed()])
    assert (x - 0.035 >= -0.065 - 0.002).all(), x                                   # clear of the rail's inner edge


def test_compartments_finds_each_pocket_and_fill_keeps_to_the_one_given(scene, tmp_path):
    tray = scene.add_boxes(tray_boxes((0.40, 0.05, 0.30), columns=4, rows=2), name="tray")
    pockets = scene.compartments(tray)
    assert len(pockets) == 8
    assert all(c["area"] == pytest.approx(0.092 * 0.141, rel=0.15) for c in pockets), [c["area"] for c in pockets]
    pick = pockets[5]
    assert scene.fill(tray, _balls(tmp_path, 3, r=0.012), region=pick).placed == 3
    for b in scene.placed():
        assert pick["x"][0] < b.pose[0, 3] < pick["x"][1] and pick["z"][0] < b.pose[2, 3] < pick["z"][1]


def test_compartments_finds_bins_of_different_depths_on_slats_and_no_wall_tops(scene, tmp_path):
    """Each pocket has its own floor: a deep bin and a shallow one side by side, the shallow one's floor made of
    slats 8 mm apart and stopping 1.6 cm short of the end wall, over a lower rail. The thick divider's top and the
    rim are no pockets."""
    wall = lambda size, centre: (size, centre)
    boxes = [wall((0.02, 0.2, 0.3), (-0.31, 0.1, 0)), wall((0.02, 0.2, 0.3), (0.31, 0.1, 0)),         # end walls
             wall((0.64, 0.2, 0.02), (0, 0.1, -0.16)), wall((0.64, 0.2, 0.02), (0, 0.1, 0.16)),       # long walls
             wall((0.04, 0.2, 0.3), (0.0, 0.1, 0)),                                                   # divider, 4 cm
             wall((0.28, 0.02, 0.3), (-0.16, 0.01, 0)),                                               # deep floor
             wall((0.26, 0.02, 0.3), (0.16, 0.01, 0))]                                                # a rail under
    boxes += [wall((0.264, 0.01, 0.052), (0.152, 0.105, z)) for z in (-0.12, -0.06, 0.0, 0.06, 0.12)]   # slats at 0.11
    bins = scene.add_boxes(boxes, name="bins")
    found = scene.compartments(bins)
    assert len(found) == 2, found
    deep, shallow = found
    assert abs(deep["floor"] - 0.02) < 0.006 and abs(shallow["floor"] - 0.11) < 0.006, found
    assert deep["x"][1] <= -0.01 and shallow["x"][0] >= 0.01, found
    assert shallow["z"][1] - shallow["z"][0] > 0.27, found                  # one floor across the slats' gaps
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.05, 0.03, 0.05), (0, 0.015, 0))}), "test/block")
    assert scene.fill(bins, [block] * 3, region=shallow).placed == 3
    for b in scene.placed():
        assert b.pose[0, 3] > 0.02 and b.pose[1, 3] > 0.10, b.pose[:3, 3]


def test_fill_heaps_a_pocket_to_a_level_top_set_from_its_own_floor_and_walls(scene, tmp_path):
    """fill(region=): a pocket is heaped to a level top, 1.5 item heights over the highest point of its own floor or
    its lowest wall where that is higher. A raked bin (a floor of 5 mm steps rising to the back, a low front lip)
    takes several layers at its deep front and one at the back; a pocket behind a low divider is heaped over it; a
    level, deep pocket fills to its walls."""
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.05, 0.03, 0.05), (0, 0.015, 0))}), "test/block")
    top = 0.02 + 1.5 * 0.03 + 0.012                                          # over a floor at 0.02
    low = scene.add_boxes([((0.02, 0.2, 0.3), (-0.21, 0.1, 0)), ((0.02, 0.2, 0.3), (0.21, 0.1, 0)),
                           ((0.44, 0.2, 0.02), (0, 0.1, -0.16)), ((0.44, 0.2, 0.02), (0, 0.1, 0.16)),
                           ((0.02, 0.06, 0.3), (0, 0.03, 0)), ((0.4, 0.02, 0.3), (0, 0.01, 0))], name="low_divider")
    left, right = scene.compartments(low)
    assert abs(left["depth"] - 0.04) < 0.006, left                           # the divider, 4 cm over the floor
    r = scene.fill(low, [block] * 60, region=left)
    assert 18 < r.placed < 60 and r.notes[0].startswith(f"{60 - r.placed} skipped: over the compartment's level top"), r
    ys = [b.pose[1, 3] + 0.03 for b in scene.placed()]
    assert 0.06 < max(ys) <= top + 0.006, sorted(ys)[-3:]                    # over the divider, under the level top
    assert all(b.pose[0, 3] < 0 for b in scene.placed())                     # and none in the next pocket
    n = len(scene.placed())
    steps = [((0.3, 0.02 + 0.005 * k, 0.02), (1.0, (0.02 + 0.005 * k) / 2, 0.14 - 0.02 * k)) for k in range(15)]
    raked = scene.add_boxes(steps + [((0.02, 0.3, 0.34), (0.84, 0.15, 0)), ((0.02, 0.3, 0.34), (1.16, 0.15, 0)),
                                     ((0.34, 0.3, 0.02), (1.0, 0.15, -0.16)),                      # back wall
                                     ((0.34, 0.10, 0.02), (1.0, 0.05, 0.16))], name="raked")        # front lip, 10 cm
    (bin_,) = scene.compartments(raked)
    assert abs(bin_["depth"] - 0.08) < 0.008, bin_                           # the lip over the floor at its foot
    assert scene.fill(raked, [block] * 200, region=bin_).placed >= 60
    mine = scene.placed()[n:]
    level = 0.09 + 1.5 * 0.03 + 0.012                                        # the floor's highest step is at 0.09
    assert max(b.pose[1, 3] + 0.03 for b in mine) <= level + 0.01, max(b.pose[1, 3] for b in mine)
    front, back = [b for b in mine if b.pose[2, 3] > 0.06], [b for b in mine if b.pose[2, 3] < -0.08]
    assert max(b.pose[1, 3] for b in front) > 0.02 + 2 * 0.03 - 0.005, sorted(b.pose[1, 3] for b in front)[-3:]  # 3 deep
    assert back and max(b.pose[1, 3] for b in back) < 0.09 + 0.03, [b.pose[:3, 3] for b in back]   # one layer behind
    n = len(scene.placed())
    deep = scene.add_boxes([((0.02, 0.14, 0.24), (1.89, 0.07, 0)), ((0.02, 0.14, 0.24), (2.11, 0.07, 0)),
                            ((0.24, 0.14, 0.02), (2.0, 0.07, -0.11)), ((0.24, 0.14, 0.02), (2.0, 0.07, 0.11)),
                            ((0.2, 0.02, 0.2), (2.0, 0.01, 0))], name="deep")
    (pocket,) = scene.compartments(deep)
    scene.fill(deep, [block] * 100, region=pocket)
    ys = [b.pose[1, 3] + 0.03 for b in scene.placed()[n:]]
    assert top + 0.01 < max(ys) <= 0.14 + 0.006, sorted(ys)[-3:]             # to its walls, 14 cm: over 1.5 blocks


def test_fill_heap_sets_the_level_top_and_a_shelf_over_the_bin_still_counts(scene, tmp_path):
    """fill(region=, heap=): "neat", "piled", "overpiled" or a number of item heights over the floor's highest point:
    each holds more than the one before. Whatever the setting, the scene map's room overhead holds: under a shelf
    (another fixed thing) the bin fills up to the shelf's underside, not to the level top."""
    block = _Item(_glb(tmp_path / "block.glb", {"block": ((0.05, 0.03, 0.05), (0, 0.015, 0))}), "test/block")

    def raked(x, name):
        steps = [((0.3, 0.02 + 0.005 * k, 0.02), (x, (0.02 + 0.005 * k) / 2, 0.14 - 0.02 * k)) for k in range(15)]
        return scene.add_boxes(steps + [((0.02, 0.4, 0.34), (x - 0.16, 0.2, 0)), ((0.02, 0.4, 0.34), (x + 0.16, 0.2, 0)),
                                        ((0.34, 0.4, 0.02), (x, 0.2, -0.16)), ((0.34, 0.10, 0.02), (x, 0.05, 0.16))],
                               name=name)

    counts, tops = [], []
    for k, heap in enumerate(("neat", "piled", 2, "overpiled")):
        n = len(scene.placed())
        holder = raked(float(k), f"raked_{k}")
        (bin_,) = scene.compartments(holder)
        counts.append(scene.fill(holder, [block] * 400, region=bin_, heap=heap).placed)
        tops.append(max(b.pose[1, 3] + 0.03 for b in scene.placed()[n:]))
        level = 0.09 + {"neat": 1.0, "piled": 1.5, "overpiled": 3.0}.get(heap, heap) * 0.03 + 0.012
        assert tops[-1] <= level + 0.01, (heap, tops[-1], level)
    assert counts == sorted(counts) and len(set(counts)) == 4, counts
    with pytest.raises(ValueError, match="heap="):
        scene.fill(holder, [block], region=bin_, heap="full")
    n = len(scene.placed())
    under = raked(5.0, "under_a_shelf")
    scene.add_box((0.5, 0.02, 0.5), (5.0, 0.13, 0), name="shelf")            # its underside at 0.12
    (bin_,) = scene.compartments(under)
    r = scene.fill(under, [block] * 400, region=bin_, heap="overpiled")
    mine = scene.placed()[n:]
    assert 0 < r.placed < counts[0] and max(b.pose[1, 3] + 0.03 for b in mine) <= 0.12, (r, counts)


def test_compartments_sees_an_organiser_set_in_the_drawer(scene, tmp_path):
    """A drawer, and a cutlery organiser the script set in it as its own fixed body: the drawer's pockets are the
    organiser's, read from the scene map like every other helper, not one pocket of the drawer's bare floor."""
    drawer = scene.add_file(_glb(tmp_path / "drawer.glb", _drawer("drawer", 0.0, w=0.42, d=0.32, h=0.10)), name="drawer")
    scene.add_boxes(tray_boxes((0.40, 0.05, 0.30), columns=4, rows=2), (0.0, 0.008, 0.0), name="organiser")
    pockets = scene.compartments(drawer)
    assert len(pockets) == 8, [(c["x"], c["z"], c["area"]) for c in pockets]
    assert all(c["area"] == pytest.approx(0.092 * 0.141, rel=0.2) for c in pockets), [c["area"] for c in pockets]
    pick = pockets[5]
    assert scene.fill(drawer, _balls(tmp_path, 3, r=0.012), region=pick).placed == 3
    for b in scene.placed():
        assert pick["x"][0] < b.pose[0, 3] < pick["x"][1] and pick["z"][0] < b.pose[2, 3] < pick["z"][1]


def test_fill_fills_a_holder_that_can_move(scene, tmp_path):
    """A lidded box added as a holder that physics moves (static=False: a food box, a tote carried away), filled
    under its lid (`part=` its body): the box itself is not an object standing on its own floor up to its lid."""
    parts = _drawer("box", 0.0) | {"box_lid": ((0.316, 0.008, 0.316), (0.0, 0.124, 0.0))}
    box = scene.add_file(_glb(tmp_path / "box.glb", parts), name="box", static=False)
    report = scene.fill(box, _balls(tmp_path, 8), part=lambda n: not n.endswith("_lid"))
    assert report.placed == 8, report
    for b in scene.placed():
        assert b.pose[1, 3] + 0.02 < 0.12, b.name                               # under the lid


def test_pour_drops_items_into_the_holder_and_they_come_to_rest_inside(scene, tmp_path):
    tote = scene.add_file(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0, w=0.3, d=0.3, h=0.2)), name="tote")
    report = scene.pour(tote, [_block(tmp_path, (0.05, 0.05, 0.05))] * 10)
    assert report.placed == 10, report
    for b in scene.placed():
        x, y, z = b.pose[:3, 3]
        assert abs(x) < 0.15 and abs(z) < 0.15 and 0.0 < y < 0.2, (b.name, x, y, z)
    # Poured on the stage's own physics, the one settle() uses: a heap at rest here is at rest there.
    assert scene.settle(seconds=0.5)["max_moved"] < 0.005


def test_pour_starts_an_item_above_the_middle_of_a_flat_one(scene, tmp_path, caplog):
    """A book, then a small item over its middle, in one call: no corner of the book is under it, its top is."""
    table = scene.add_box((1.0, 0.02, 1.0), (0, 0.49, 0), name="table")         # its top at y = 0.5
    items = [_block(tmp_path, (0.24, 0.04, 0.30), "book"), _block(tmp_path, (0.04, 0.04, 0.04), "small")]
    with caplog.at_level("WARNING"):
        report = scene.pour(table, items, region=(-0.3, 0.3, -0.3, 0.3), spread=0.0, drop_height=0.01, orientation="upright")
    assert "inside each other" not in caplog.text
    assert report.placed == 2, report
    book, small = scene.placed()
    assert abs(book.pose[1, 3] - 0.5) < 0.003 and abs(small.pose[1, 3] - 0.54) < 0.005, (book.pose, small.pose)


def test_pour_keeps_what_an_item_near_the_region_rests_on(scene, tmp_path):
    """A plank reaching near the region, on a block that is not: the block holds it up during the pour."""
    table = scene.add_box((3.0, 0.02, 1.0), (0, 0.49, 0), name="table")
    scene.stack(table, [_block(tmp_path, (0.10, 0.10, 0.10), "under")], (0.80, 0.0))
    scene.stack(table, [_block(tmp_path, (0.50, 0.02, 0.08), "plank")], (0.80, 0.0))
    before = [b.pose.copy() for b in scene.placed()]
    scene.pour(table, [_block(tmp_path, (0.04, 0.04, 0.04), "small")] * 2, region=(-0.05, 0.10, -0.1, 0.1), drop_height=0.02)
    for b, was in zip(scene.placed(), before):
        assert np.linalg.norm(b.pose[:3, 3] - was[:3, 3]) < 0.005, (b.name, was[:3, 3], b.pose[:3, 3])


def test_pour_under_a_table_leaves_what_stands_on_it(scene, tmp_path):
    """Pouring on the floor under a table: what stands on the table is neither part of the heap nor shaken."""
    floor = scene.add_box((2.0, 0.02, 2.0), (0, -0.01, 0), name="floor")
    table = scene.add_box((0.8, 0.02, 0.8), (0, 0.49, 0), name="table")
    scene.stack(table, [_block(tmp_path, (0.30, 0.05, 0.30), "above")], (0.0, 0.0))
    above = scene.placed()[0]
    was = above.pose.copy()
    report = scene.pour(floor, [_block(tmp_path, (0.05, 0.05, 0.05), "small")] * 4, region=(-0.1, 0.1, -0.1, 0.1),
                        drop_height=0.05)
    assert report.placed == 4, report
    assert np.array_equal(above.pose, was)


def test_pour_says_what_it_knocked_off_and_check_reports_it(scene, tmp_path):
    """A poured can on the table's edge, then a heavy block poured on it: the can goes over the edge. Its place stays
    the one it had, so check() names it."""
    table = scene.add_box((0.4, 0.02, 0.4), (0, 0.49, 0), name="table")
    scene.pour(table, [_block(tmp_path, (0.04, 0.04, 0.04), "light")], region=(0.155, 0.198, -0.025, 0.025),
               drop_height=0.005, orientation="upright")
    light = scene.placed()[0]
    assert light.pose[1, 3] == pytest.approx(0.5, abs=0.003)
    report = scene.pour(table, [_block(tmp_path, (0.12, 0.12, 0.12), "big")] * 4, region=(0.0, 0.2, -0.1, 0.1),
                        drop_height=0.25)
    assert light.pose[1, 3] < 0.4, light.pose                                # the seed's pour does push it over
    assert any(light.name in n and "knocked off" in n for n in report.notes), report.notes
    assert light.name in scene.check()["failed"]


def test_pour_starts_items_under_an_object_another_helper_put_over_the_holder(scene, tmp_path):
    """A board some other call laid over a tote, on two stands beside it, its underside 30 cm up: pour() starts its
    items under the board (the scene's map has every placed object), so they come to rest in the tote, not on it."""
    tote = scene.add_file(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0, w=0.3, d=0.3, h=0.2)), name="tote")
    for x in (-0.24, 0.24):
        scene.add_box((0.02, 0.30, 0.40), (x, 0.15, 0.0), name="stand")
    scene.add_file(_glb(tmp_path / "board.glb", {"board": ((0.52, 0.01, 0.40), (0, 0.005, 0))}), (0.0, 0.30, 0.0),
                   name="board", static=False)
    report = scene.pour(tote, [_block(tmp_path, (0.05, 0.05, 0.05))] * 6)
    assert report.placed == 6, report
    for b in scene.placed():
        if b.name.startswith("block"):
            assert b.pose[1, 3] < 0.2, (b.name, b.pose[:3, 3])                # in the tote, under the board


def test_pour_and_settle_share_one_simulation_of_the_stage(scene, tmp_path, monkeypatch):
    from generator_jukebox import usd_physics

    built = []
    real = usd_physics.mujoco_from_stage
    monkeypatch.setattr(usd_physics, "mujoco_from_stage", lambda *a, **k: built.append(k) or real(*a, **k))
    tote = scene.add_file(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0, w=0.3, d=0.3, h=0.2)), name="tote")
    scene.pour(tote, [_block(tmp_path, (0.05, 0.05, 0.05))] * 6, batch=2)
    assert len(built) == 1, built                                           # one model for the three batches
    scene.settle(seconds=0.2)
    assert len(built) == 2
    with pytest.warns(DeprecationWarning, match=r"pour\(friction=, rolling=\) has no effect"):
        scene.pour(tote, [_block(tmp_path, (0.04, 0.04, 0.04), "small")], friction=0.3, rolling=0.01)


def test_an_item_pour_leaves_out_is_not_in_the_saved_scene(scene, tmp_path):
    tote = scene.add_file(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0, w=0.3, d=0.3, h=0.2)), name="tote")
    from pxr import Usd

    wide = _block(tmp_path, (0.5, 0.5, 0.5), "crate")                        # wider than the tote: no room to pour it
    report = scene.pour(tote, [_block(tmp_path, (0.05, 0.05, 0.05))] * 3 + [wide])
    assert report.placed == 3 and report.skipped == 1 and "no room" in report.notes[0], report
    assert len(scene.placed()) == 3
    scene.save(tmp_path / "poured.usda")
    assert len(_placed_prims(Usd.Stage.Open(str(tmp_path / "poured.usda")))) == 3
    more = scene.pour(tote, [_block(tmp_path, (0.04, 0.04, 0.04), "small")] * 2)      # a second pour, stage already there
    assert more.placed == 2 and len(scene.placed()) == 5
    for b in scene.placed():
        assert abs(b.pose[0, 3]) < 0.15 and abs(b.pose[2, 3]) < 0.15 and 0.0 < b.pose[1, 3] < 0.2, b.name


def test_pour_says_when_the_stage_cannot_be_simulated(scene, tmp_path):
    tote = scene.add_file(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0, w=0.3, d=0.3, h=0.2)), name="tote")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene.to_stage(stage, "/World/Setup", physics=False)
    with pytest.raises(RuntimeError, match="pour: the scene's stage was written by to_stage\\(physics=False"):
        scene.pour(tote, [_block(tmp_path, (0.05, 0.05, 0.05))])
    assert not scene.placed()                                               # and nothing was added to the scene


def test_palletize_builds_layers_inside_the_deck(scene, tmp_path):
    pallet = scene.add_box((1.2, 0.14, 0.8), (0, 0.07, 0), name="pallet")
    report = scene.palletize(pallet, [_block(tmp_path, (0.38, 0.25, 0.38), "carton")] * 12, height_limit=0.6)
    assert report.placed == 12, report
    p = np.array([b.pose[:3, 3] for b in scene.placed()])
    assert sorted(set(np.round(p[:, 1], 2))) == [0.14, 0.39]                 # two layers of six
    assert np.abs(p[:, 0]).max() < 0.6 - 0.19 + 0.002 and np.abs(p[:, 2]).max() < 0.4 - 0.19 + 0.002


# -- the examples and the tools around them -----------------------------------------------------------------------
EXAMPLES = sorted(p for p in (ROOT / "examples").rglob("*.py") if "robots" not in p.parts)  # robots: on a saved scene


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_every_example_parses_fails_when_too_few_pass_and_saves_last(path):
    text = path.read_text()
    tree = ast.parse(text)
    assert "MIN_PASSED" in text and "sys.exit(" in text, "an example must be able to fail"
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    saves = [n.lineno for n in calls if n.func.attr == "save" and getattr(n.func.value, "id", "") == "scene"]
    assert saves, "the last step of a jukebox script is scene.save(path)"
    helpers = {"fill", "scatter", "stack", "rows", "slots", "palletize", "hang", "pour", "settle", "check"}
    later = [n.lineno for n in calls if n.func.attr in helpers and getattr(n.func.value, "id", "") == "scene"
             and n.lineno > max(saves)]
    assert not later, f"scene helpers after the last scene.save(): lines {later}"


def test_the_tools_agree_with_the_examples_and_the_skill():
    assert len(EXAMPLES) >= 19
    run_all = (ROOT / "tools" / "stage_checks" / "run_all.sh").read_text()
    assert 'find "$J/examples" -name "*.py"' in run_all and "exit $failed" in run_all     # every example, and it can fail
    skill = ROOT / ".claude" / "skills" / "jukebox-scene" / "scripts" / "render_stage.py"
    assert skill.read_text() == (ROOT / "tools" / "stage_checks" / "render_stage.py").read_text()


# -- a user's own file, in the convention it was written in --------------------------------------------------------
def _user_containers():
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_user_containers", ROOT / "tools" / "validation" / "make_user_containers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name, how", [("tote_cm.obj", dict(units="cm")), ("tote_mm.stl", dict(units="mm")),
                                       ("tote.glb", {}), ("tote_zup_cm.usda", {}),
                                       ("tote_scale.obj", dict(units=0.01))])
def test_a_users_file_comes_in_upright_and_in_metres(scene, tmp_path, name, how):
    """The same tote written as OBJ in centimetres, STL in millimetres, GLB, and USD with Z up in centimetres (USD
    says its own axis and unit; the others are told): each comes in Y up, in metres, and takes the same fill."""
    make = _user_containers()
    tote = make.tote()
    write = {"obj": make.write_obj_cm, "stl": make.write_stl_mm, "glb": make.write_glb, "usda": make.write_usd_zup_cm}
    write[name.rsplit(".", 1)[1]](tote, tmp_path / name)
    body = scene.add_file(tmp_path / name, position=(1.0, 0.5, -2.0), **how)
    pts = body.mesh(visual=True)[0]
    want_lo, want_hi = tote.bounds + np.array([1.0, 0.5, -2.0])
    assert pts.min(0) == pytest.approx(want_lo, abs=0.002) and pts.max(0) == pytest.approx(want_hi, abs=0.002)
    assert scene.fill(body, _balls(tmp_path, 10, r=0.03)).placed == 10
    for b in scene.placed():
        x, y, z = b.pose[:3, 3] - (1.0, 0.5, -2.0)
        assert abs(x) < 0.28 and abs(z) < 0.18 and y == pytest.approx(0.01, abs=0.003), (x, y, z)   # on its floor


def test_a_file_that_cannot_be_read_says_so(scene, tmp_path):
    (tmp_path / "notes.txt").write_text("not a model")
    with pytest.raises(ValueError, match="notes.txt: not a 3D file this reads"):
        scene.add_file(tmp_path / "notes.txt")
    with pytest.raises(FileNotFoundError, match="no file at"):
        scene.add_file(tmp_path / "missing.glb")


def test_check_explains_fragile_items_only_when_it_is_cheap_or_asked(scene, tmp_path, monkeypatch):
    """A thin post tips at a bump. Which way it is thrown takes four more simulations: run in a small scene, left out
    above EXPLAIN_UP_TO objects or with explain=False, and the verdict is the same either way."""
    from generator_jukebox import place

    table = scene.add_box((0.6, 0.02, 0.6), (0, -0.01, 0), name="table")
    assert scene.stack(table, [_block(tmp_path, (0.02, 0.3, 0.02), "post")], (0.0, 0.0)).placed == 1
    scene.settle(seconds=0.5)
    post = scene.placed()[0]
    standing = post.pose.copy()

    def check(**kw):                                                        # each time from the post standing
        post.pose[:] = standing
        scene._stage_poses_in()
        return scene.check(**kw)["failed"]["post_1"]
    told = check()
    assert told.startswith("after a bump: turned") and "worst when thrown" in told
    assert abs(post.pose[1, 1]) < 0.5                                       # kept as the bump left it: lying down
    plain = check(explain=False)
    assert plain.startswith("after a bump: turned") and "worst when thrown" not in plain
    monkeypatch.setattr(place, "EXPLAIN_UP_TO", 0)
    assert "worst when thrown" not in check()
    assert "worst when thrown" in check(explain=True)


# -- hang, slots, turned holders, deprecated calls ------------------------------------------------------------------
@pytest.mark.parametrize("yaw", [0, 90])
def test_hang_puts_items_on_hooks_on_the_face_of_a_wall_however_it_is_turned(scene, tmp_path, yaw):
    """A hammer shape (a head wider than its handle) hangs by its head on two hooks, flat against the wall's face;
    the hooks hold it through a settle. The face is found from the wall's geometry, so a turned wall works."""
    wall = scene.add_file(_glb(tmp_path / "wall.glb", {"wall": ((1.0, 1.0, 0.02), (0, 1.0, 0))}), yaw_deg=yaw, name="wall")
    hammer = _Item(_glb(tmp_path / "hammer.glb", {"handle": ((0.03, 0.25, 0.02), (0, 0.125, 0)),
                                                  "head": ((0.12, 0.04, 0.03), (0, 0.27, 0))}), "test/hammer")
    report = scene.hang(wall, [hammer] * 3)
    assert report.placed == 3 and report.notes[0] == "plain face: hooks anywhere", report
    out, along = (2, 0) if yaw == 0 else (0, 2)                               # the face looks along +Z, or +X when turned
    p = np.array([b.pose[:3, 3] for b in scene.placed()])
    assert p[:, out] == pytest.approx(0.026, abs=0.004)                       # just off the face (the wall is 2 cm thick)
    assert np.ptp(p[:, 1]) < 0.002 and np.abs(np.diff(p[:, along])).min() > 0.12     # one row, heads not touching
    assert scene.settle(seconds=1.0)["max_moved"] < 0.02
    assert scene.hang_check() == {"held": ["hammer_1", "hammer_2", "hammer_3"], "failed": {}}
    plain = _block(tmp_path, (0.05, 0.2, 0.02), "bar")                        # nothing to hang it by
    report = scene.hang(wall, [plain])
    assert report.placed == 0 and "no hole, gap or narrowing" in report.notes[-1], report


def test_hang_keeps_off_what_stands_in_front_of_the_board_now(scene, tmp_path):
    """hang() reads what is in front of the face at each call: a crate stack another call put in front of the left
    half of the wall, and a shelf added after a first hang(), keep the hammers out from behind them."""
    wall = scene.add_file(_glb(tmp_path / "wall.glb", {"wall": ((1.0, 1.0, 0.02), (0, 1.0, 0))}), name="wall")
    hammer = _Item(_glb(tmp_path / "hammer.glb", {"handle": ((0.03, 0.25, 0.02), (0, 0.125, 0)),
                                                  "head": ((0.12, 0.04, 0.03), (0, 0.27, 0))}), "test/hammer")
    scene.add_file(_glb(tmp_path / "crates.glb", {"crates": ((0.5, 1.0, 0.1), (0, 0.5, 0))}), (-0.25, 0.5, 0.07),
                   name="crates", static=False)                                # x -0.5..0, in front of the face
    assert scene.hang(wall, [hammer] * 2).placed == 2
    scene.add_box((0.5, 0.02, 0.1), (0.25, 1.0, 0.06), name="shelf")           # x 0..0.5, y 0.99..1.01, under row 1
    assert scene.hang(wall, [hammer] * 2).placed == 2
    for b in scene.placed():
        if b.name.startswith("hammer"):
            lo, hi = _world_box(b)
            assert lo[0] > 0.0, (b.name, lo, hi)                                # not behind the crates
            assert hi[1] < 0.99 or lo[1] > 1.01, (b.name, lo, hi)               # not behind the shelf


def test_slots_stands_plates_between_the_tines_of_a_rack(scene, tmp_path):
    import trimesh

    wires = {f"floor_{k}": ((0.5, 0.004, 0.004), (0, 0.002, -0.2 + 0.05 * k)) for k in range(9)}
    tines = [-0.175 + 0.05 * k for k in range(8)]
    wires |= {f"tine_{k}_{i}": ((0.004, 0.08, 0.004), (x, 0.04, z)) for k, z in enumerate(tines) for i, x in enumerate((-0.15, 0.0, 0.15))}
    wires |= {"frame_l": ((0.004, 0.004, 0.45), (-0.25, 0.002, 0)), "frame_r": ((0.004, 0.004, 0.45), (0.25, 0.002, 0))}
    rack = scene.add_file(_glb(tmp_path / "rack.glb", wires), name="rack")
    disc = trimesh.creation.cylinder(0.11, 0.012, sections=32)               # a plate on its edge: 22 cm, 12 mm thick
    disc.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    disc.export(tmp_path / "plate.glb")
    report = scene.slots(rack, [_Item(tmp_path / "plate.glb", "test/plate")] * 5)
    assert report.placed == 5 and "slots found from the rack's wires" in report.notes[0], report
    p = np.array([b.pose[:3, 3] for b in scene.placed()])
    assert p[:, 1] == pytest.approx(0.11 + 0.004, abs=0.004)                 # its edge on the floor wires
    z = np.sort(p[:, 2])
    assert np.diff(z).min() > 0.012 + 0.002                                   # no two plates in one place
    assert all(np.abs(z - t).min() > 0.006 + 0.002 for t in tines), z        # and none on a tine


def test_slots_skips_slots_something_is_already_in(scene, tmp_path):
    """A second slots() call fills other gaps, not the ones the first call's plates are in, and a gap where a block
    another call put stands is skipped."""
    import trimesh

    wires = {f"floor_{k}": ((0.5, 0.004, 0.004), (0, 0.002, -0.2 + 0.05 * k)) for k in range(9)}
    tines = [-0.175 + 0.05 * k for k in range(8)]
    wires |= {f"tine_{k}_{i}": ((0.004, 0.08, 0.004), (x, 0.04, z)) for k, z in enumerate(tines) for i, x in enumerate((-0.15, 0.0, 0.15))}
    rack = scene.add_file(_glb(tmp_path / "rack.glb", wires), name="rack")
    disc = trimesh.creation.cylinder(0.11, 0.012, sections=32)
    disc.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    disc.export(tmp_path / "plate.glb")
    plate = _Item(tmp_path / "plate.glb", "test/plate")
    first = scene.slots(rack, [plate] * 3)
    scene.add_file(_glb(tmp_path / "block.glb", {"block": ((0.1, 0.1, 0.02), (0, 0.05, 0))}), (0.0, 0.006, -0.05),
                   name="block", static=False)                                  # in the gap between tines 2 and 3
    second = scene.slots(rack, [plate] * 3)
    assert first.placed == 3 and second.placed == 3, (first, second)
    z = np.sort([b.pose[2, 3] for b in scene.placed() if b.name.startswith("plate")])
    assert np.diff(z).min() > 0.012 + 0.002, z                                  # six plates, six gaps
    assert np.abs(z + 0.05).min() > 0.02, z                                     # none in the block's gap


def test_shelves_takes_any_turn(scene, tmp_path):
    boards = {"low": ((0.5, 0.02, 0.3), (0, 0.29, 0)), "high": ((0.5, 0.02, 0.3), (0, 0.69, 0))}
    unit = _glb(tmp_path / "unit.glb", boards)
    turned = scene.shelves(scene.add_file(unit, yaw_deg=90, name="quarter"))
    assert [round(s["y"], 2) for s in turned] == [0.3, 0.7]
    assert all(s["x"][1] - s["x"][0] < s["z"][1] - s["z"][0] for s in turned)        # the long side now along z
    skew = scene.shelves(scene.add_file(unit, yaw_deg=30, position=(2, 0, 0), name="skew"))
    assert [round(s["y"], 2) for s in skew] == [0.3, 0.7]                          # the box around each board:
    w = 0.5 * math.cos(math.radians(30)) + 0.3 * math.sin(math.radians(30))         # along x
    assert all(abs((s["x"][1] - s["x"][0]) - w) < 0.02 for s in skew), skew


def test_deprecated_calls_say_so(scene, tmp_path):
    from fakes import Client

    from generator_jukebox import Client as RealClient

    table = scene.add_box((0.4, 0.02, 0.4), (0, -0.01, 0), name="table")
    scene.stack(table, [_block(tmp_path)], (0.0, 0.0))
    with pytest.warns(DeprecationWarning, match='engine="auto" is deprecated'):
        scene.settle(seconds=0.1, engine="auto")
    with pytest.warns(DeprecationWarning, match=r"settle\(friction=, rolling=\) has no effect"):
        scene.settle(seconds=0.1, friction=0.6, rolling=0.002)
    pc = RealClient(api_key="k", base_url="https://example.invalid/v1/jukebox", check_server=False, retries=0)
    with pytest.warns(DeprecationWarning, match="Client.fill is deprecated since 1.0"):
        try:
            pc.fill("a/b", [])
        except Exception:                                                     # no service here: only the warning matters
            pass
    assert Client is not RealClient


def test_the_same_scene_twice_writes_the_same_scene_json(tmp_path):
    """Ids in scene.json come from the scene's name, seed and body names, not from chance: two runs, one file."""
    import json

    from fakes import Client

    from generator_jukebox.place import Scene

    def run(folder, seed):
        folder.mkdir()
        scene = Scene(Client(), assets=tmp_path / "assets", res=0.004, seed=seed, name="twice")
        table = scene.add_box((0.6, 0.02, 0.4), (0, -0.01, 0), name="table")
        assert scene.scatter(table, [_block(tmp_path)] * 3, (-0.25, 0.25, -0.15, 0.15)).placed == 3
        scene.save(folder / "scene.usda")
        return json.loads((folder / "scene.scene.json").read_text())

    first, again, other = run(tmp_path / "a", 1), run(tmp_path / "b", 1), run(tmp_path / "c", 2)
    assert first == again and len(first["instances"]) == 3
    assert {i["id"] for i in first["instances"]}.isdisjoint(i["id"] for i in other["instances"])
    assert len({i["id"] for i in first["instances"]}) == 3


def test_the_scene_json_save_and_to_app_write_is_one_the_app_accepts(tmp_path):
    """The mini-scenes app refuses a whole file for one field it does not know (Ajv, additionalProperties false):
    save()'s <name>.scene.json and to_app()'s scene.json are checked against its schema (tests/app_scene_schema.py).
    What the app cannot show (a box) is reported by save() and to_app(), never written into the file."""
    import json

    jsonschema = pytest.importorskip("jsonschema")
    from app_scene_schema import SCENE
    from fakes import Client

    from generator_jukebox.place import Scene

    scene = Scene(Client(), assets=tmp_path / "assets", res=0.004, seed=1, name="app")
    table = scene.add_box((0.6, 0.02, 0.4), (0, -0.01, 0), name="table")         # a box: no generator in the app
    assert scene.scatter(table, [_block(tmp_path)] * 3, (-0.25, 0.25, -0.15, 0.15)).placed == 3
    saved = scene.save(tmp_path / "s" / "app.usda")
    doc = json.loads(Path(saved["scene_json"]).read_text())
    jsonschema.validate(doc, SCENE)
    assert len(doc["instances"]) == 3 and [x["name"] for x in saved["left_out"]] == ["table"]
    app = scene.to_app(tmp_path / "App.usd")
    jsonschema.validate(json.loads(Path(app["scene_json"]).read_text()), SCENE)


def test_to_stage_wants_metres_and_says_so_on_a_stage_that_says_nothing(scene, tmp_path):
    from pxr import Usd, UsdGeom

    table = scene.add_box((0.6, 0.02, 0.4), (0, -0.01, 0), name="table")
    scene.scatter(table, [_block(tmp_path)], (-0.2, 0.2, -0.1, 0.1))
    bare = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(bare, UsdGeom.Tokens.z)
    scene.to_stage(bare)
    assert bare.HasAuthoredMetadata(UsdGeom.Tokens.metersPerUnit) and UsdGeom.GetStageMetersPerUnit(bare) == 1.0
    cm = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(cm, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(cm, 0.01)
    with pytest.raises(ValueError, match="expects a stage in metres .* this one says 0.01"):
        scene.to_stage(cm)


def test_fill_flat_lays_books_on_their_largest_face_and_stacks_what_finds_no_floor(scene, tmp_path):
    box = scene.add_file(_glb(tmp_path / "carton.glb", _drawer("carton", 0.0, w=0.32, d=0.24, h=0.15)), name="carton")
    book = _block(tmp_path, (0.13, 0.19, 0.03), name="book")                # standing as made: 19 cm tall, 3 cm thick
    assert scene.fill(box, [book], arrange="heap").placed == 0              # as made it is taller than the rim
    report = scene.fill(box, [book] * 3, rotations="flat", min_support=0.4)
    assert report.placed == 3, report
    bodies = [b for b in scene.placed() if b.name.startswith("book")]
    for b in bodies:                                                        # its thin axis (own z) now points up
        assert abs(abs(b.pose[1, 2]) - 1.0) < 1e-6, b.pose
    heights = sorted(round(float(b.pose[1, 3]), 3) for b in bodies)
    assert heights[0] == heights[1] < heights[2], heights                   # two side by side, the third on them


def test_release_frees_a_filled_holder_and_check_reports_it(scene, tmp_path):
    from pxr import Usd, UsdPhysics

    table = scene.add_box((0.8, 0.02, 0.8), (0.0, -0.01, 0.0), name="table")
    item = _Item(_glb(tmp_path / "tote.glb", _drawer("tote", 0.0, w=0.2, d=0.2, h=0.1)), "test/tote")
    item.usd_mass = 2.5                                                     # the registry's files carry a mass
    tote = scene.add(item, name="tote")
    assert scene.fill(tote, [_block(tmp_path, (0.05, 0.05, 0.05))] * 4).placed == 4
    with pytest.raises(ValueError, match="box"):
        scene.release([table])
    with pytest.raises(ValueError, match="placed item"):
        scene.release(scene.placed()[:1])
    assert scene.release([tote]) == [tote] and not tote.static
    assert len(tote.meta["contents"]) == 4
    scene.settle(seconds=0.5)
    out = scene.check()
    assert out["ok"], out
    held = out["holders"]["tote"]
    assert held["ok"] and held["kept"] == held["of"] == 4, held
    scene.save(tmp_path / "released.usda")
    stage = Usd.Stage.Open(str(tmp_path / "released.usda"))
    freed = [p for p in stage.Traverse() if p.GetPath().GetParentPath().name == "Released"]
    assert [p.GetName() for p in freed] == ["tote"], freed
    bodies = [p for p in Usd.PrimRange(freed[0]) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert bodies and bodies[0].GetAttribute("physics:rigidBodyEnabled").Get() is not False
    masses = [UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in Usd.PrimRange(freed[0]) if p.HasAPI(UsdPhysics.MassAPI)]
    assert sorted(m for m in masses if m) == [pytest.approx(2.5)], masses   # the file's own mass, once


def test_a_mass_given_at_request_overrides_the_files_for_items_and_released_holders(scene, tmp_path, caplog):
    from pxr import Usd, UsdGeom, UsdPhysics

    from generator_jukebox.place import _volume

    scene.add_box((0.8, 0.02, 0.8), (0.0, -0.01, 0.0), name="table")
    def tub(name, **physics):
        item = _Item(_glb(tmp_path / f"{name}.glb", _drawer(name, 0.0, w=0.2, d=0.2, h=0.1)), f"test/{name}")
        item.usd_mass = 1.0                                                 # the placeholder some generators write
        for k, v in physics.items():
            setattr(item, k, v)
        return item
    plain = scene.add(tub("plain"), name="plain")
    dense = scene.add(tub("dense", density=1100.0), position=(0.3, 0, 0), name="dense")
    heavy = scene.add(tub("heavy", mass=2.0), position=(-0.3, 0, 0), name="heavy")
    block = _block(tmp_path, (0.05, 0.05, 0.05))
    block.usd_mass, block.density = 1.0, 500.0                              # an item: the same rule
    assert scene.fill(dense, [block]).placed == 1
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene.to_stage(stage)
    with caplog.at_level("WARNING", logger="generator_jukebox"):
        scene.release([plain, dense, heavy])                                # on the stage already: changed at once
    assert "exactly 1 kg" in caplog.text
    def mass(b):
        prim = stage.GetPrimAtPath(scene._prims[b.uid])
        body = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)][0]
        others = [p for p in Usd.PrimRange(prim) if p != body and p.HasAPI(UsdPhysics.MassAPI)
                  and (UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0) > 0]
        assert not others, others                                           # one mass, on the body
        return UsdPhysics.MassAPI(body).GetMassAttr().Get()
    assert mass(plain) == pytest.approx(1.0)                                # the file's (with the warning)
    assert mass(heavy) == pytest.approx(2.0)
    assert mass(dense) == pytest.approx(1100.0 * _volume(dense)) and 0.1 < mass(dense) < 5
    item_ = [b for b in scene.placed() if not b.meta.get("released")][0]                # the block
    assert mass(item_) == pytest.approx(500.0 * 0.05 ** 3, rel=0.05)


def test_instance_mass_and_density_are_checked():
    from generator_jukebox.client import _physics_ok

    with pytest.raises(ValueError, match="not both"):
        _physics_ok(1.0, 900.0)
    with pytest.raises(ValueError, match="positive"):
        _physics_ok(None, 0)


def test_engine_here_is_mujoco_without_isaac_sim(monkeypatch):
    """No isaacsim package (and no running Kit app): engine_here() picks MuJoCo and starts nothing."""
    import builtins
    import sys

    from generator_jukebox import engine_here

    real_import = builtins.__import__

    def no_isaacsim(name, *args, **kwargs):
        if name == "isaacsim" or name.startswith("isaacsim."):
            raise ImportError("no isaacsim here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_isaacsim)
    monkeypatch.delitem(sys.modules, "omni.kit.app", raising=False)
    hook = sys.excepthook
    assert engine_here() == "mujoco"
    assert sys.excepthook is hook


def test_fill_says_how_to_fill_above_a_shallow_holder(scene, tmp_path):
    """An egg tray is shallower than an egg: fill() keeps under the rim and says height_limit= lets items stand
    above it; with height_limit, they stand in it."""
    tray = scene.add_file(_glb(tmp_path / "tray.glb", _drawer("tray", 0.0, w=0.20, d=0.20, h=0.012)), name="tray")
    egg = _block(tmp_path, (0.045, 0.06, 0.045), name="egg")
    report = scene.fill(tray, [egg] * 2)
    assert report.placed == 0 and "too tall for the rim (a shallow holder" in report.notes[0], report
    assert "height_limit=" in report.notes[0]
    report = scene.fill(tray, [egg] * 2, height_limit=0.008 + 0.07)
    assert report.placed == 2 and not report.notes, report


def test_check_holds_round_loose_items_through_the_bump(scene, tmp_path):
    """A ball at rest on an open table is a fine starting scene: check() holds it through the bump (gravity only),
    so even a hard push leaves it where it rested, passed. A block next to it is bumped as usual."""
    import trimesh

    table = scene.add_box((0.3, 0.02, 0.3), (0, 0.49, 0), name="table")     # its top at y = 0.5, no rim
    smooth = tmp_path / "smooth_ball.glb"                                     # fine facets: a coarse one rests on a facet
    trimesh.creation.icosphere(subdivisions=4, radius=0.03).apply_translation([0, 0.03, 0]).export(smooth)
    assert scene.scatter(table, [_Item(smooth, "test/ball")], (-0.05, 0.05, -0.05, 0.05), min_tilt=0).placed == 1
    ball = scene.placed()[0]
    scene.settle(seconds=0.5)
    rested = ball.pose.copy()
    out = scene.check(remove=True, push=8.0)                                 # a hard push: unheld, the ball rolls off
    assert ball.name in out["passed"] and not out["failed"] and ball.name not in out["unsettled"], out
    assert np.allclose(ball.pose[:3, 3], rested[:3, 3], atol=0.005), (ball.pose[:3, 3], rested[:3, 3])
