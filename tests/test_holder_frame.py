"""Every helper works in its holder's own frame: turned about the vertical any way, a holder gets the same placement
relative to it as standing as made. At 0 degrees, the placements are the ones recorded before the holder frame
(tests/data/holder_frame_golden.json): a holder as made places exactly as it did.

Script coordinates (region=, at=) are in the holder's frame: the scene's x/z turned about the holder's origin with it,
so at 0 degrees they are the scene's own x/z."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from fakes import Client, Item, glb
from generator_jukebox.place import Scene

GOLDEN = Path(__file__).parent / "data" / "holder_frame_golden.json"
AT = (0.7, 0.0, -0.4)                                                  # the holder stands off the scene's origin
TURNS = [15, 30, 45, 90, 180]


def _crate():
    t, w, d, h = 0.008, 0.40, 0.30, 0.12
    return {"floor": ((w + 2 * t, t, d + 2 * t), (0, t / 2, 0)), "left": ((t, h, d + 2 * t), (-w / 2 - t / 2, h / 2, 0)),
            "right": ((t, h, d + 2 * t), (w / 2 + t / 2, h / 2, 0)), "back": ((w, h, t), (0, h / 2, -d / 2 - t / 2)),
            "front": ((w, h, t), (0, h / 2, d / 2 + t / 2)), "divider": ((t, h, d), (0.05, h / 2, 0))}


def _rack():
    parts = {}
    for k, y in enumerate((0.1, 0.5, 0.9)):
        parts[f"board{k}"] = ((0.9, 0.015, 0.4), (0, y, 0))
        parts[f"front{k}"] = ((0.9, 0.08, 0.015), (0, y + 0.04, 0.2))
        parts[f"back{k}"] = ((0.9, 0.08, 0.015), (0, y + 0.04, -0.2))
        parts[f"left{k}"] = ((0.015, 0.08, 0.4), (-0.45, y + 0.04, 0))
        parts[f"right{k}"] = ((0.015, 0.08, 0.4), (0.45, y + 0.04, 0))
    for x in (-0.46, 0.46):
        for z in (-0.21, 0.21):
            parts[f"post{x}{z}"] = ((0.02, 1.0, 0.02), (x, 0.5, z))
    return parts


def _table():
    parts = {"top": ((0.9, 0.03, 0.55), (0, 0.735, 0)), "shelf": ((0.8, 0.02, 0.45), (0, 0.2, 0))}
    for x in (-0.42, 0.42):
        for z in (-0.25, 0.25):
            parts[f"leg{x}{z}"] = ((0.03, 0.72, 0.03), (x, 0.36, z))
    return parts


def _unit():
    return {"low": ((0.5, 0.02, 0.3), (0, 0.29, 0)), "high": ((0.5, 0.02, 0.3), (0, 0.69, 0)),
            "back": ((0.5, 0.8, 0.01), (0, 0.4, -0.155))}


def _pallet():
    return {"deck": ((0.8, 0.02, 0.6), (0, 0.13, 0)), **{f"block{x}{z}": ((0.1, 0.12, 0.1), (x, 0.06, z))
                                                         for x in (-0.35, 0.35) for z in (-0.25, 0.25)}}


def _item(tmp_path, name, size):
    return Item(glb(tmp_path / f"{name}.glb", {name: (size, (0, size[1] / 2, 0))}), f"test/{name}")


def _add(scene, tmp_path, name, parts, yaw):
    return scene.add_file(glb(tmp_path / f"{name}.glb", parts), name=name, position=AT, yaw_deg=yaw)


def _in(x, z):                                                         # a spot given relative to the holder's origin
    return (AT[0] + x, AT[2] + z)


def _region(x0, x1, z0, z1):
    return (AT[0] + x0, AT[0] + x1, AT[2] + z0, AT[2] + z1)


# Each case: builds its holder turned `yaw`, runs one helper, returns the holder.
def fill_crate(scene, tmp_path, yaw):
    crate = _add(scene, tmp_path, "crate", _crate(), yaw)
    scene.fill(crate, [_item(tmp_path, "brick", (0.09, 0.05, 0.06))] * 14)
    return crate


def fill_rack_every_level(scene, tmp_path, yaw):
    rack = _add(scene, tmp_path, "rack", _rack(), yaw)
    scene.fill(rack, [_item(tmp_path, "loaf", (0.2, 0.08, 0.1))] * 24)
    return rack


def fill_table_bottom(scene, tmp_path, yaw):
    table = _add(scene, tmp_path, "table", _table(), yaw)
    scene.fill(table, [_item(tmp_path, "crate", (0.3, 0.15, 0.2))] * 4, level="bottom")
    return table


def compartments_and_fill(scene, tmp_path, yaw):
    crate = _add(scene, tmp_path, "crate", _crate(), yaw)
    pockets = scene.compartments(crate)
    scene.fill(crate, [_item(tmp_path, "nut", (0.03, 0.02, 0.03))] * 10, region=pockets[0])
    return crate


def scatter_table(scene, tmp_path, yaw):
    table = _add(scene, tmp_path, "table", _table(), yaw)
    scene.scatter(table, [_item(tmp_path, "cube", (0.05, 0.05, 0.05))] * 5, region=_region(-0.35, 0.35, -0.2, 0.2))
    return table


def stack_table(scene, tmp_path, yaw):
    table = _add(scene, tmp_path, "table", _table(), yaw)
    scene.stack(table, [_item(tmp_path, "plate", (0.2, 0.02, 0.2))] * 3, at=_in(0.2, 0.05))
    scene.stack(table, [_item(tmp_path, "fork", (0.02, 0.01, 0.18))], at=_in(0.05, 0.05), yaw_deg=20)
    return table


def rows_unit(scene, tmp_path, yaw):
    unit = _add(scene, tmp_path, "unit", _unit(), yaw)
    can = _item(tmp_path, "can", (0.06, 0.1, 0.06))
    scene.rows(unit, [[can] * 3, [can] * 2], scene.shelves(unit)[0])
    return unit


def palletize_pallet(scene, tmp_path, yaw):
    pallet = _add(scene, tmp_path, "pallet", _pallet(), yaw)
    scene.palletize(pallet, [_item(tmp_path, "carton", (0.38, 0.2, 0.28))] * 8)
    return pallet


def hang_wall(scene, tmp_path, yaw):
    wall = _add(scene, tmp_path, "wall", {"wall": ((1.0, 1.0, 0.02), (0, 1.0, 0))}, yaw)
    hammer = Item(glb(tmp_path / "hammer.glb", {"handle": ((0.03, 0.25, 0.02), (0, 0.125, 0)),
                                                "head": ((0.12, 0.04, 0.03), (0, 0.27, 0))}), "test/hammer")
    scene.hang(wall, [hammer] * 3)
    return wall


def slots_rack(scene, tmp_path, yaw):
    import trimesh

    wires = {f"floor_{k}": ((0.5, 0.004, 0.004), (0, 0.002, -0.2 + 0.05 * k)) for k in range(9)}
    tines = [-0.175 + 0.05 * k for k in range(8)]
    wires |= {f"tine_{k}_{i}": ((0.004, 0.08, 0.004), (x, 0.04, z)) for k, z in enumerate(tines)
              for i, x in enumerate((-0.15, 0.0, 0.15))}
    wires |= {"frame_l": ((0.004, 0.004, 0.45), (-0.25, 0.002, 0)), "frame_r": ((0.004, 0.004, 0.45), (0.25, 0.002, 0))}
    rack = _add(scene, tmp_path, "rack", wires, yaw)
    disc = trimesh.creation.cylinder(0.11, 0.012, sections=32)
    disc.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    disc.export(tmp_path / "plate.glb")
    scene.slots(rack, [Item(tmp_path / "plate.glb", "test/plate")] * 5)
    return rack


CASES = [fill_crate, fill_rack_every_level, fill_table_bottom, compartments_and_fill, scatter_table, stack_table,
         rows_unit, palletize_pallet, hang_wall, slots_rack]


def _relative(scene, holder):
    """Each placed item's pose in its holder's frame, in placing order."""
    inv = np.linalg.inv(holder.pose)
    return [np.round(inv @ b.pose, 6).tolist() for b in scene.placed()]


def _run(case, tmp_path, yaw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    scene = Scene(Client(), assets=tmp_path / "assets", res=0.004, seed=1)
    holder = case(scene, tmp_path, yaw)
    return _relative(scene, holder)


def _golden():
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_a_holder_as_made_places_as_before(case, tmp_path):
    got = _run(case, tmp_path, 0)
    assert got, "nothing placed"
    want = _golden().get(case.__name__)
    assert want is not None, f"no golden for {case.__name__}: python -c \"import test_holder_frame as t; t.record()\" in tests/"
    np.testing.assert_allclose(np.array(got), np.array(want), atol=1e-6)


@pytest.mark.parametrize("yaw", TURNS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_a_turned_holder_gets_the_same_placement_relative_to_it(case, yaw, tmp_path):
    want = np.array(_run(case, tmp_path / "as_made", 0))
    got = np.array(_run(case, tmp_path / "turned", yaw))
    assert got.shape == want.shape, f"{len(got)} placed turned {yaw}, {len(want)} as made"
    np.testing.assert_allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("yaw", [0] + TURNS)
def test_shelves_gives_a_turned_holders_levels_along_its_sides(yaw, tmp_path):
    scene = Scene(Client(), assets=tmp_path / "assets", res=0.004, seed=1)
    rack = _add(scene, tmp_path, "rack", _rack(), yaw)
    levels = scene.shelves(rack)
    assert len(levels) == 3
    for s in levels:                                                   # 0.9 x 0.4 tiers less their walls, about
        assert s["x"][1] - s["x"][0] == pytest.approx(0.87, abs=0.02), s   # the holder's origin
        assert s["z"][1] - s["z"][0] == pytest.approx(0.37, abs=0.02), s
        assert (s["x"][0] + s["x"][1]) / 2 == pytest.approx(AT[0], abs=0.01), s


@pytest.mark.parametrize("yaw", [0, 30, 90])
def test_pour_on_a_turned_crate_lands_in_it(yaw, tmp_path):
    scene = Scene(Client(), assets=tmp_path / "assets", res=0.004, seed=1)
    crate = _add(scene, tmp_path, "crate", _crate(), yaw)
    r = scene.pour(crate, [_item(tmp_path, "cube", (0.04, 0.04, 0.04))] * 8, region=_region(-0.15, 0.0, -0.1, 0.1))
    assert r.placed == 8, r
    inv = np.linalg.inv(crate.pose)
    for b in scene.placed():                                          # inside the crate, in the left pocket
        c = inv[:3, :3] @ b.pose[:3, 3] + inv[:3, 3]
        assert -0.2 < c[0] < 0.05 and -0.15 < c[2] < 0.15 and 0.0 < c[1] < 0.12, c


def record(only=None):                                                          # recorded once, before the holder frame
    import tempfile

    out = _golden()
    for case in CASES:
        if only is None or case.__name__ in only:
            out[case.__name__] = _run(case, Path(tempfile.mkdtemp()), 0)
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(out))
    return {k: len(v) for k, v in out.items()}
