"""fill(level=...): items on one level of a holder, read from its layers: the tiers of a rack under one another, a
tilted deck, walls and dividers holding items in, the shelf above limiting their height."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("trimesh")

from fakes import Client, Item, glb                                   # noqa: E402
from generator_jukebox.place import Scene                           # noqa: E402


def _rack(tmp_path):
    """Three tiers 0.40 m apart, 0.9 x 0.4 m, each a crate: 1.5 cm board, 8 cm walls, a divider in the middle."""
    parts = {}
    for k, y in enumerate((0.1, 0.5, 0.9)):
        parts[f"board{k}"] = ((0.9, 0.015, 0.4), (0, y, 0))
        parts[f"front{k}"] = ((0.9, 0.08, 0.015), (0, y + 0.04, 0.2))
        parts[f"back{k}"] = ((0.9, 0.08, 0.015), (0, y + 0.04, -0.2))
        parts[f"left{k}"] = ((0.015, 0.08, 0.4), (-0.45, y + 0.04, 0))
        parts[f"right{k}"] = ((0.015, 0.08, 0.4), (0.45, y + 0.04, 0))
        parts[f"divider{k}"] = ((0.015, 0.08, 0.4), (0, y + 0.04, 0))
    for x in (-0.46, 0.46):
        for z in (-0.21, 0.21):
            parts[f"post{x}{z}"] = ((0.02, 1.0, 0.02), (x, 0.5, z))
    return glb(tmp_path / "rack.glb", parts)


def _loaf(tmp_path, name="loaf", size=(0.2, 0.08, 0.1)):
    return Item(glb(tmp_path / f"{name}.glb", {name: (size, (0, size[1] / 2, 0))}), f"test/{name}")


def test_fill_on_each_level_of_a_rack_fills_every_tier_not_only_the_top(tmp_path):
    scene = Scene(Client(), assets=tmp_path / "a")
    rack = scene.add_file(_rack(tmp_path), name="rack")
    levels = [s for s in scene.shelves(rack) if s["clear"] > 0.1]
    assert len(levels) == 3, [(round(s["y"], 3), s["clear"]) for s in levels]
    loaf = _loaf(tmp_path)
    middle = scene.fill(rack, [loaf] * 4, level=levels[1])            # one tier: the middle one, not the top
    assert middle.placed == 4 and all(0.5 < b.pose[1, 3] < 0.6 for b in scene.placed())
    r = scene.fill(rack, [loaf] * 60, level=[levels[0], levels[2]])   # in turn: the bottom one full, then the top
    ys = [b.pose[1, 3] for b in scene.placed()[4:]]
    low, top = [y for y in ys if y < 0.5], [y for y in ys if y > 0.9]
    assert r.placed == 60 and len(low) + len(top) == 60 and len(low) > 20 and top, (r, sorted(ys)[::10])
    for b in scene.placed():                                          # never on a divider or through a wall
        x, half = b.pose[0, 3], 0.5 * float(np.abs(b.pose[0, :3]) @ np.array((0.2, 0.08, 0.1)))
        assert abs(x) - half > 0.0075 - 0.004 and abs(x) + half < 0.4425 + 0.004, (x, half)


def test_fill_on_a_level_keeps_items_under_the_next_level(tmp_path):
    scene = Scene(Client(), assets=tmp_path / "a")
    rack = scene.add_file(_rack(tmp_path), name="rack")
    low = [s for s in scene.shelves(rack) if s["clear"] > 0.1][0]
    tall = _loaf(tmp_path, "tall", (0.1, 0.45, 0.1))                 # taller than the 0.385 m room
    short = _loaf(tmp_path)
    r = scene.fill(rack, [tall, short], level=low)
    assert r.placed == 1 and r.skipped == 1
    assert all(b.pose[1, 3] < 0.3 for b in scene.placed())


def test_fill_on_a_tilted_deck_rests_items_on_its_slope(tmp_path):
    import trimesh

    deck = trimesh.creation.box((0.8, 0.02, 0.5))
    a = math.radians(8)
    deck.apply_transform(trimesh.transformations.rotation_matrix(a, (1, 0, 0)))
    deck.apply_translation((0, 0.5, 0))
    lip = trimesh.creation.box((0.8, 0.06, 0.02))
    lip.apply_translation((0, 0.5 + 0.25 * math.sin(a) + 0.02, 0.25 * math.cos(a)))
    path = tmp_path / "deck.glb"
    trimesh.Scene({"deck": deck, "lip": lip}).export(path)
    scene = Scene(Client(), assets=tmp_path / "a")
    d = scene.add_file(path, name="deck")
    lv = [s for s in scene.shelves(d) if s["y"] > 0.4][0]
    assert lv.get("rise", 0) > 0.04, lv
    r = scene.fill(d, [_loaf(tmp_path)] * 12, level=lv)
    assert r.placed >= 8, r
    for b in scene.placed():                                          # on the slope, not floating at its top
        z = b.pose[2, 3]
        surface = 0.5 + 0.01 / math.cos(a) - z * math.tan(a)
        assert b.pose[1, 3] - surface < 0.03, (z, b.pose[1, 3], surface)


def test_compartments_of_a_lower_tier_are_found_with_its_level(tmp_path):
    scene = Scene(Client(), assets=tmp_path / "a")
    rack = scene.add_file(_rack(tmp_path), name="rack")
    levels = [s for s in scene.shelves(rack) if s["clear"] > 0.1]
    seen_from_above = scene.compartments(rack)
    low = scene.compartments(rack, level=levels[0])
    assert len(low) == 2, low                                         # the divider makes two pockets
    assert all(abs(c["floor"] - 0.1075) < 0.01 and 0.06 < c["depth"] < 0.1 for c in low), low
    assert all(c["floor"] > 0.8 for c in seen_from_above), seen_from_above


def test_fill_on_a_slatted_lower_tier_spans_the_gaps_between_its_planks(tmp_path):
    parts = {}
    for k, y in enumerate((0.1, 0.6)):                                # two tiers of 8 cm planks, 6 mm apart
        for n in range(10):
            parts[f"plank{k}_{n}"] = ((0.08, 0.015, 0.4), (-0.387 + n * 0.086, y, 0))
        parts[f"front{k}"] = ((0.9, 0.08, 0.015), (0, y + 0.04, 0.2))
        parts[f"back{k}"] = ((0.9, 0.08, 0.015), (0, y + 0.04, -0.2))
    for x in (-0.46, 0.46):
        for z in (-0.21, 0.21):
            parts[f"post{x}{z}"] = ((0.02, 0.7, 0.02), (x, 0.35, z))
    scene = Scene(Client(), assets=tmp_path / "a")
    rack = scene.add_file(glb(tmp_path / "slats.glb", parts), name="rack")
    low = [s for s in scene.shelves(rack) if s["clear"] > 0.1 and s["y"] < 0.3]
    assert len(low) == 1, scene.shelves(rack)
    rep = scene.fill(rack, [_loaf(tmp_path, size=(0.12, 0.06, 0.12))] * 6, level=low[0])
    assert rep.placed == 6, rep.notes
