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



def test_fill_fills_every_level_by_default_and_level_picks_some(tmp_path):
    scene = Scene(Client(), assets=tmp_path / "a")
    rack = scene.add_file(_rack(tmp_path), name="rack")
    loaf = _loaf(tmp_path)
    rep = scene.fill(rack, [loaf] * 18)                               # no level=: all three tiers, shared by area
    ys = [b.pose[1, 3] for b in scene.bodies if b.name.startswith("loaf")]
    tiers = {0 if y < 0.5 else 1 if y < 0.9 else 2 for y in ys}
    assert rep.placed == 18 and tiers == {0, 1, 2}, (rep.notes, sorted(ys))
    assert sum(n.startswith("level ") for n in rep.notes) == 3, rep.notes
    n0 = len(scene.bodies)
    assert scene.fill(rack, [loaf] * 3, level="bottom").placed == 3
    assert all(b.pose[1, 3] < 0.5 for b in scene.bodies[n0:])
    n0 = len(scene.bodies)
    assert scene.fill(rack, [loaf] * 3, level=1).placed == 3
    assert all(0.5 < b.pose[1, 3] < 0.9 for b in scene.bodies[n0:])
    n0 = len(scene.bodies)
    assert scene.fill(rack, [loaf] * 3, level="top").placed == 3
    assert all(b.pose[1, 3] > 0.9 for b in scene.bodies[n0:])
    n0 = len(scene.bodies)
    assert scene.fill(rack, [loaf] * 3, level=lambda s: s["y"] < 0.3).placed == 3
    assert all(b.pose[1, 3] < 0.5 for b in scene.bodies[n0:])
    with pytest.raises(ValueError, match="spread"):
        scene.fill(rack, [loaf], spread="even")



@pytest.mark.parametrize("yaw", [8, 30, 45])
def test_a_rack_turned_any_way_has_its_levels_filled_square_to_its_walls(tmp_path, yaw):
    scene = Scene(Client(), assets=tmp_path / "a")
    rack = scene.add_file(_rack(tmp_path), name="rack", yaw_deg=yaw)
    assert len([s for s in scene.shelves(rack) if s["clear"] > 0.1]) == 3
    rep = scene.fill(rack, [_loaf(tmp_path)] * 90)                    # every level, as on a rack as made
    ys = [b.pose[1, 3] for b in scene.placed()]
    assert {0 if y < 0.5 else 1 if y < 0.9 else 2 for y in ys} == {0, 1, 2}, rep.notes
    for b in scene.placed():                                          # each loaf square to the rack
        if abs(b.pose[1, 1]) < 0.99:                                  # laid down: its turn is another axis
            continue
        own = math.degrees(math.atan2(b.pose[0, 2], b.pose[2, 2])) - yaw
        assert abs((own + 45) % 90 - 45) < 0.5, own



def test_a_tote_under_a_board_of_the_scene_is_filled_as_one_layer(tmp_path):
    scene = Scene(Client(), assets=tmp_path / "a")
    tote = scene.add_file(glb(tmp_path / "tote.glb", {
        "floor": ((0.5, 0.01, 0.35), (0, 0.005, 0)), "f": ((0.5, 0.2, 0.01), (0, 0.1, 0.175)),
        "b": ((0.5, 0.2, 0.01), (0, 0.1, -0.175)), "l": ((0.01, 0.2, 0.35), (-0.25, 0.1, 0)),
        "r": ((0.01, 0.2, 0.35), (0.25, 0.1, 0))}), name="tote")
    scene.add_box((1.0, 0.02, 1.0), (0, 0.9, 0))                      # a board of the scene high over it
    rep = scene.fill(tote, [_loaf(tmp_path)] * 8)
    assert rep.placed == 8 and not [n for n in rep.notes if n.startswith("level ")], rep.notes


def test_a_compartment_of_a_lower_tier_is_filled_on_that_tier(tmp_path):
    """compartments(level=) then fill(region=): the pocket of that tier, not the top layer's grid (it raised a
    shape error: the pocket's cells were counted on the tier, the fill's grid on the top layer)."""
    scene = Scene(Client(), assets=tmp_path / "a")
    rack = scene.add_file(_rack(tmp_path), name="rack")
    levels = [s for s in scene.shelves(rack) if s["clear"] > 0.1]
    left, right = scene.compartments(rack, level=levels[0])
    r = scene.fill(rack, [_loaf(tmp_path, size=(0.1, 0.06, 0.08))] * 30, region=left, heap="neat")
    assert r.placed >= 4, r
    for b in scene.placed():                                          # in the left pocket of the lowest tier
        assert 0.1 < b.pose[1, 3] < 0.3 and b.pose[0, 3] < 0, b.pose[:3, 3]
    again = scene.fill(rack, [_loaf(tmp_path, size=(0.1, 0.06, 0.08))] * 4, region=right, level=levels[0])
    assert again.placed == 4 and all(b.pose[0, 3] > 0 for b in scene.placed()[r.placed:])
    with pytest.raises(ValueError, match="another level"):
        scene.fill(rack, [_loaf(tmp_path)], region=right, level=levels[2])
