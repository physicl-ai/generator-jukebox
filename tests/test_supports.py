"""The holder reader (pack.supports, pack.support_areas, Scene._supports): every surface of a holder with open space
above it, grouped into connected areas. The helpers find shelves, floors and pockets from it."""
import math

import numpy as np
import pytest

from fakes import Item as _Item, drawer as _drawer, glb as _glb
from generator_jukebox import pack

RES = 0.004


def _areas(sup, min_area=0.01):
    """Each area of at least `min_area`: (area m2, lowest y, highest y, median clear), bottom up."""
    out = []
    for a in range(int(sup.area.max()) + 1 if len(sup.y) else 0):
        m = sup.area == a
        if m.sum() * sup.res ** 2 >= min_area:
            out.append((m.sum() * sup.res ** 2, float(sup.y[m].min()), float(sup.y[m].max()),
                        float(np.median(sup.clear[m]))))
    return sorted(out, key=lambda r: r[1])


def _display(w=1.6):
    """A wide open food display: a closed base, a deck board at 0.6 m, a shallower glass shelf at 1.1 m, two panels
    along its whole width at the back up to 1.3 m, and its two ends."""
    return {"base": ((w, 0.58, 0.8), (0, 0.29, 0)),
            "deck": ((w, 0.02, 0.8), (0, 0.59, 0)),
            "shelf": ((w, 0.008, 0.5), (0, 1.096, -0.15)),
            "back": ((w, 0.7, 0.01), (0, 0.95, -0.405)),
            "panel": ((w, 0.7, 0.01), (0, 0.95, -0.295)),
            "end_l": ((0.01, 1.3, 0.8), (-w / 2 - 0.005, 0.65, 0)),
            "end_r": ((0.01, 1.3, 0.8), (w / 2 + 0.005, 0.65, 0))}


def test_walls_along_a_wide_holder_make_no_level_only_its_deck_and_shelf_do(scene, tmp_path):
    # Two panels 1.6 m long are two rows of cells seen from above, 128 cm2 at every height: counted by area alone
    # they made a "level" every few centimetres. Only a surface with open space over it is a support.
    d = scene.add_file(_glb(tmp_path / "display.glb", _display()), name="display")
    found = _areas(scene._supports(d))
    assert not [a for a in found if 0.62 < a[1] < 1.08], found                 # nothing between deck and shelf
    deck = [a for a in found if abs(a[1] - 0.6) < 0.005 and a[0] > 0.5]
    shelf = [a for a in found if abs(a[2] - 1.1) < 0.005 and a[0] > 0.3]
    assert deck and shelf, found
    assert deck[0][3] == pytest.approx(1.092 - 0.6, abs=0.01)                  # clear: to the shelf's underside


def test_the_inside_of_a_closed_board_is_no_support(scene, tmp_path):
    # An 8 cm counter top on legs: its underside has 7 cm of "space" over it, inside the board.
    top = scene.add_file(_glb(tmp_path / "counter.glb", {"top": ((1.0, 0.08, 0.6), (0, 0.86, 0)),
                                                          "leg": ((0.05, 0.82, 0.05), (0.4, 0.41, 0.2))}),
                         name="counter")
    ys = [round(a[1], 3) for a in _areas(scene._supports(top))]
    assert ys == [0.9], ys


def test_a_tilted_deck_and_a_slatted_floor_are_one_area_each():
    tilt = math.radians(5)
    X, Z = np.meshgrid(np.arange(-0.5, 0.5, RES / 2), np.arange(-0.3, 0.3, RES / 2))
    deck = np.c_[X.ravel(), (0.5 + math.tan(tilt) * (Z + 0.3)).ravel(), Z.ravel()]
    sup = pack.supports(deck, RES)
    assert pack.support_areas(sup) == 1
    slats = np.concatenate([np.c_[X[(Z >= z) & (Z < z + 0.044)].ravel(), np.full(((Z >= z) & (Z < z + 0.044)).sum(), 0.1),
                                  Z[(Z >= z) & (Z < z + 0.044)].ravel()] for z in np.arange(-0.3, 0.3, 0.052)])
    sup = pack.supports(slats, RES)
    assert pack.support_areas(sup) == 1                                         # gaps of 8 mm are joined
    steep = np.c_[X.ravel(), (0.5 + math.tan(math.radians(60)) * (Z + 0.3)).ravel(), Z.ravel()]
    sup = pack.supports(steep, RES)
    assert pack.support_areas(sup) > 10                                         # a 60 degree slope is no deck


def test_a_part_hanging_over_the_floor_limits_the_height_there_and_is_no_wall(scene, tmp_path):
    # A sink's tap arm 30 cm over its basin: under it, the floor is still a support, with the arm as its clear height.
    parts = _drawer("sink", 0.0, w=0.30, d=0.30, h=0.12)
    parts["arm"] = ((0.34, 0.02, 0.03), (0, 0.30, 0))
    sink = scene.add_file(_glb(tmp_path / "sink.glb", parts), name="sink")
    sup = scene._supports(sink)
    floor = (np.abs(sup.y - 0.008) < 0.003)
    under = floor & (np.abs(sup.x0 + (sup.i + 0.5) * RES) < 0.1) & (np.abs(sup.z0 + (sup.j + 0.5) * RES) < 0.01)
    assert under.sum() > 20
    assert np.median(sup.clear[under]) == pytest.approx(0.29 - 0.008, abs=0.01)
    assert len(np.unique(sup.area[floor])) == 1                                 # one floor, not cut by the arm


def _block(tmp_path, size=(0.06, 0.06, 0.06), name="block"):
    return _Item(_glb(tmp_path / f"{name}.glb", {name: (size, (0, size[1] / 2, 0))}), f"test/{name}")


def _basin_with_arm(tmp_path, name, lid=False):
    """An open box 30 x 30 cm, 12 cm deep, with a bar across its middle 30 cm up (a tap's arm over a basin); with
    `lid`, a board over all of it instead, just above its walls."""
    parts = _drawer(name, 0.0, w=0.30, d=0.30, h=0.12)
    if lid:
        parts[f"{name}_lid"] = ((0.33, 0.01, 0.33), (0, 0.135, 0))
    else:
        parts[f"{name}_arm"] = ((0.34, 0.02, 0.03), (0, 0.30, 0))
    return _glb(tmp_path / f"{name}.glb", parts)


def test_fill_places_under_a_part_of_the_holder_hanging_over_its_floor(scene, tmp_path):
    # A sink's tap reaching over its basin was read as a solid column: the basin was cut in two, its rim taken at the
    # tap's top, and no bowl fit ("no room"). The floor under the arm is the floor; the arm is a height limit there.
    from generator_jukebox import pack

    sink = scene.add_file(_basin_with_arm(tmp_path, "sink"), name="sink")
    g = scene._grid(sink)
    assert g.rim == pytest.approx(0.12, abs=0.01)                             # the basin's edge, not the arm's top
    assert g.own_ceiling is not None and np.nanmin(np.where(np.isfinite(g.own_ceiling), g.own_ceiling, np.nan)) \
        == pytest.approx(0.29, abs=0.01)                                      # the arm's underside
    bowl = _block(tmp_path, (0.2, 0.08, 0.2), "bowl")                         # wider than either half of the basin
    report = scene.fill(sink, [bowl])
    assert report.placed == 1, report
    P, _ = scene.placed()[0].mesh()
    assert P[:, 1].max() < 0.29                                               # under the arm


def test_fill_keeps_a_tall_item_out_from_under_an_arm_and_a_lid_unchanged(scene, tmp_path):
    from generator_jukebox import pack

    sink = scene.add_file(_basin_with_arm(tmp_path, "sink"), name="sink")
    tall = _block(tmp_path, (0.2, 0.35, 0.2), "tall")                         # taller than the space under the arm
    report = scene.fill(sink, [tall], height_limit=1.0)
    assert report.placed == 0, report
    boxed = scene.add_file(_basin_with_arm(tmp_path, "boxed", lid=True), position=(1.0, 0.0, 0.0), name="boxed")
    assert scene._grid(boxed).own_ceiling is None                             # a lid over all of it: as before
