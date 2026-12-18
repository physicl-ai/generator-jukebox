"""Friction between two shapes: both engines take the higher of the two materials' values. MuJoCo always does; PhysX
is told to by the stage (physxMaterial:frictionCombineMode "max", written by to_stage through physx_friction)."""
import math

import pytest

pytest.importorskip("pxr")
mujoco = pytest.importorskip("mujoco")

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from generator_jukebox.usd_physics import FRICTION_COMBINE, mujoco_from_stage, physx_friction  # noqa: E402

ROOT = "/World/Setup"
SLOPE = 20.0                                                  # degrees: holds from a friction of tan(20) = 0.36


def ramp_stage(mu_ramp=0.5, mu_block=0.1, authored=None):
    """A block lying on a ramp tilted by SLOPE about X, each with its own physics material (Z up, metres)."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, ROOT)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    tilt = Gf.Rotation(Gf.Vec3d(1, 0, 0), SLOPE)
    up = tilt.TransformDir(Gf.Vec3d(0, 0, 1))
    for name, mu, size, centre, dynamic in (("ramp", mu_ramp, (1.0, 1.0, 0.02), Gf.Vec3d(0, 0, 0.5), False),
                                            ("block", mu_block, (0.1, 0.1, 0.04), Gf.Vec3d(0, 0, 0.5) + up * 0.0305, True)):
        mat = UsdShade.Material.Define(stage, f"{ROOT}/Materials/{name}")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(mu)
        api.CreateDynamicFrictionAttr(mu)
        if authored and name == "block":
            mat.GetPrim().CreateAttribute(FRICTION_COMBINE, Sdf.ValueTypeNames.Token).Set(authored)
        body = UsdGeom.Xform.Define(stage, f"{ROOT}/{name}")              # the pose on the body, the size on its shape
        body.AddTranslateOp().Set(centre)
        body.AddRotateXOp().Set(SLOPE)
        cube = UsdGeom.Cube.Define(stage, f"{ROOT}/{name}/shape")
        cube.CreateSizeAttr(1.0)
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, materialPurpose="physics")
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.2)
    return stage


def slide(stage, seconds=1.0):
    """How far the block moved after `seconds` of MuJoCo on the stage's own physics."""
    xml, _, report = mujoco_from_stage(stage, ROOT)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    start = data.qpos[:3].copy()
    mujoco.mj_step(model, data, int(seconds / model.opt.timestep))
    return float(((data.qpos[:3] - start) ** 2).sum() ** 0.5), report


def modes(stage):
    return {p.GetName(): (p.GetAttribute(FRICTION_COMBINE).Get() if p.GetAttribute(FRICTION_COMBINE) else None)
            for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)}


def test_the_stage_tells_physx_to_take_the_higher_friction():
    stage = ramp_stage()
    assert modes(stage) == {"ramp": None, "block": None}
    assert physx_friction(stage, ROOT) == 2
    assert modes(stage) == {"ramp": "max", "block": "max"}
    assert all("PhysxMaterialAPI" in p.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
               for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI))
    assert physx_friction(stage, ROOT) == 0                               # a second call changes nothing


def test_a_mode_the_material_already_gives_is_kept():
    stage = ramp_stage(authored="min")
    assert physx_friction(stage, ROOT) == 1
    assert modes(stage) == {"ramp": "max", "block": "min"}


def test_mujoco_holds_a_slippery_block_on_a_rough_ramp_and_says_when_physx_would_not():
    assert math.tan(math.radians(SLOPE)) > (0.5 + 0.1) / 2                # their average would let it slide
    stage = ramp_stage(mu_ramp=0.5, mu_block=0.1)
    moved, report = slide(stage)
    assert moved < 0.005, moved                                           # the higher of the two (0.5) holds it
    assert any(n.startswith("friction: materials from 0.1 to 0.5 combined by average") for n in report["notes"]), report
    physx_friction(stage, ROOT)
    moved, report = slide(stage)
    assert moved < 0.005 and not any(n.startswith("friction:") for n in report["notes"]), report
    moved, _ = slide(ramp_stage(mu_ramp=0.1, mu_block=0.1))
    assert moved > 0.05, moved                                            # and it does slide when both are slippery


def test_to_stage_sets_the_mode_on_the_materials_it_finds(scene, tmp_path):
    scene.add_box((0.4, 0.02, 0.4), (0, -0.01, 0), name="table")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mat = UsdShade.Material.Define(stage, f"{ROOT}/Materials/steel")      # as an object's own file brings one
    UsdPhysics.MaterialAPI.Apply(mat.GetPrim()).CreateStaticFrictionAttr(0.7)
    scene.to_stage(stage, ROOT, physics=True)
    assert modes(stage) == {"steel": "max"}
