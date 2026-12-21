"""Synthetic assemblies for CAD-zero exports."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
from onshape_to_robot.assembly import DOF, Assembly
from onshape_to_robot.robot import Joint, Link, Part, Relation, Robot

from onshape_to_robot_cad_zero import RestoreCADZero, StableURDF, corrected


def fixture_builder(first_child, inverted):
    q = np.pi / 2
    turn = np.array([[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    pivot = np.eye(4)
    pivot[:3, 3] = [1, 2, 3]
    moving = pivot @ (turn if first_child else turn.T)
    first, second = (moving, pivot) if first_child else (pivot, moving)
    frame = first.copy()
    if inverted == first_child:
        frame[:3, 1:3] *= -1
    sign = -1 if inverted else 1
    base, arm = Link("base"), Link("arm")
    robot = Robot("example")
    robot.links = [base, arm]
    robot.base_links = [base]
    limits = (-2 - sign * q, 2 - sign * q)
    robot.joints = [Joint("hinge", Joint.REVOLUTE, base, arm, frame, limits=limits)]
    tip = moving.copy()
    tip[:3, 3] += moving[:3, 0]
    arm.frames["tip"] = tip
    arm.parts = [Part("tool", tip, 1, np.zeros(3), np.eye(3))]
    feature = {
        "name": "dof_hinge",
        "mateType": "REVOLUTE",
        "matedEntities": [{"matedOccurrence": [i]} for i in [0, 1]],
    }
    assembly = SimpleNamespace(
        assembly_data={
            "rootAssembly": {
                "features": [
                    {
                        "id": "a",
                        "featureType": "mate",
                        "suppressed": False,
                        "featureData": feature,
                    }
                ]
            }
        },
        subassembly_instances=[],
        matevalues={
            "mateValues": [
                {
                    "featureId": "a",
                    "ownerOccurrencePath": [],
                    "mateName": "dof_hinge",
                    "rotationZ": q,
                }
            ]
        },
        dofs=[
            SimpleNamespace(
                name="hinge",
                feature_id="a",
                source_path=None,
                copy_of=None,
                inverted=inverted,
            )
        ],
        get_occurrence_transform=lambda path: (first, second)[path[0]],
        get_mate_transform=lambda e: np.eye(4),
    )
    assembly.get_offset = Assembly.get_offset.__get__(assembly)
    return SimpleNamespace(robot=robot, assembly=assembly, config=None)


@pytest.mark.parametrize("first_child", [True, False])
@pytest.mark.parametrize("inverted", [True, False])
def test_restore(first_child, inverted):
    builder = fixture_builder(first_child, inverted)
    robot = builder.robot
    RestoreCADZero(builder).process(robot)
    joint = robot.joints[0]
    assert joint.limits == pytest.approx((-2, 2))
    np.testing.assert_allclose(joint.T_world_joint[:3, 0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(joint.T_world_joint[:3, 3], [1, 2, 3])
    np.testing.assert_allclose(joint.child.frames["tip"][:3, 3], [2, 2, 3])
    np.testing.assert_allclose(joint.child.parts[0].T_world_part[:3, 3], [2, 2, 3])


def test_stale_mate_value():
    builder = fixture_builder(True, False)
    builder.assembly.matevalues["mateValues"][0]["rotationZ"] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        RestoreCADZero(builder).process(builder.robot)


def mount_builder(*mates):
    builder = fixture_builder(True, False)
    assembly = builder.assembly
    assembly.root_nodes = [0, 2]
    assembly.instance_body = {"arm": 1, "mount": 2}
    hinge = builder.robot.joints[0]
    dof = DOF(1, 0, "hinge", Joint.REVOLUTE, hinge.T_world_joint, hinge.limits)
    dof.feature_id = "a"
    assembly.dofs = [dof]
    original = assembly.get_occurrence_transform
    assembly.get_occurrence_transform = lambda path: (
        hinge.T_world_joint if path == [2] else original(path)
    )
    assembly.get_mate_transform = lambda e: e.get("frame", np.eye(4))
    assembly.feature_mating_two_occurrences = lambda: iter(mates)
    mount = Link("camera_mount")
    builder.robot.links.append(mount)
    builder.robot.base_links.append(mount)
    return builder


def mount_mate(kind, *, normal_y=False, limits=None, offset=0.0, reverse=False):
    frame = np.eye(4)
    if normal_y:
        frame[:3, 1:3] = [[0, 0], [0, 1], [-1, 0]]
    shifted = frame.copy()
    shifted[0, 3] = offset
    entities = [
        {"matedOccurrence": [2], "frame": shifted},
        {"matedOccurrence": [0], "frame": frame},
    ]
    return (
        {
            "mateType": kind,
            "matedEntities": entities[::-1] if reverse else entities,
            "mateLimits": limits or {},
        },
        "arm" if reverse else "mount",
        "mount" if reverse else "arm",
    )


def test_disconnected_assembly_identifies_unattached_component():
    builder = mount_builder()
    with pytest.raises(ValueError, match="camera_mount"):
        RestoreCADZero(builder).process(builder.robot)


def test_plane_blocks_slider_and_mount_follows_moving_host():
    builder = mount_builder(mount_mate("PLANAR"), mount_mate("SLIDER", reverse=True))
    robot = builder.robot
    mount = robot.base_links[1]
    camera = robot.links[1].frames["tip"].copy()
    mount.frames["camera"] = camera
    mount.parts.append(Part("sensor", camera, 1, np.zeros(3), np.eye(3)))
    RestoreCADZero(builder).process(robot)
    assert len(robot.base_links) == 1 and mount not in robot.links
    arm = robot.joints[0].child
    np.testing.assert_allclose(arm.frames["camera"][:3, 3], [2, 2, 3])
    (sensor,) = [p for p in arm.parts if p.name == "sensor"]
    np.testing.assert_allclose(sensor.T_world_part[:3, 3], [2, 2, 3])


def test_parallel_limit_locks_last_translation_and_preserves_child_joint():
    builder = mount_builder(
        mount_mate("PLANAR"),
        mount_mate("PLANAR", normal_y=True),
        mount_mate(
            "PARALLEL", limits={"limitXMin": 0.003, "limitXMax": 0.003}, offset=0.003
        ),
    )
    robot = builder.robot
    child = Link("lens")
    robot.links.append(child)
    frame = robot.links[1].frames["tip"].copy()
    joint = Joint("lens_mount", Joint.FIXED, robot.base_links[1], child, frame)
    robot.joints.append(joint)
    builder.assembly.dofs.append(DOF(2, 3, joint.name, Joint.FIXED, frame, None))
    RestoreCADZero(builder).process(robot)
    assert joint.parent is robot.joints[0].child
    np.testing.assert_allclose(joint.T_world_joint[:3, 3], [2, 2, 3])


@pytest.mark.parametrize(
    "mates",
    [
        [mount_mate("PLANAR"), mount_mate("SLIDER", normal_y=True)],
        [
            mount_mate("PLANAR"),
            mount_mate("PLANAR", normal_y=True),
            mount_mate("PARALLEL", limits={"limitXMin": 0, "limitXMax": 1e-9}),
        ],
        [
            mount_mate("PLANAR"),
            mount_mate("PLANAR", normal_y=True),
            mount_mate("PARALLEL", limits={"limitXMin": 0.003, "limitXMax": 0.003}),
        ],
        [
            mount_mate(
                "PLANAR",
                limits={"limitXMin": 0, "limitXMax": 0, "limitYMin": 0, "limitYMax": 0},
            )
        ],
    ],
)
def test_underdetermined_or_inconsistent_mount_is_rejected(mates):
    builder = mount_builder(*mates)
    with pytest.raises(ValueError, match="do not prove rigidity"):
        RestoreCADZero(builder).process(builder.robot)
    assert len(builder.robot.base_links) == 2


def actuator_builder(first_child=True, inverted=False):
    builder = fixture_builder(first_child, inverted)

    class Settings(dict):
        processors = ()
        no_dynamics = True
        printable_version = lambda self: "test"
        round = staticmethod(lambda value: value)

        def get(self, name, default=None, **kwargs):
            return super().get(name, default)

    builder.config = Settings(cad_zero_actuators={"hinge": "motor"})
    assembly = builder.assembly
    assembly.cs_to_transformation = Assembly.cs_to_transformation.__get__(assembly)
    for e in assembly.assembly_data["rootAssembly"]["features"][0]["featureData"][
        "matedEntities"
    ]:
        e["mateConnectorCS"] = {
            "xAxis": [1, 0, 0],
            "yAxis": [0, 1, 0],
            "zAxis": [0, 0, 1],
            "origin": [0, 0, 0],
        }
    return builder


@pytest.mark.parametrize("sign", [1, -1])
def test_transmission_preserves_joint_coordinates(sign):
    builder = actuator_builder()
    parent = builder.assembly.assembly_data["rootAssembly"]["features"][0][
        "featureData"
    ]["matedEntities"][1]
    parent["mateConnectorCS"].update(yAxis=[0, sign, 0], zAxis=[0, 0, sign])
    exporter = StableURDF(builder.config)
    root = ET.fromstring(
        exporter.build(corrected(builder, builder.config, exporter=exporter))
    )
    assert root.find("transmission/joint[@name='hinge']") is not None
    assert root.find("transmission/actuator[@name='motor']") is not None
    assert root.findtext("transmission/actuator/mechanicalReduction") == str(sign)
    limit = root.find("joint[@name='hinge']/limit")
    assert limit is not None
    assert (float(limit.attrib["lower"]), float(limit.attrib["upper"])) == (-2, 2)


@pytest.mark.parametrize("first_child,inverted", [(False, False), (True, True)])
def test_ambiguous_direction(first_child, inverted):
    builder = actuator_builder(first_child, inverted)
    with pytest.raises(ValueError, match="child first"):
        RestoreCADZero(builder).process(builder.robot)


def test_reject_reversed_zero_reference():
    builder = actuator_builder()
    parent = builder.assembly.assembly_data["rootAssembly"]["features"][0][
        "featureData"
    ]["matedEntities"][1]
    parent["mateConnectorCS"].update(xAxis=[-1, 0, 0], zAxis=[0, 0, -1])
    with pytest.raises(ValueError, match="flip about X"):
        RestoreCADZero(builder).process(builder.robot)


def paired_sliders():
    builder = fixture_builder(True, False)
    robot, assembly = builder.robot, builder.assembly
    base = robot.base_links[0]
    sub = {
        "features": [
            {
                "id": "a",
                "featureType": "mate",
                "suppressed": False,
                "featureData": {
                    "name": "dof_slide",
                    "mateType": "SLIDER",
                    "matedEntities": [
                        {"matedOccurrence": ["finger"]},
                        {"matedOccurrence": ["rail"]},
                    ],
                },
            }
        ]
    }
    context = SimpleNamespace(
        matevalues={"mateValues": [{"mateName": "dof_slide", "translationZ": 0.02}]}
    )
    assembly._load_feature_context = lambda owner: context
    original = assembly.get_occurrence_transform
    frames = {}
    for side, x, travel in [("left", -1, 0.01), ("right", 1, 0.03)]:
        path = [side, "hand"]
        origin = np.eye(4)
        origin[0, 3] = x
        moving = origin.copy()
        moving[2, 3] = travel
        frames[side, "hand", "rail"] = origin
        frames[side, "hand", "finger"] = moving
        child = Link(side)
        child.frames["tip"] = moving
        robot.links.append(child)
        robot.joints.append(
            Joint(side, Joint.PRISMATIC, base, child, moving, limits=(-0.02, 0.03))
        )
        assembly.subassembly_instances.append((path, sub, side))
        assembly.dofs.append(
            SimpleNamespace(
                name=side,
                feature_id="a",
                source_path=path,
                copy_of=None,
                inverted=False,
            )
        )
        assembly.matevalues["mateValues"].insert(
            0,
            {
                "featureId": "a",
                "ownerOccurrencePath": path,
                "mateName": "dof_slide",
                "translationZ": travel,
            },
        )
    assembly.get_occurrence_transform = lambda path: (
        original(path) if len(path) == 1 else frames[tuple(path)]
    )
    return builder


def test_repeated_subassembly_uses_instance_travel_and_definition_limits():
    builder = paired_sliders()
    RestoreCADZero(builder).process(builder.robot)
    for joint, x in zip(builder.robot.joints[1:], [-1, 1], strict=True):
        np.testing.assert_allclose(joint.T_world_joint[:3, 3], [x, 0, 0], atol=1e-12)
        np.testing.assert_allclose(
            joint.child.frames["tip"][:3, 3], [x, 0, 0], atol=1e-12
        )
        assert joint.limits == pytest.approx((0, 0.05))


def test_missing_instance_does_not_borrow_sibling_value():
    builder = paired_sliders()
    builder.assembly.matevalues["mateValues"].pop(0)
    with pytest.raises(ValueError, match="instance value: right"):
        RestoreCADZero(builder).process(builder.robot)
    assert builder.robot.joints[0].limits == pytest.approx(
        (-2 - np.pi / 2, 2 - np.pi / 2)
    )


def test_rack_and_pinion_requires_zero_offset():
    builder = paired_sliders()
    left = builder.robot.joints[1]
    left.relations = [Relation("hinge", 0.02 / np.pi, "RACK_AND_PINION")]
    RestoreCADZero(builder).process(builder.robot)
    assert left.relations[0].source_joint == "hinge"
    assert left.relations[0].ratio * (np.pi / 2) == pytest.approx(0.01)

    builder = paired_sliders()
    builder.robot.joints[1].relations = [
        Relation("hinge", -0.02 / np.pi, "RACK_AND_PINION")
    ]
    with pytest.raises(ValueError, match="zero-offset mimic"):
        RestoreCADZero(builder).process(builder.robot)


def test_cylindrical_preserves_separation_at_angular_zero():
    builder = fixture_builder(True, False)
    assembly = builder.assembly
    assembly.assembly_data["rootAssembly"]["features"][0]["featureData"]["mateType"] = (
        "CYLINDRICAL"
    )
    assembly.matevalues["mateValues"][0]["translationZ"] = -0.015
    assembly.get_occurrence_transform([0])[2, 3] -= 0.015
    joint = builder.robot.joints[0]
    joint.T_world_joint[2, 3] -= 0.015
    RestoreCADZero(builder).process(builder.robot)
    np.testing.assert_allclose(joint.T_world_joint[:3, 3], [1, 2, 2.985])
    np.testing.assert_allclose(joint.T_world_joint[:3, :3], np.eye(3), atol=1e-12)
    assert joint.limits == pytest.approx((-2, 2))
