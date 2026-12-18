"""Synthetic revolute joint with a translated pivot and an off-axis tool."""

from types import SimpleNamespace

import numpy as np
import pytest
from onshape_to_robot.robot import Joint, Link, Part, Robot

from onshape_to_robot_cad_zero import RestoreCADZero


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
        "matedEntities": [{"matedOccurrence": i} for i in [0, 1]],
    }
    assembly = SimpleNamespace(
        assembly_data={
            "rootAssembly": {"features": [{"id": "a", "featureData": feature}]}
        },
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
        get_occurrence_transform=lambda i: (first, second)[i],
        get_mate_transform=lambda e: np.eye(4),
    )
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
