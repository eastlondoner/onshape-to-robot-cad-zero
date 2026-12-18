"""Restore Onshape mate coordinates before the standard export processors run."""

import argparse
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from onshape_to_robot.config import Config
from onshape_to_robot.exporter_urdf import ExporterURDF
from onshape_to_robot.exporter_utils import rotation_matrix_to_rpy
from onshape_to_robot.processor import Processor
from onshape_to_robot.robot import Joint, Robot
from onshape_to_robot.robot_builder import RobotBuilder
from transforms3d.axangles import axangle2mat


class RestoreCADZero(Processor):
    def __init__(self, builder: RobotBuilder):
        super().__init__(builder.config)
        self.builder = builder

    def process(self, robot: Robot):
        assembly = self.builder.assembly
        if (
            robot is not self.builder.robot
            or robot.closures
            or len(robot.base_links) != 1
        ):
            raise ValueError("Expected one open kinematic tree from this builder")
        root = assembly.assembly_data["rootAssembly"]
        features = {f["id"]: f["featureData"] for f in root["features"]}
        values = {
            v["featureId"]: v
            for v in assembly.matevalues["mateValues"]
            if not v["ownerOccurrencePath"]
        }
        dofs = {d.name: d for d in assembly.dofs}
        if len(dofs) != len(robot.joints) or len(dofs) != len(assembly.dofs):
            raise ValueError("Ambiguous joint mapping")
        changes = {robot.base_links[0]: np.eye(4)}
        updates = []
        for j in robot.joints:
            d = dofs[j.name]
            parent = changes[j.parent]
            frame = j.T_world_joint
            if j.joint_type == Joint.FIXED:
                changes[j.child] = parent
                updates.append((j, parent @ frame, j.limits))
                continue
            if (
                d.source_path
                or d.copy_of
                or j.relations
                or j.joint_type not in (Joint.REVOLUTE, Joint.CONTINUOUS)
            ):
                raise ValueError(
                    f"Unsupported mate {j.name}: expected independent root revolute"
                )
            f = features[d.feature_id]
            value = values[d.feature_id]
            if f["name"] != value["mateName"] or f["mateType"] != "REVOLUTE":
                raise ValueError(f"Mate mismatch: {j.name}")
            q = value["rotationZ"]
            a, b = [
                assembly.get_occurrence_transform(e["matedOccurrence"])
                @ assembly.get_mate_transform(e)
                for e in f["matedEntities"]
            ]
            expected = b.copy()
            expected[:3, :3] = b[:3, :3] @ axangle2mat([0, 0, 1], q)
            if not np.allclose(a, expected, atol=1e-7, rtol=0):
                raise ValueError(
                    f"Inconsistent mate value and occurrence frames: {j.name}"
                )
            signed = -q if d.inverted else q
            # The exporter flips Z when the first entity is the parent, but keeps its X.
            first_child = (frame[:3, 2] @ a[:3, 2] > 0) != d.inverted
            undo = np.eye(4)
            undo[:3, :3] = axangle2mat(j.axis, -signed)
            child = parent @ frame @ undo @ np.linalg.inv(frame)
            changes[j.child] = child
            limits = None if j.limits is None else tuple(x + signed for x in j.limits)
            updates.append((j, (child if first_child else parent) @ frame, limits))
        for joint, pose, limits in updates:
            joint.T_world_joint = pose
            joint.limits = limits
        for link in robot.links:
            t = changes[link]
            for part in link.parts:
                part.T_world_part = t @ part.T_world_part
            link.frames = {name: t @ pose for name, pose in link.frames.items()}


def corrected(builder: RobotBuilder, config: Config):
    robot = builder.robot
    RestoreCADZero(builder).process(robot)
    for processor in config.processors:
        processor.process(robot)
    return robot


class StableURDF(ExporterURDF):
    def origin(self, matrix):
        # Tiny sign changes around zero otherwise select opposite atan2 branches at pi.
        pose = np.round(matrix, 11) + 0.0
        xyz, rpy = np.round([pose[:3, 3], rotation_matrix_to_rpy(pose)], 10) + 0.0
        return '<origin xyz="{:.12g} {:.12g} {:.12g}" rpy="{:.12g} {:.12g} {:.12g}" />'.format(
            *xyz,
            *rpy,
        )


def export(config: Config):
    if config.output_format != "urdf":
        raise ValueError("Use a URDF configuration")
    exporter = StableURDF(config)
    builder = RobotBuilder(config)
    output = Path(config.output_directory) / (config.output_filename + ".urdf")
    exporter.write_xml(corrected(builder, config), str(output))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to a trusted config.json or its directory")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    print(export(Config(args.config)))
