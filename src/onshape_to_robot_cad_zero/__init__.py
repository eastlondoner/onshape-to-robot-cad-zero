"""Restore Onshape mate coordinates before the standard export processors run."""

import argparse
import logging
import xml.etree.ElementTree as ET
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

from onshape_to_robot_cad_zero.rigid import rigid_mounts


def connector_sign(assembly, feature, first_child, inverted):
    name = feature["name"]
    if not first_child or inverted:
        raise ValueError(f"{name}: require child first and no exporter inversion")
    sign = 1
    for index, entity in enumerate(feature["matedEntities"]):
        raw = assembly.cs_to_transformation(entity["mateConnectorCS"])
        effective = assembly.get_mate_transform(entity)
        if np.allclose(raw, effective, atol=1e-7, rtol=0):
            continue
        if index != 1 or not np.allclose(
            raw @ np.diag([1, -1, -1, 1]), effective, atol=1e-7, rtol=0
        ):
            raise ValueError(f"{name}: only a parent flip about X is supported")
        sign = -1
    return sign


def _mate_coordinate(assembly, joint, path, feature, value):
    kind = feature["mateType"]
    if feature["name"] != value["mateName"]:
        raise ValueError(f"Mate mismatch: {joint.name}")
    motion = np.eye(4)
    if kind == "SLIDER" and joint.joint_type == Joint.PRISMATIC:
        q = value["translationZ"]
        motion[2, 3] = q
    elif kind in ("REVOLUTE", "CYLINDRICAL") and joint.joint_type in (
        Joint.REVOLUTE,
        Joint.CONTINUOUS,
    ):
        q = value["rotationZ"]
        motion[:3, :3] = axangle2mat([0, 0, 1], q)
        if kind == "CYLINDRICAL":
            # Upstream models only rotation, retaining the solved axial separation.
            motion[2, 3] = value["translationZ"]
    else:
        raise ValueError(f"Unsupported mate {joint.name}: {kind}")

    first, second = [
        assembly.get_occurrence_transform(path + entity["matedOccurrence"])
        @ assembly.get_mate_transform(entity)
        for entity in feature["matedEntities"]
    ]
    if not np.allclose(first, second @ motion, atol=1e-7, rtol=0):
        raise ValueError(f"Inconsistent mate value and occurrence frames: {joint.name}")
    return q, first


def _restore_limits(assembly, owner, dof, feature, limits):
    if limits is None:
        return None
    # 1.11 subtracts the definition's own pose, which can differ from every instance.
    values = (
        assembly._load_feature_context(owner).matevalues
        if dof.source_path
        else assembly.matevalues
    )
    offset = assembly.get_offset(feature["name"], values)
    if offset is None:
        return limits
    shift = -offset if dof.inverted else offset
    return tuple(x + shift for x in limits)


def _validate_relations(joints, positions):
    for joint in joints:
        if not joint.relations:
            continue
        if len(joint.relations) != 1:
            raise ValueError(f"{joint.name}: URDF supports only one mimic source")
        relation = joint.relations[0]
        source = relation.source_joint
        if source not in positions or source == joint.name:
            raise ValueError(f"{joint.name}: invalid mimic source {source}")
        if not np.isclose(
            positions[joint.name], positions[source] * relation.ratio, atol=1e-8, rtol=0
        ):
            raise ValueError(f"{joint.name}: expected a zero-offset mimic of {source}")


class RestoreCADZero(Processor):
    def __init__(self, builder: RobotBuilder):
        super().__init__(builder.config)
        self.builder = builder
        self.actuators = (
            builder.config.get("cad_zero_actuators", {}) if builder.config else {}
        )
        self.signs = {}

    def process(self, robot: Robot):
        assembly = self.builder.assembly
        if robot is not self.builder.robot or robot.closures:
            raise ValueError("Expected one open kinematic tree from this builder")
        owners = {tuple(path): sub for path, sub, _ in assembly.subassembly_instances}
        owners[()] = assembly.assembly_data["rootAssembly"]
        features = {
            (path, f["id"]): f["featureData"]
            for path, owner in owners.items()
            for f in owner.get("features", [])
            if f["featureType"] == "mate" and not f["suppressed"]
        }
        if not assembly.matevalues:
            raise ValueError("Missing Onshape assembly mate values")
        values = {}
        for value in assembly.matevalues["mateValues"]:
            key = (tuple(value["ownerOccurrencePath"]), value["featureId"])
            if key in values:
                raise ValueError(f"Ambiguous mate value: {key}")
            values[key] = value
        dofs = {d.name: d for d in assembly.dofs}
        if not isinstance(self.actuators, dict) or any(
            not isinstance(a, str) or not a.strip() for a in self.actuators.values()
        ):
            raise ValueError(
                "cad_zero_actuators must map joint names to actuator names"
            )
        if len(set(self.actuators.values())) != len(self.actuators):
            raise ValueError("Each actuator must drive exactly one joint")
        missing = self.actuators.keys() - {
            j.name
            for j in robot.joints
            if j.joint_type == Joint.REVOLUTE and not j.relations
        }
        if missing:
            raise ValueError(f"Expected bounded revolute joints: {sorted(missing)}")
        if len(dofs) != len(robot.joints) or len(dofs) != len(assembly.dofs):
            raise ValueError("Ambiguous joint mapping")
        mounts = rigid_mounts(assembly, robot)
        changes = {robot.base_links[0]: np.eye(4)}
        updates = []
        positions = {}
        for j in robot.joints:
            d = dofs[j.name]
            parent = changes[mounts.get(j.parent, j.parent)]
            frame = j.T_world_joint
            if j.joint_type == Joint.FIXED:
                changes[j.child] = parent
                updates.append((j, parent @ frame, j.limits))
                continue
            if d.copy_of:
                raise ValueError(f"Unsupported patterned mate: {j.name}")
            path = d.source_path or []
            key = (tuple(path), d.feature_id)
            if key not in features or key not in values:
                raise ValueError(f"Missing mate definition or instance value: {j.name}")
            feature = features[key]
            q, first = _mate_coordinate(assembly, j, path, feature, values[key])
            signed = -q if d.inverted else q
            positions[j.name] = signed
            # The exporter flips Z when the first entity is the parent, but keeps its X.
            first_child = (frame[:3, 2] @ first[:3, 2] > 0) != d.inverted
            if j.name in self.actuators:
                if feature["mateType"] != "REVOLUTE":
                    raise ValueError(f"{j.name}: transmissions require a revolute mate")
                self.signs[j.name] = connector_sign(
                    assembly, feature, first_child, d.inverted
                )
            undo = np.eye(4)
            if j.joint_type == Joint.PRISMATIC:
                undo[:3, 3] = -signed * j.axis
            else:
                undo[:3, :3] = axangle2mat(j.axis, -signed)
            child = parent @ frame @ undo @ np.linalg.inv(frame)
            changes[j.child] = child
            limits = _restore_limits(
                assembly, owners[tuple(path)], d, feature, j.limits
            )
            if j.name in self.actuators and (
                limits is None or not np.allclose(j.axis, [0, 0, 1])
            ):
                raise ValueError(f"{j.name}: require mate limits and local +Z axis")
            updates.append((j, (child if first_child else parent) @ frame, limits))
        _validate_relations(robot.joints, positions)
        for root, host in mounts.items():
            logging.getLogger(__name__).info(
                "Rigid attachment: %s to %s", root.name, host.name
            )
            host.parts.extend(root.parts)
            host.frames.update(root.frames)
            robot.links.remove(root)
            robot.base_links.remove(root)
        for joint, pose, limits in updates:
            joint.parent = mounts.get(joint.parent, joint.parent)
            joint.T_world_joint = pose
            joint.limits = limits
        for link in robot.links:
            t = changes[link]
            for part in link.parts:
                part.T_world_part = t @ part.T_world_part
            link.frames = {name: t @ pose for name, pose in link.frames.items()}


def corrected(builder: RobotBuilder, config: Config, *, exporter=None):
    robot = builder.robot
    restore = RestoreCADZero(builder)
    restore.process(robot)
    for processor in config.processors:
        processor.process(robot)
    if restore.signs:
        if exporter is None:
            raise ValueError("Use export() for CAD transmissions")
        exporter.transmissions = {
            name: (restore.actuators[name], sign)
            for name, sign in restore.signs.items()
        }
    return robot


class StableURDF(ExporterURDF):
    def __init__(self, config=None):
        super().__init__(config)
        self.transmissions = {}

    def build(self, robot):
        xml = super().build(robot)
        if not self.transmissions:
            return xml
        root = ET.fromstring(xml)
        entries = []
        for name, (actuator, sign) in self.transmissions.items():
            joints = [j for j in root.findall("joint") if j.get("name") == name]
            if len(joints) != 1 or joints[0].get("type") != "revolute":
                raise ValueError(f"{name}: missing or changed output joint")
            for existing in root.findall("transmission"):
                if (
                    existing.get("name") == f"{name}_transmission"
                    or any(j.get("name") == name for j in existing.findall("joint"))
                    or any(
                        a.get("name") == actuator for a in existing.findall("actuator")
                    )
                ):
                    raise ValueError(f"{name}: conflicting transmission")
            node = ET.SubElement(root, "transmission", name=f"{name}_transmission")
            ET.SubElement(
                node, "type"
            ).text = "transmission_interface/SimpleTransmission"
            ET.SubElement(node, "joint", name=name)
            motor = ET.SubElement(node, "actuator", name=actuator)
            ET.SubElement(motor, "mechanicalReduction").text = str(sign)
            entries.append(ET.tostring(node, encoding="unicode"))
        self.xml = xml.removesuffix("</robot>") + "".join(entries) + "</robot>"
        return self.xml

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
    exporter.write_xml(corrected(builder, config, exporter=exporter), str(output))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to a trusted config.json or its directory")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    print(export(Config(args.config)))
