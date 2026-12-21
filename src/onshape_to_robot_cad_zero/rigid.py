"""Identify rigid mounts split into separate trees by the upstream exporter."""

from collections import defaultdict

import numpy as np
from onshape_to_robot.assembly import Assembly
from onshape_to_robot.robot import Link, Robot


def _rigid(assembly: Assembly, mates: list[dict]) -> bool:
    translations = []
    rotations = []
    for mate in mates:
        kind = mate["mateType"]
        if kind not in {"PLANAR", "PARALLEL", "SLIDER"}:
            return False
        first, second = [
            assembly.get_occurrence_transform(e["matedOccurrence"])
            @ assembly.get_mate_transform(e)
            for e in mate["matedEntities"]
        ]
        x, y, z = second[:3, :3].T
        delta = second[:3, :3].T @ (first[:3, 3] - second[:3, 3])
        if not np.isfinite(delta).all() or not np.allclose(
            first[:3, 2], z, atol=1e-8, rtol=0
        ):
            return False
        rotations.extend((x, y))
        if kind == "SLIDER":
            if not np.allclose(first[:3, :3], second[:3, :3], atol=1e-8, rtol=0):
                return False
            if np.linalg.norm(delta[:2]) > 1e-8:
                return False
            rotations.append(z)
            translations.extend((x, y))
        elif kind == "PLANAR":
            if abs(delta[2]) > 1e-8:
                return False
            translations.append(z)

        limits = mate.get("mateLimits", {})
        for i, axis in enumerate("XYZ"):
            low = limits.get(f"limit{axis}Min")
            if low is not None and low == limits.get(f"limit{axis}Max"):
                if not np.allclose(first[:3, i], second[:3, i], atol=1e-8, rtol=0):
                    return False
                if not np.isclose(delta[i], low, atol=1e-8, rtol=0):
                    return False
                translations.append(second[:3, i])

    # Once all rotations are blocked, each linear constraint acts on the same translation.
    return all(
        len(rows) >= 3 and np.linalg.matrix_rank(rows, tol=1e-6) == 3
        for rows in (rotations, translations)
    )


def rigid_mounts(assembly: Assembly, robot: Robot) -> dict[Link, Link]:
    """Return secondary roots fixed directly to links of the first tree."""
    if len(robot.base_links) == 1:
        return {}
    if not robot.base_links:
        raise ValueError("Missing base link")
    base, *other = robot.base_links
    body_ids = dict(zip(robot.base_links, assembly.root_nodes, strict=True))
    trees = {root: root for root in robot.base_links}
    dofs = {d.name: d for d in assembly.dofs}
    for joint in robot.joints:
        body_ids[joint.child] = dofs[joint.name].other_body(body_ids[joint.parent])
        trees[joint.child] = trees[joint.parent]
    links = {body: link for link, body in body_ids.items()}
    groups = defaultdict(lambda: defaultdict(list))
    for mate, a, b in assembly.feature_mating_two_occurrences():
        host = links.get(assembly.instance_body.get(a))
        root = links.get(assembly.instance_body.get(b))
        if host is None or root is None or trees[host] is trees[root]:
            continue
        if trees[root] is base:
            host, root = root, host
        if trees[host] is not base or root not in other:
            raise ValueError(
                f"Unsupported connection between {host.name} and {root.name}"
            )
        paths = tuple(
            sorted(tuple(e["matedOccurrence"]) for e in mate["matedEntities"])
        )
        groups[root][host, paths].append(mate)

    mounts = {}
    frames = defaultdict(set)
    for root in other:
        candidates = groups[root]
        if root.fixed or len(candidates) != 1:
            raise ValueError(
                f"{root.name}: expected a unique attachment to the main tree"
            )
        (host, _), mates = next(iter(candidates.items()))
        if not _rigid(assembly, mates):
            raise ValueError(f"{root.name}: mates to {host.name} do not prove rigidity")
        frames[host].update(host.frames)
        if frames[host].intersection(root.frames):
            raise ValueError(f"{root.name}: duplicate frame on {host.name}")
        frames[host].update(root.frames)
        mounts[root] = host
    return mounts
