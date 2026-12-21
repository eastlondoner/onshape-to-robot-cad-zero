# onshape-to-robot-cad-zero

An independent Python processor and command-line wrapper for [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot). It exports a URDF whose zero configuration follows the effective mate frames in Onshape, including joints inside nested assemblies.

For example, consider a hinge with CAD limits of −30° and +90° posed at +20°. The standard exporter makes that pose URDF zero and shifts the limits to −50° and +70°. This wrapper restores the original −30° and +90° limits. Commanding +20° in the corrected model reproduces the CAD pose.

## Quick start

```sh
pip install onshape-to-robot-cad-zero
onshape-to-robot-cad-zero path/to/config.json
```

Use a trusted [onshape-to-robot configuration](https://onshape-to-robot.readthedocs.io/) with `output_format` set to `urdf`. Configure Onshape credentials as usual in the environment or a local `.env` in the working directory. Use a distinct `output_filename` to avoid overwriting an existing URDF. A pinned Onshape version helps keep the assembly and mate values consistent.

## Python API

```python
from onshape_to_robot.config import Config
from onshape_to_robot_cad_zero import export

path = export(Config("path/to/config.json"))
```

For a custom pipeline, call `RestoreCADZero(builder).process(builder.robot)` once immediately after construction and before other processors. The standard processor list receives only a robot. The wrapper supplies the builder because it owns the mate values. No additional Onshape request is required for the correction. The wrapper runs configured processors and skips shell postprocessing.

## Nested assemblies

Point the configuration at the top-level assembly. Keep the `dof_` mates in
their owning subassemblies. The exporter needs one connected tree.

When upstream produces multiple trees, the wrapper checks for rigid mounts
before restoring joint zeros. It can attach a secondary root directly to a
link of the first tree when a single pair of part occurrences blocks all
three translations and all three rotations. It checks active planar, parallel
and slider mates in a common coordinate system. Equal minimum and maximum
translation limits count only if the solved position matches. For example,
a slider perpendicular to a mating plane cannot slide through that plane.

No mate names or extra settings are required for these mounts. The wrapper
combines the parts and frames in the exported model and leaves Onshape
unchanged. A mount with remaining motion, conflicting evidence, or an
unsupported constraint fails export. Use an explicit fastened mate or the
upstream `fix_` prefix only when the connection is known to be rigid.

Each instance has its own solved pose. A pair of hands can share a part
definition and mate IDs while opening by different amounts. The processor
looks up each value by its full occurrence path and feature ID. It uses that
value to restore the part geometry. To restore limits, it reverses the shift
that the pinned exporter applied using the owning assembly's saved pose.

## Optional actuator transmissions

Only opt in joints whose connector conventions and motor polarity have been verified.
Map exported joint names to unique actuator names in the configuration.
For nested joints, include the instance prefix from the exported name.

```json
{
  "cad_zero_actuators": {
    "hinge": "hinge_motor"
  }
}
```

For a bounded revolute mate, select the moving child first and the parent second.
Set the child connector +Z along positive joint motion and the parent connector
+Z along positive actuator motion. Align both X axes at calibrated zero.
Use secondary +X, no offset, no exporter inversion and local joint axis +Z.
The wrapper compares raw and effective connector transforms. Identity yields
`mechanicalReduction` +1 and a parent half-turn about X yields −1. A legacy
identity mate can pass these geometric checks even if motor polarity is wrong.

The generated top-level URDF `transmission_interface/SimpleTransmission` describes
motor output angles in radians with zero offset. Joint limits stay in joint
coordinates. For a negative sign, actuator bounds are [−upper, −lower].
No motor gearbox ratio, controller interface or ROS 2 hardware configuration
is inferred. A consumer must read the mapping and apply the sign exactly once.
Omitting the mapping preserves the standard CAD-zero export.

## Scope

- Supports revolute, continuous, prismatic and fixed joints in one open tree. A cylindrical mate exports as a single rotation at its solved axial separation. A second sliding degree of freedom requires a separate joint.
- Supports single-source, zero-offset mimic relations such as a rack and pinion. The solved positions must satisfy the exported multiplier. Multiple drivers, nonzero offsets, patterned joint copies and closed chains are unsupported.
- Checks solved coordinates against effective connector frames, accounts for entity order and inversion, moves downstream parts and frames, and restores enabled limits. Explicit configuration overrides and upstream defaults for missing limits still apply.
- CAD zero can differ from a hardware encoder zero. Verify actuator mapping, physical limits and clearance separately before hardware use.

## Development

```sh
uv run --with pytest pytest -q
uv build
```

The tests use synthetic data and require no Onshape account.
