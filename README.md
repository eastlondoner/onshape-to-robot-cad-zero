# onshape-to-robot-cad-zero

An independent Python processor and command-line wrapper for [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot). It exports a URDF whose zero configuration follows the effective revolute mate frames in Onshape.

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

## Scope

- Supports one open tree of independent top-level revolute mates. Use the pinned exporter version. Nested articulated subassemblies, patterns of driven joints, coupled joints, closed chains and sliders are outside scope.
- Verifies mate angles against effective connector frames. Accounts for entity ordering and inverted mates, moves downstream parts and frames, and restores enabled limits. Explicit configuration overrides and upstream defaults for missing limits still apply.
- CAD zero can differ from a hardware encoder zero. Verify actuator mapping, physical limits and clearance separately before hardware use.

## Development

```sh
uv run --with pytest pytest -q
uv build
```

The tests use synthetic data and require no Onshape account.
