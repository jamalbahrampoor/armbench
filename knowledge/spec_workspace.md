# ArmBench specification: workspace and geometry

The numbers in this document are the source of truth. Code constants and tests must
match them. If the code and a test disagree about one of these values, whichever one
differs from this specification is wrong. A change to these values must first be made
here, then in the code, and then in the tests, in the same pull request.

## Workspace limits

The safe workspace is a box in the robot's base frame (metres):

- x (forward): 0.25 to 0.70
- y (left is positive): -0.40 to 0.40
- z (up): 0.02 to 0.60

Defined in `src/armbench/domain.py` (class `Workspace`). The x limit of 0.70 keeps every
target well inside the Franka Panda's reach (about 0.85 m), where inverse kinematics is
reliable. Tests in `tests/test_safety.py` and `tests/test_sim.py` deliberately use
positions close to these edges (for example x = 0.68) to check the boundaries. They are
correct as long as the limits above hold.

## Objects

- The test object is a red cube with 5 cm sides, so `CUBE_HALF_SIZE` = 0.025 and a cube
  resting on the floor has its centre at z = 0.025.
- At reset, the cube is placed at a random position with x between 0.45 and 0.60 and y
  between -0.15 and 0.15, drawn from the seeded random generator (same seed, same place).

## Motion accuracy

- A `move_to` counts as successful when the gripper is within 1 cm of the target
  (`POSITION_TOLERANCE` = 0.01 in `src/armbench/sim/world.py`) and the arm is still.
- So the gripper can end up to 1 cm away from a commanded point. Tests must not depend
  on landing exactly on a boundary value.
- The simulation is deterministic: the same seed and the same commands give the same result.
