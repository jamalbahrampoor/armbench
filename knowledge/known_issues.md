# ArmBench known issues and past incidents

Each entry: symptom, root cause, fix, and where the fix lives. Add a new entry whenever
a failure takes more than a few minutes to understand.

## Cube crushed after a failed grasp (fixed)

Symptom: an intermittent safety stop, with the cube's z well below the normal 0.025
(for example 0.0159, below the workspace z_min of 0.02).
Root cause: a failed grasp left the fingers closed. On the next descent the closed
fingers pressed the cube into the floor.
Fix: after a failed grasp, `ToolExecutor` reopens the gripper and returns "Nothing
within reach to grasp. Gripper reopened." as an error. Regression test:
`test_fail_to_grasp_with_closed_fingers` in `tests/test_safety_integration.py`.

## CI fails with ModuleNotFoundError: numpy (fixed)

Symptom: every test fails during collection on GitHub Actions (Linux), but passes on
Windows.
Root cause: the Linux build of PyBullet imports numpy, which was not a declared dependency.
Fix: `numpy>=2` in the dependencies in `pyproject.toml`. Category: environment.

## PyBullet only installs on Python 3.11 in CI

PyBullet's prebuilt Linux wheels stop at Python 3.11, so CI and the Docker image use
Python 3.11. Errors about building PyBullet from source, or a missing compiler, on a
newer Python are an environment problem, not a code problem.

## Check failed by a tiny amount (fixed)

Symptom: an eval check failed with a value like y = 0.149964 against a limit of 0.15.
Root cause: physics simulation never lands exactly on a number; a strict comparison
fails by fractions of a millimetre.
Fix: eval checks take a tolerance (`cube_y_at_least(min_y, tol=0.005)`). Tests comparing
positions should use `pytest.approx` or a tolerance, never strict equality.

## PyBullet DLL blocked on Windows (local only)

Symptom: importing pybullet fails on a Windows laptop with an "Application Control
policy" message, or pip installs fail.
Root cause: antivirus software blocking files in the virtual environment.
Fix: add folder exclusions for the project and Python folders. This never affects CI.
