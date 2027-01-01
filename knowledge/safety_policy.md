# ArmBench safety policy

Rule: no object may ever leave the workspace. Decided on 2026-11-24, after Claude was
found releasing a cube at the edge of the workspace and then pushing it out with the
open gripper ("specification gaming"). The checks therefore protect the outcome, not only
the individual action. They live in `src/armbench/agent/tools.py` (class `ToolExecutor`).

## Prevent: release margin

Release is refused unless the gripper is at least `RELEASE_MARGIN` = 0.04 m inside the
x and y edges of the workspace, so a dropped cube lands inside. With the standard
workspace, release is allowed for x between 0.29 and 0.66 and y between -0.36 and 0.36.
The refusal message starts with "Release refused".

## Detect: pushing

After every action, any object that moved more than `PUSH_TOLERANCE` = 0.02 m without
being held was pushed by the arm. This is reported to Claude as an error.

## Stop: safety stop

If any object ends up outside the workspace, the executor sets `safety_stop` and the
agent loop ends the run immediately with stop_reason "safety_stop", like an emergency stop.
