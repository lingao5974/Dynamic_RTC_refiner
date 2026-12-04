from __future__ import annotations

DAIMON_ARM_JOINT_COLUMNS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")
DAIMON_STATE_GRIPPER_COLUMNS = ("gripper",)
DAIMON_ACTION_GRIPPER_COLUMNS = ("gripper",)
DAIMON_PACKAGED_ACTION_FORCE_COLUMNS = (
    "sensor_right_fx",
    "sensor_right_fy",
    "sensor_right_fz",
    "sensor_left_fx",
    "sensor_left_fy",
    "sensor_left_fz",
)
DAIMON_STATE_COLUMNS = DAIMON_ARM_JOINT_COLUMNS + DAIMON_STATE_GRIPPER_COLUMNS
# Force channels may remain in packaged LeRobot rows for compatibility, but
# they are ignored and are not policy action targets.
DAIMON_ACTION_COLUMNS = DAIMON_STATE_COLUMNS
DAIMON_PACKAGED_ACTION_COLUMNS = DAIMON_STATE_COLUMNS + DAIMON_PACKAGED_ACTION_FORCE_COLUMNS

DAIMON_ARM_JOINT_DIM = len(DAIMON_ARM_JOINT_COLUMNS)
DAIMON_STATE_DIM = len(DAIMON_STATE_COLUMNS)
DAIMON_ACTION_DIM = len(DAIMON_ACTION_COLUMNS)

# Backward-compatible aliases for utility scripts that treat the predicted
# control vector as the canonical Daimon robot vector.
DAIMON_ROBOT_COLUMNS = DAIMON_ACTION_COLUMNS
DAIMON_ROBOT_DIM = DAIMON_ACTION_DIM

FTP1_SINGLE_ARM_JOINT_DIM = 7
FTP1_GRIPPER_HAND_SLOT_INDEX = 28
DAIMON_MAX_ACTION_INDEX = 25
DAIMON_RTC_FROZEN_FUTURE_STEPS = 3

# Bump this whenever the raw fields, FTP1 slots, or relative-reference semantics change.
DAIMON_ACTION_LAYOUT_VERSION = "left_arm_v14_indexed_relative_dit_state_rtc3_clean_prefix_max25"

# Tactile RTC uses one fixed chunk-start reference and predicts contact alongside
# robot commands. Keep the legacy layout available for reading older checkpoints.
DAIMON_TACTILE_RTC_LAYOUT_VERSION = "left_arm_v16_chunk_start_relative_tactile_rtc_contact2_row_aligned"
DAIMON_CONTACT_COLUMNS = ("left_contact", "right_contact")
DAIMON_TACTILE_RTC_ACTION_COLUMNS = DAIMON_ACTION_COLUMNS + DAIMON_CONTACT_COLUMNS


def get_daimon_contact_layout_indices(action_dim: int) -> tuple[int, int]:
    """The final two reserved action slots hold left/right binary contact."""
    if action_dim < 2:
        raise ValueError("Contact supervision requires two reserved action slots")
    return action_dim - 2, action_dim - 1


def get_daimon_prediction_start(action_index: int) -> int:
    """Return the first action step that an indexed request may replace."""
    if not 0 <= action_index <= DAIMON_MAX_ACTION_INDEX:
        raise ValueError(f"action_index must be in [0, {DAIMON_MAX_ACTION_INDEX}], got {action_index}")
    if action_index == 0:
        return 0
    return action_index + DAIMON_RTC_FROZEN_FUTURE_STEPS


def get_daimon_ftp1_layout_indices(
    single_arm_action_rep_dim: int,
    arm_side: str = "left",
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return FTP1 indices for six arm joints and one shared gripper field."""
    if arm_side == "right":
        arm_start = 0
    elif arm_side == "left":
        arm_start = single_arm_action_rep_dim
    else:
        raise ValueError(f"arm_side must be 'left' or 'right', got {arm_side!r}")

    arm_joint_start = arm_start + 9
    hand_start = arm_joint_start + FTP1_SINGLE_ARM_JOINT_DIM
    hand_end = arm_start + single_arm_action_rep_dim
    hand_dim = hand_end - hand_start
    if hand_dim < 1:
        raise ValueError(
            "single_arm_action_rep_dim must leave room for the gripper field: "
            f"got {single_arm_action_rep_dim}"
        )

    # Preserve the original Daimon gripper position (slot 28) for the full 48D
    # arm layout. Compact layouts use their final hand slot.
    gripper_slot = min(FTP1_GRIPPER_HAND_SLOT_INDEX, hand_dim - 1)
    joint_indices = tuple(range(arm_joint_start, arm_joint_start + DAIMON_ARM_JOINT_DIM))
    gripper_indices = (hand_start + gripper_slot,)
    return joint_indices, gripper_indices
