from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_PACKAGED_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices


def test_daimon_action_contains_only_joint_and_gripper() -> None:
    assert DAIMON_STATE_COLUMNS[-1] == "gripper"
    assert DAIMON_ACTION_COLUMNS == DAIMON_STATE_COLUMNS
    assert len(DAIMON_STATE_COLUMNS) == 7
    assert len(DAIMON_ACTION_COLUMNS) == 7
    assert len(DAIMON_PACKAGED_ACTION_COLUMNS) == 13


def test_full_ftp1_layout_keeps_one_non_overlapping_gripper_slot() -> None:
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(48, arm_side="left")
    assert joint_indices == tuple(range(57, 63))
    assert gripper_indices == (92,)
    assert not set(joint_indices) & set(gripper_indices)
