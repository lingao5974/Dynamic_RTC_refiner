import numpy as np

from openpi.policies.ftp1_realtime_gripper_inference_wrapper import decode_normalized_position_delta


class _AffineVTLA:
    def denormalize_action(self, values: np.ndarray) -> np.ndarray:
        return values * 2.0 + 10.0


def test_position_correction_is_added_before_denormalization() -> None:
    nominal = np.zeros((4, 3), dtype=np.float32)
    normalized_delta = np.asarray([0.0, 0.25, -0.5, 1.0], dtype=np.float32)

    nominal_raw, corrected_raw, raw_delta = decode_normalized_position_delta(
        _AffineVTLA(),
        nominal,
        normalized_delta,
        gripper_index=1,
    )

    np.testing.assert_allclose(nominal_raw[:, 1], 10.0)
    np.testing.assert_allclose(corrected_raw[:, 1], 10.0 + normalized_delta * 2.0)
    np.testing.assert_allclose(raw_delta, normalized_delta * 2.0)
    np.testing.assert_allclose(corrected_raw[:, [0, 2]], nominal_raw[:, [0, 2]])
