import pytest

from scripts.zarr_train_ftp1_pytorch import _get_epoch_progress


@pytest.mark.parametrize(
    ("global_step", "expected"),
    [
        (0, (0, 0, 0.25)),
        (3, (0, 3, 1.0)),
        (4, (1, 0, 1.25)),
        (9, (2, 1, 2.5)),
    ],
)
def test_get_epoch_progress_updates_across_infinite_loader(global_step: int, expected: tuple[int, int, float]) -> None:
    assert _get_epoch_progress(global_step, steps_per_epoch=4) == expected


def test_get_epoch_progress_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="global_step"):
        _get_epoch_progress(-1, steps_per_epoch=4)
    with pytest.raises(ValueError, match="steps_per_epoch"):
        _get_epoch_progress(0, steps_per_epoch=0)
