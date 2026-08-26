import json
from types import SimpleNamespace

import pytest
import torch

from openpi.models_pytorch.ftp1_blocks import FTP1HptTactileEncoder
from openpi.models_pytorch.ftp1_blocks import SharedImageChunkEncoder
from openpi.models_pytorch.ftp1_blocks import _validate_temporal_shared_checkpoint
from openpi.models_pytorch.ftp1_model_config import FTP1TactileTokenizerConfig


def test_temporal_tactile_fusion_emits_only_current_frame_tokens() -> None:
    config = SimpleNamespace(
        embed_dim=8,
        depth=9,
        num_heads=2,
        mlp_ratio=2,
        pooling_type="none",
    )
    encoder = SharedImageChunkEncoder(
        embed_dim=8,
        token_dim=6,
        shared_chunk_config=config,
        temporal_fusion=True,
    )
    tokens = torch.randn(2, 6, 2, 5, 8)

    output = encoder.forward_temporal(tokens)

    assert output.shape == (2, 2, 6)
    assert set(encoder.temporal_attention) == {"3", "7"}


def test_temporal_tactile_starts_as_current_frame_spatial_encoder() -> None:
    config = SimpleNamespace(
        embed_dim=8,
        depth=9,
        num_heads=2,
        mlp_ratio=2,
        pooling_type="none",
    )
    encoder = SharedImageChunkEncoder(
        embed_dim=8,
        token_dim=6,
        shared_chunk_config=config,
        temporal_fusion=True,
    ).eval()
    tokens = torch.randn(2, 6, 2, 5, 8)

    temporal = encoder.forward_temporal(tokens)
    current = encoder(tokens[:, -1].reshape(4, 5, 8)).reshape(2, 2, 6)

    torch.testing.assert_close(temporal, current)


def test_temporal_tactile_rejects_inconsistent_embed_dim() -> None:
    config = SimpleNamespace(
        embed_dim=8,
        depth=1,
        num_heads=2,
        mlp_ratio=2,
        pooling_type="none",
    )

    with pytest.raises(ValueError, match="embed_dim must match"):
        SharedImageChunkEncoder(
            embed_dim=6,
            token_dim=6,
            shared_chunk_config=config,
            temporal_fusion=True,
        )


def test_non_image_temporal_mode_uses_the_latest_frame(tmp_path) -> None:
    input_config_path = tmp_path / "tactile_input_config.json"
    input_config_path.write_text(
        json.dumps(
            {
                "test": {
                    "tactile_state": {
                        "sensor": "daimon",
                        "function_areas": [0],
                        "shape": [6, 1, 1],
                        "type": "state",
                    }
                }
            }
        )
    )
    config = SimpleNamespace(
        tactile_input_config_file=str(input_config_path),
        tactile_tokenizer_config=FTP1TactileTokenizerConfig(
            single_hand_num_tactile_areas=1,
            load_t3_pretrained_checkpoint=False,
        ),
        tactile_history_frames=6,
        tactile_temporal_fusion=True,
    )
    encoder = FTP1HptTactileEncoder(config, token_dim=8).eval()
    first_history = torch.zeros(1, 6, 1, 1)
    second_history = torch.ones(1, 6, 1, 1)
    first_history[:, -1] = 0.25
    second_history[:, -1] = 0.25
    areas = {"tactile_state": torch.tensor([[0]])}
    sensors = {"tactile_state": ["daimon"]}

    first, first_mask = encoder({"tactile_state": first_history}, areas, sensors)
    second, second_mask = encoder({"tactile_state": second_history}, areas, sensors)

    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first_mask, second_mask)
    assert first.shape == (1, 2, 8)
    assert first_mask.tolist() == [[True, False]]

    with pytest.raises(ValueError, match="expects 6 frames"):
        encoder({"tactile_state": first_history[:, :5]}, areas, sensors)


def test_temporal_checkpoint_compatibility_requires_all_or_no_temporal_weights() -> None:
    config = SimpleNamespace(
        embed_dim=8,
        depth=9,
        num_heads=2,
        mlp_ratio=2,
        pooling_type="none",
    )
    encoder = SharedImageChunkEncoder(
        embed_dim=8,
        token_dim=6,
        shared_chunk_config=config,
        temporal_fusion=True,
    )
    temporal_keys = sorted(
        key
        for key in encoder.state_dict()
        if key.startswith(("temporal_attention.", "temporal_norm."))
    )

    assert _validate_temporal_shared_checkpoint(encoder, [], []) == []
    assert _validate_temporal_shared_checkpoint(encoder, temporal_keys, []) == temporal_keys

    with pytest.raises(RuntimeError, match="Incompatible"):
        _validate_temporal_shared_checkpoint(encoder, temporal_keys[:1], [])
    with pytest.raises(RuntimeError, match="Incompatible"):
        _validate_temporal_shared_checkpoint(encoder, ["image_proj.weight"], [])
