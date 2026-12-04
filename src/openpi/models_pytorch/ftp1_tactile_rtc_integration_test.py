"""CPU regressions using real Gemma attention, adaRMS, and cache implementations."""

# ruff: noqa: SLF001
from dataclasses import fields
from dataclasses import replace
import socket
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils._pytree import tree_map
from transformers import PaliGemmaForConditionalGeneration

from openpi.models.model import Observation
from openpi.models_pytorch.ftp1_gemma_pytorch import FTP1PaliGemmaWithExpertModel
from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
from openpi.models_pytorch.ftp1_pytorch import FTP1Pytorch
from scripts.ftp1_training_diagnostics import should_broadcast_ftp1_buffers


class _SmallTactileEncoder(nn.Module):
    """Keep the expert integration real while avoiding the large tactile ViT."""

    def __init__(self, config, token_dim):
        super().__init__()
        self.projection = nn.Linear(1, token_dim)

    def forward(self, tactiles, *args, **kwargs):
        values = torch.stack([value.flatten(1).mean(1) for value in tactiles.values()], dim=1)
        tokens = self.projection(values[..., None])
        return tokens, torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)


def _small_paligemma(config):
    config.text_config.vocab_size = 64
    config._vocab_size = 64
    config.image_token_index = 63
    config.vision_config.hidden_size = 32
    config.vision_config.intermediate_size = 64
    config.vision_config.num_hidden_layers = 1
    config.vision_config.num_attention_heads = 4
    config.vision_config.projection_dim = config.text_config.hidden_size
    config.vision_config.image_size = 224
    config.vision_config.patch_size = 112
    return PaliGemmaForConditionalGeneration(config)


@pytest.fixture(
    params=[
        pytest.param((state_mode, dtype, backend), id=f"{state_mode}-{dtype}-{backend}")
        for state_mode in ("adarms", "action_expert")
        for dtype in ("float32", "bfloat16")
        for backend in ("eager", "sdpa")
    ]
)
def real_experts(request, monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            monkeypatch.setattr(
                "openpi.models_pytorch.ftp1_gemma_pytorch.PaliGemmaForConditionalGeneration", _small_paligemma
            )
            monkeypatch.setattr("openpi.models_pytorch.ftp1_pytorch.FTP1HptTactileEncoder", _SmallTactileEncoder)
            config = FTP1ModelConfig(
                action_dim=120,
                action_horizon=30,
                dtype=request.param[1],
                attn_implementation=request.param[2],
                paligemma_variant="dummy",
                action_expert_variant="dummy",
                tactile_expert_variant="dummy",
                state_input_mode=request.param[0],
                tactile_rtc=True,
                tactile_temporal_fusion=True,
            )
            yield FTP1Pytorch(config)
    finally:
        torch.set_num_threads(previous_threads)


def _observation():
    mask = torch.zeros(1, 30, 120)
    mask[:, :, [57, 58, 59, 60, 61, 62, 92, 118, 119]] = 1
    prefix = torch.arange(30)[None] < 13
    tactile = {key: torch.ones(1, 6, 1, 2, 2, 3) for key in ("left", "right")}
    return Observation(
        images={"camera": torch.zeros(1, 224, 224, 3)},
        image_masks={"camera": torch.ones(1, dtype=torch.bool)},
        state=torch.zeros(1, 1, 120),
        tokenized_prompt=torch.ones(1, 3, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(1, 3, dtype=torch.bool),
        tactiles=tactile,
        initial_tactiles={key: torch.zeros_like(value) for key, value in tactile.items()},
        tactile_function_areas={"left": torch.tensor([[0]]), "right": torch.tensor([[1]])},
        tactile_sensors={"left": ["daimon"], "right": ["daimon"]},
        domain_names=["daimon"],
        action_masks=mask,
        index=torch.tensor([10]),
        rtc_prefix_mask=prefix,
        action_loss_weights=mask * (~prefix)[..., None],
    )


def test_actual_expert_buffers_are_static_and_keep_synchronization_for_new_buffers(real_experts, monkeypatch):
    monkeypatch.delenv("FTP1_DDP_BROADCAST_BUFFERS", raising=False)
    assert not should_broadcast_ftp1_buffers(real_experts)
    monkeypatch.setenv("FTP1_DDP_BROADCAST_BUFFERS", "true")
    assert should_broadcast_ftp1_buffers(real_experts)
    monkeypatch.delenv("FTP1_DDP_BROADCAST_BUFFERS")
    real_experts.register_buffer("running_value", torch.ones(1))
    assert should_broadcast_ftp1_buffers(real_experts)


def _ddp_training_worker(rank, rendezvous):
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=datetime.timedelta(seconds=90)
    )
    try:
        torch.manual_seed(19)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "openpi.models_pytorch.ftp1_gemma_pytorch.PaliGemmaForConditionalGeneration", _small_paligemma
            )
            patch.setattr("openpi.models_pytorch.ftp1_pytorch.FTP1HptTactileEncoder", _SmallTactileEncoder)
            model = FTP1Pytorch(
                FTP1ModelConfig(
                    action_dim=120,
                    action_horizon=30,
                    dtype="float32",
                    attn_implementation="sdpa",
                    paligemma_variant="dummy",
                    action_expert_variant="dummy",
                    tactile_expert_variant="dummy",
                    state_input_mode="adarms",
                    tactile_rtc=True,
                    tactile_rtc_late_fusion=True,
                    tactile_temporal_fusion=True,
                )
            )
            model.gradient_checkpointing_enable()
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                broadcast_buffers=should_broadcast_ftp1_buffers(model),
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            torch.manual_seed(100 + rank)
            for _ in range(2):
                observation = _observation()
                actions = torch.randn_like(observation.action_masks) * observation.action_masks
                # Rank 0 skips touch entirely while rank 1 trains it. DDP must
                # reduce the conditional parameters consistently across ranks.
                time = torch.tensor([0.8 if rank == 0 else 0.2])
                losses = model(observation, actions, noise=torch.randn_like(actions), time=time)
                losses["loss"].backward()
                for parameter in (
                    model.module.action_out_proj.weight,
                    model.module.hpt_tactile_encoder.projection.weight,
                ):
                    assert parameter.grad is not None
                    gradient = parameter.grad.contiguous()
                    gathered = [torch.empty_like(gradient) for _ in range(2)]
                    dist.all_gather(gathered, gradient)
                    assert torch.isfinite(gradient).all()
                    torch.testing.assert_close(gathered[0], gathered[1])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


def test_two_process_ddp_trains_single_rtc_loss_with_static_buffers(tmp_path, monkeypatch):
    # Some managed runners disallow even local sockets. The same test remains
    # executable on training hosts and ordinary CI without requiring a GPU.
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
    except OSError as exc:
        pytest.skip(f"Local sockets are unavailable for the two-process Gloo test: {exc}")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.delenv("FTP1_DDP_BROADCAST_BUFFERS", raising=False)
    torch.multiprocessing.spawn(_ddp_training_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)


def test_real_experts_train_and_reuse_original_split_cache(real_experts):
    model = real_experts
    observation = _observation()
    mask = observation.action_masks
    targets = torch.randn_like(mask) * mask
    targets[..., 118:] = torch.randint(0, 2, targets[..., 118:].shape).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = model(observation, targets, noise=torch.randn_like(targets), time=torch.tensor([0.75]))
    assert all(torch.isfinite(value).all() for value in losses.values())
    losses["loss"].backward()
    assert torch.isfinite(model.action_out_proj.weight.grad).all()
    assert model.action_out_proj.weight.grad.abs().sum() > 0
    optimizer.step()

    model.eval()
    cold_observation = replace(observation, tactiles=observation.initial_tactiles, rtc_prefix_mask=None, index=None)
    actions, cache = model.sample_actions(
        torch.device("cpu"), cold_observation, noise=torch.randn_like(targets), return_flow_cache=True
    )
    original_split = cache.x_split.clone()
    original_kv = [tuple(value.clone() for value in layer) for layer in cache.vlm_cache.past_key_values]
    previous = actions + 0.1 * mask
    prefix = observation.rtc_prefix_mask

    # Compare the actual cached expert's first continuation velocity with the
    # uncached joint-expert forward at exactly the same noisy action/time.
    start = torch.where(prefix[..., None], previous, original_split)
    split_time = cache.split_time
    equivalent_noise = (start - (1 - split_time) * previous) / split_time
    projected = []
    hook = model.action_out_proj.register_forward_hook(
        lambda module, inputs, output: projected.append(output.detach().clone())
    )
    try:
        with torch.no_grad():
            model._forward_flow_loss(
                observation,
                previous,
                noise=equivalent_noise,
                time=torch.tensor([split_time]),
                preprocessed=model._preprocess_observation(observation, train=False),
            )
        full_velocity = projected.pop()
        updated = model.sample_actions(
            torch.device("cpu"),
            observation,
            flow_cache=cache,
            rtc_prefix_mask=prefix,
            rtc_prefix_actions=previous,
        )
        assert len(projected) == 4
        if model.config.dtype == "bfloat16":
            # The full MoT and separate cached experts use different attention
            # matrix shapes; allow BF16 rounding while checking the same flow.
            torch.testing.assert_close(projected[0], full_velocity, atol=5e-3, rtol=5e-3)
        else:
            torch.testing.assert_close(projected[0], full_velocity, atol=1e-5, rtol=1e-4)
    finally:
        hook.remove()

    assert torch.equal(updated[:, :13], previous[:, :13])
    assert torch.isfinite(updated).all()
    assert torch.equal(updated * (1 - mask), torch.zeros_like(updated))
    next_observation = replace(observation, tactiles={key: value * 2 for key, value in observation.tactiles.items()})
    updated_again = model.sample_actions(
        torch.device("cpu"),
        next_observation,
        flow_cache=cache,
        rtc_prefix_mask=prefix,
        rtc_prefix_actions=updated,
    )
    assert torch.equal(updated_again[:, :13], updated[:, :13])
    torch.testing.assert_close(cache.x_split, original_split, atol=0, rtol=0)
    for expected_layer, actual_layer in zip(original_kv, cache.vlm_cache.past_key_values, strict=True):
        for expected, actual in zip(expected_layer, actual_layer, strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Clients commonly reuse observation buffers. Mutating their old chunk-start
    # state/RGB/layout must not change the reference of a later tactile update.
    cold_observation.state.fill_(99)
    cold_observation.images["camera"].fill_(99)
    cold_observation.action_masks.zero_()
    after_input_reuse = model.sample_actions(
        torch.device("cpu"),
        next_observation,
        flow_cache=cache,
        rtc_prefix_mask=prefix,
        rtc_prefix_actions=updated,
    )
    torch.testing.assert_close(after_input_reuse, updated_again, atol=0, rtol=0)
    assert cache.observation.state.eq(0).all()
    assert cache.observation.images["camera"].eq(0).all()


@pytest.mark.parametrize("checkpointing", [False, True])
def test_single_rtc_forward_matches_core_loss_and_gradients(real_experts, monkeypatch, checkpointing):
    model = real_experts.train()
    if checkpointing:
        model.gradient_checkpointing_enable()
    observation = _observation()
    actions = torch.randn_like(observation.action_masks) * observation.action_masks
    observation = replace(observation, actions=actions)
    noise = torch.randn_like(actions)
    time = torch.tensor([0.65])
    preprocess = model._preprocess_observation
    monkeypatch.setattr(model, "_preprocess_observation", lambda obs, train: preprocess(obs, train=False))
    embed = model.embed_prefix
    calls = []

    def counted(*args):
        calls.append(1)
        return embed(*args)

    monkeypatch.setattr(model, "embed_prefix", counted)
    shared = model(observation, noise=noise, time=time)
    shared["loss"].backward()
    shared_gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    assert len(calls) == 1
    model.zero_grad(set_to_none=True)
    calls.clear()
    reference = model._forward_flow_loss(observation, actions, noise=noise, time=time)
    reference["loss"].backward()
    assert len(calls) == 1
    torch.testing.assert_close(shared["loss"], reference["loss"])
    assert not shared["contact_mse"].requires_grad
    assert shared["supervised_steps"].item() == 17
    reconstructed = (7 * shared["robot_mse"] + 2 * shared["contact_mse"]) / 9
    torch.testing.assert_close(shared["loss"], reconstructed)
    tolerance = 3e-2 if model.config.dtype == "bfloat16" else 3e-5
    for name, param in model.named_parameters():
        if name in shared_gradients:
            torch.testing.assert_close(param.grad, shared_gradients[name], atol=tolerance, rtol=tolerance)


def test_sdpa_dispatch_preserves_masked_gqa_outputs_and_gradients(monkeypatch):
    """Guard against silently ignoring the configured attention backend."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        tensors = [
            torch.randn(2, heads, length, 16, requires_grad=True) for heads, length in ((8, 7), (1, 11), (1, 11))
        ]
    attention = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="eager"),
        num_key_value_groups=8,
        scaling=0.25,
        training=False,
    )
    layer = SimpleNamespace(self_attn=attention)
    mask = torch.zeros(2, 1, 7, 11)
    mask[..., -2:] = torch.finfo(torch.float32).min
    compute = FTP1PaliGemmaWithExpertModel._compute_attention_output
    expected = compute(None, layer, *tensors, mask)
    expected_gradients = torch.autograd.grad(expected.square().sum(), tensors)
    calls = []
    original = torch.nn.functional.scaled_dot_product_attention

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", counted)
    attention.config._attn_implementation = "sdpa"
    actual = compute(None, layer, *tensors, mask)
    actual_gradients = torch.autograd.grad(actual.square().sum(), tensors)
    assert len(calls) == 1
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=3e-6, rtol=1e-5)


def _batch_observation(batch_size):
    observation = _observation()
    values = {
        field.name: tree_map(
            lambda value: value.repeat(batch_size, *([1] * (value.ndim - 1)))
            if isinstance(value, torch.Tensor) else value,
            getattr(observation, field.name),
        )
        for field in fields(observation)
    }
    values["tactile_sensors"] = {key: names * batch_size for key, names in observation.tactile_sensors.items()}
    values["domain_names"] = ["daimon"] * batch_size
    values["tactiles"] = {key: value.requires_grad_() for key, value in values["tactiles"].items()}
    return replace(observation, **values)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_late_flow_compact_tactile_matches_dense_outputs_and_gradients(real_experts, monkeypatch, checkpointing):
    model = real_experts.train()
    model.config = replace(model.config, tactile_rtc_late_fusion=True)
    if checkpointing:
        model.gradient_checkpointing_enable()
    else:
        model.gradient_checkpointing_disable()
    observation = _batch_observation(3)
    actions = torch.randn_like(observation.action_masks) * observation.action_masks
    noise = torch.randn_like(actions)
    time = torch.tensor([0.8, 0.4, 0.1])
    prepared = model._preprocess_observation(observation, train=False)
    encoder_rows, expert_rows, projected = [], [], []
    encoder_hook = model.hpt_tactile_encoder.register_forward_pre_hook(
        lambda module, inputs: encoder_rows.append(next(iter(inputs[0].values())).shape[0])
    )
    expert_hook = model.paligemma_with_expert.gemma_tactile_expert.model.layers[0].self_attn.q_proj.register_forward_pre_hook(
        lambda module, inputs: expert_rows.append(inputs[0].shape[0])
    )
    output_hook = model.action_out_proj.register_forward_hook(
        lambda module, inputs, output: projected.append(output.detach().clone())
    )
    try:
        result = model._forward_flow_loss(observation, actions, noise=noise, time=time, preprocessed=prepared)
        result["loss"].backward()
        compact_output = projected.pop()
        gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
        assert encoder_rows
        assert set(encoder_rows) == {2}
        assert expert_rows
        assert set(expert_rows) == {2}
        assert model.paligemma_with_expert.gemma_expert.model.gradient_checkpointing is checkpointing
        for value in observation.tactiles.values():
            assert value.grad[0].eq(0).all()
            assert value.grad[1:].abs().sum() > 0
        model.zero_grad(set_to_none=True)

        def dense(tactiles, areas, sensors, flow_time):
            tokens, masks = model.embed_tactile(tactiles, areas, sensors)
            return tokens, masks & (flow_time <= 0.4)[:, None], None

        monkeypatch.setattr(model, "_embed_flow_tactile", dense)
        reference = model._forward_flow_loss(observation, actions, noise=noise, time=time, preprocessed=prepared)
        reference["loss"].backward()
        tolerance = 3e-2 if model.config.dtype == "bfloat16" else 3e-5
        torch.testing.assert_close(projected.pop(), compact_output, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(reference["loss"], result["loss"], atol=tolerance, rtol=tolerance)
        for name, parameter in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(parameter.grad, gradients[name], atol=tolerance, rtol=tolerance)
    finally:
        encoder_hook.remove()
        expert_hook.remove()
        output_hook.remove()


def test_late_flow_has_no_early_tactile_path_even_through_clean_prefix(real_experts):
    model = real_experts.eval()
    model.config = replace(model.config, tactile_rtc_late_fusion=True)
    observation = _observation()
    actions = torch.randn_like(observation.action_masks) * observation.action_masks
    noise = torch.randn_like(actions)
    altered = replace(observation, tactiles={key: value * -19 for key, value in observation.tactiles.items()})
    predictions = []
    output_hook = model.action_out_proj.register_forward_hook(
        lambda module, inputs, output: predictions.append(output.detach().clone())
    )
    try:
        with torch.no_grad():
            for time in (0.8, 0.4):
                for sample in (observation, altered):
                    model._forward_flow_loss(
                        sample, actions, noise=noise, time=torch.tensor([time]),
                        preprocessed=model._preprocess_observation(sample, train=False),
                    )
        assert torch.equal(predictions[0], predictions[1])
        assert not torch.equal(predictions[2], predictions[3])
        cold = replace(observation, rtc_prefix_mask=None, index=None)
        changed_cold = replace(altered, rtc_prefix_mask=None, index=None)
        with torch.no_grad():
            model._forward_flow_loss(
                cold, actions, noise=noise, time=torch.ones(1),
                preprocessed=model._preprocess_observation(cold, train=False),
            )
        full_early_velocity = predictions.pop()
        predictions.clear()
        _, first = model.sample_actions("cpu", cold, noise=noise, return_flow_cache=True)
        tolerance = 5e-3 if model.config.dtype == "bfloat16" else 1e-5
        torch.testing.assert_close(predictions[0], full_early_velocity, atol=tolerance, rtol=tolerance)
        _, second = model.sample_actions("cpu", changed_cold, noise=noise, return_flow_cache=True)
        assert torch.equal(first.x_split, second.x_split)
    finally:
        output_hook.remove()


def test_late_flow_cached_and_full_experts_agree(real_experts):
    real_experts.config = replace(real_experts.config, tactile_rtc_late_fusion=True)
    test_real_experts_train_and_reuse_original_split_cache(real_experts)


def test_chunk_feature_opt_in_keeps_same_actions(real_experts, monkeypatch):
    model = real_experts.eval()
    model.config = replace(model.config, tactile_rtc_late_fusion=True)
    obs = replace(_observation(), index=None, rtc_prefix_mask=None)
    noise = torch.randn_like(obs.action_masks)
    baseline, original = model.sample_actions("cpu", obs, noise=noise, return_flow_cache=True)
    captured = []

    vlm = model.paligemma_with_expert.paligemma.language_model
    forward = vlm.forward

    def capture(**kwargs):
        result = forward(**kwargs)
        captured.append(result.last_hidden_state)
        return result

    monkeypatch.setattr(vlm, "forward", capture)
    actions, cache = model.sample_actions("cpu", obs, noise=noise, return_flow_cache=True, cache_vlm_hidden=True)
    assert len(captured) == 1
    mask = cache.vlm_cache.prefix_pad_masks[0]
    torch.testing.assert_close(cache.vlm_cache.pooled_hidden[0], captured[0][0, mask].float().mean(0))
    assert original.vlm_cache.pooled_hidden is None
    torch.testing.assert_close(actions, baseline, atol=0, rtol=0)
    torch.testing.assert_close(cache.x_split, original.x_split, atol=0, rtol=0)
