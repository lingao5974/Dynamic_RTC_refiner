# ruff: noqa: SLF001
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from openpi.models.model import Observation
from openpi.models_pytorch.ftp1_pytorch import FTP1Pytorch
from openpi.models_pytorch.ftp1_pytorch import FTP1VLMCache


def _sampler():
    model = FTP1Pytorch.__new__(FTP1Pytorch)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        action_horizon=30, action_dim=1, use_tactile_input=True, tactile_rtc=True, tactile_rtc_split_time=0.4
    )
    model.action_dim = 1
    model.use_tactile_expert_branch = False
    model.state_input_mode = "none"
    model._preprocess_observation = lambda obs, train: obs
    model._validate_vlm_cache = lambda *args: None
    model._resolve_attn_implementation = lambda **kwargs: "eager"
    model.embed_tactile = lambda tactiles, *args: (tactiles["touch"], torch.ones(1, 1, dtype=torch.bool))
    model.paligemma_with_expert = SimpleNamespace(
        paligemma=SimpleNamespace(language_model=SimpleNamespace(config=SimpleNamespace())),
        gemma_expert=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace())),
    )
    calls = []

    def denoise(*args, **kwargs):
        calls.append((args[2].clone(), args[3].clone()))
        return torch.ones_like(args[2]) * kwargs["tactile_pack"][0].mean()

    model.denoise_step = denoise
    observation = Observation(
        images={"camera": torch.zeros(1, 2, 2, 3)},
        image_masks={"camera": torch.ones(1, dtype=torch.bool)},
        state=torch.zeros(1, 1),
        tactiles={"touch": torch.ones(1, 1, 1)},
    )
    vlm_cache = FTP1VLMCache(
        DynamicCache(), torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1, dtype=torch.long), id(model)
    )
    return model, observation, vlm_cache, calls


def test_repeated_updates_restart_from_original_split_and_freeze_first_thirteen():
    model, observation, vlm_cache, calls = _sampler()
    original, cache = model.sample_actions(
        "cpu", observation, noise=torch.ones(1, 30, 1), vlm_cache=vlm_cache, return_flow_cache=True
    )
    assert len(calls) == 10
    torch.testing.assert_close(original, torch.zeros_like(original), atol=1e-6, rtol=0)
    torch.testing.assert_close(cache.x_split, torch.full_like(original, 0.4))
    snapshot = cache.x_split.clone()
    previous = torch.full_like(original, 3)
    mask = torch.arange(30)[None] < 13
    latest = replace(
        observation, state=torch.full_like(observation.state, 99), tactiles={"touch": torch.full((1, 1, 1), 2.0)}
    )
    calls.clear()
    result = model.sample_actions("cpu", latest, flow_cache=cache, rtc_prefix_actions=previous, rtc_prefix_mask=mask)
    assert len(calls) == 4
    torch.testing.assert_close(result[:, :13], previous[:, :13])
    torch.testing.assert_close(result[:, 13:], torch.full_like(result[:, 13:], -0.4), atol=1e-6, rtol=0)
    for latent, time in calls:
        torch.testing.assert_close(latent[:, :13], previous[:, :13])
        assert time[:, :13].eq(0).all()
        assert time[:, 13:].gt(0).all()
    torch.testing.assert_close(cache.x_split, snapshot)
    again = model.sample_actions("cpu", latest, flow_cache=cache, rtc_prefix_actions=previous, rtc_prefix_mask=mask)
    torch.testing.assert_close(result, again)
    changed_postfix = previous.clone()
    changed_postfix[:, 13:] = 99
    no_leakage = model.sample_actions(
        "cpu",
        latest,
        flow_cache=cache,
        rtc_prefix_actions=changed_postfix,
        rtc_prefix_mask=mask,
    )
    torch.testing.assert_close(result, no_leakage)
    assert cache.observation.state.eq(0).all()


def test_invalid_split_schedule_is_rejected():
    model, observation, cache, _ = _sampler()
    with pytest.raises(ValueError, match="Euler boundary"):
        model.sample_actions("cpu", observation, num_steps=7, vlm_cache=cache, return_flow_cache=True)


def test_flow_cache_owns_static_inputs_and_drops_training_targets():
    model, observation, vlm_cache, _ = _sampler()
    observation = replace(
        observation,
        tokenized_prompt=torch.ones(1, 3, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(1, 3, dtype=torch.bool),
        action_masks=torch.ones(1, 30, 1),
        actions=torch.ones(1, 30, 1),
        action_loss_weights=torch.ones(1, 30, 1),
        initial_tactiles=observation.tactiles,
    )
    _, cache = model.sample_actions(
        "cpu", observation, noise=torch.ones(1, 30, 1), vlm_cache=vlm_cache, return_flow_cache=True
    )
    observation.state.fill_(99)
    observation.images["camera"].fill_(99)
    observation.image_masks["camera"].zero_()
    observation.tokenized_prompt.fill_(2)
    observation.action_masks.zero_()
    observation.tactiles["another_sensor"] = torch.ones(1, 1, 1)
    vlm_cache.prefix_pad_masks.zero_()
    vlm_cache.prefix_position_ids.fill_(99)
    assert cache.observation.state.eq(0).all()
    assert cache.observation.images["camera"].eq(0).all()
    assert cache.observation.image_masks["camera"].all()
    assert cache.observation.tokenized_prompt.eq(1).all()
    assert cache.observation.action_masks.eq(1).all()
    assert set(cache.observation.tactiles) == {"touch"}
    assert cache.observation.tactiles["touch"] is None
    assert cache.vlm_cache.prefix_pad_masks.all()
    assert cache.vlm_cache.prefix_position_ids.eq(0).all()
    assert cache.observation.actions is None
    assert cache.observation.action_loss_weights is None
    assert cache.observation.initial_tactiles is None


@pytest.mark.parametrize("source", ["argument", "observation", "shadowed_observation"])
def test_sampling_rejects_prefix_mask_inconsistent_with_current_index(source):
    model, observation, vlm_cache, _ = _sampler()
    observation = replace(observation, index=torch.tensor([10]))
    wrong_mask = torch.arange(30)[None] < 12
    kwargs = {}
    if source == "argument":
        kwargs["rtc_prefix_mask"] = wrong_mask
    else:
        observation = replace(observation, rtc_prefix_mask=wrong_mask)
        if source == "shadowed_observation":
            kwargs["rtc_prefix_mask"] = torch.arange(30)[None] < 13
    with pytest.raises(ValueError, match="must match index"):
        model.sample_actions("cpu", observation, vlm_cache=vlm_cache, **kwargs)


def test_continuation_uses_fresh_observation_prefix_mask():
    model, observation, vlm_cache, _ = _sampler()
    actions, cache = model.sample_actions(
        "cpu",
        observation,
        noise=torch.ones(1, 30, 1),
        vlm_cache=vlm_cache,
        return_flow_cache=True,
    )
    previous = torch.full_like(actions, 3)
    latest = replace(observation, rtc_prefix_mask=torch.arange(30)[None] < 13)
    result = model.sample_actions("cpu", latest, flow_cache=cache, rtc_prefix_actions=previous)
    torch.testing.assert_close(result[:, :13], previous[:, :13])
    assert cache.observation.rtc_prefix_mask is None


def test_fresh_observation_prefix_requires_executed_actions():
    model, observation, vlm_cache, _ = _sampler()
    _, cache = model.sample_actions(
        "cpu",
        observation,
        noise=torch.ones(1, 30, 1),
        vlm_cache=vlm_cache,
        return_flow_cache=True,
    )
    latest = replace(observation, rtc_prefix_mask=torch.arange(30)[None] < 13)
    with pytest.raises(ValueError, match="corresponding executed actions"):
        model.sample_actions("cpu", latest, flow_cache=cache)


def test_training_uses_one_observation_and_one_full_range_postfix_loss():
    model, observation, _, _ = _sampler()
    actions = torch.zeros(1, 30, 1)
    mask = torch.arange(30)[None] < 13
    observation = replace(
        observation,
        index=torch.tensor([10]),
        actions=actions,
        rtc_prefix_mask=mask,
        action_masks=torch.ones_like(actions),
        action_loss_weights=(~mask)[..., None].float(),
    )
    calls = []

    def loss(obs, target, noise, time, **kwargs):
        calls.append((obs, time.clone()))
        return {"loss": obs.tactiles["touch"].sum() + time.sum()}

    model._forward_flow_loss = loss
    result = model(observation, noise=actions, time=torch.tensor([0.75]))
    assert len(calls) == 1
    assert calls[0][0].tactiles["touch"].eq(1).all()
    torch.testing.assert_close(calls[0][1], torch.tensor([0.75]))
    assert calls[0][0].rtc_prefix_mask[:, :13].all()
    assert calls[0][0].action_loss_weights[:, :13].eq(0).all()
    assert result["loss"].item() == pytest.approx(1.75)


def test_flow_training_forward_backward_with_clean_prefix():
    """Exercise the single RTC flow loss and optimizer gradients with a tiny trunk."""
    model, observation, _, _ = _sampler()
    model.use_tactile_expert_branch = True
    model.action_in_proj = nn.Linear(1, 4)
    model.action_out_proj = nn.Linear(4, 1)
    model._preprocess_observation = lambda obs, train: obs
    model.embed_prefix = lambda *args: (
        torch.zeros(1, 1, 4),
        torch.ones(1, 1, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.bool),
    )
    flow_times = []

    def suffix(actions, time, *args):
        flow_times.append(time.clone())
        return (
            model.action_in_proj(actions),
            torch.ones(1, 30, dtype=torch.bool),
            torch.zeros(1, 30, dtype=torch.bool),
            torch.zeros(1, 30, 4),
        )

    model.embed_suffix = suffix
    model._align_action_adarms_cond = lambda cond, **kwargs: cond
    model._cast_action_adarms_cond = lambda cond: cond
    model._apply_checkpoint = lambda function, *args: function(*args)
    model._forward_action_branch_full = lambda prefix, pad, suffix, *args, **kwargs: (
        suffix + kwargs["tactile_embs"].mean()
    )
    actions = torch.zeros(1, 30, 1)
    prefix = torch.arange(30)[None] < 13
    observation = replace(
        observation,
        index=torch.tensor([10]),
        actions=actions,
        rtc_prefix_mask=prefix,
        action_masks=torch.ones_like(actions),
        action_loss_weights=(~prefix)[..., None].float(),
    )
    before = model.action_out_proj.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    result = model(observation, actions, noise=torch.ones_like(actions), time=torch.tensor([0.75]))
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert torch.isfinite(model.action_out_proj.weight.grad).all()
    assert model.action_out_proj.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, model.action_out_proj.weight)
    assert len(flow_times) == 1
    assert flow_times[0][:, :13].eq(0).all()
    torch.testing.assert_close(flow_times[0][:, 13:], torch.full((1, 17), 0.75))


def test_index_28_returns_committed_plan_without_denoising():
    model, observation, vlm_cache, calls = _sampler()
    _, cache = model.sample_actions("cpu", observation, vlm_cache=vlm_cache, return_flow_cache=True)
    previous = torch.randn(1, 30, 1)
    terminal = replace(observation, index=torch.tensor([28]), actions=previous)
    calls.clear()
    model.embed_tactile = lambda *args: pytest.fail("No tactile encoding is needed for a fully committed chunk")
    result = model.sample_actions("cpu", terminal, flow_cache=cache)
    assert not calls
    assert torch.equal(result, previous)


@pytest.mark.parametrize(("index", "supervised"), [(0, 30), (10, 17), (26, 1)])
def test_single_training_loss_derives_prefix_from_index(index, supervised):
    model, observation, _, _ = _sampler()
    actions = torch.zeros(1, 30, 1)
    observation = replace(
        observation, index=torch.tensor([index]), actions=actions, action_masks=torch.ones_like(actions)
    )
    seen = []

    def core(obs, target, **kwargs):
        seen.append(obs)
        return {"loss": target.sum()}

    model._forward_flow_loss = core
    result = model(observation)
    assert len(seen) == 1
    assert result["supervised_steps"].item() == supervised
    assert seen[0].rtc_prefix_mask.sum().item() == 30 - supervised


def test_mismatched_index_and_prefix_are_rejected():
    model, observation, _, _ = _sampler()
    actions = torch.zeros(1, 30, 1)
    observation = replace(
        observation,
        index=torch.tensor([10]),
        actions=actions,
        action_masks=torch.ones_like(actions),
        rtc_prefix_mask=torch.arange(30)[None] < 12,
    )
    with pytest.raises(ValueError, match="must match index"):
        model(observation)


@pytest.mark.parametrize("steps", [0, -1])
def test_sampling_rejects_nonpositive_step_count(steps):
    model, observation, _, _ = _sampler()
    with pytest.raises(ValueError, match="positive integer"):
        model.sample_actions("cpu", observation, num_steps=steps)


def test_visual_cache_rejects_use_by_another_model():
    model, _, _, _ = _sampler()
    other, _, _, _ = _sampler()
    model.vlm_cache_num_layers = 1
    keys = DynamicCache()
    key = torch.zeros(1, 1, 3, 2)
    keys.update(key, key.clone(), 0)
    cache = FTP1VLMCache(keys, torch.ones(1, 3, dtype=torch.bool), torch.arange(3)[None], id(model))
    FTP1Pytorch._validate_vlm_cache(model, cache, 1, torch.device("cpu"))
    with pytest.raises(ValueError, match="different model instance"):
        FTP1Pytorch._validate_vlm_cache(other, cache, 1, torch.device("cpu"))


def test_late_tactile_cold_start_skips_first_six_steps_and_reuses_the_same_split():
    model, observation, vlm_cache, _ = _sampler()
    model.config.tactile_rtc_late_fusion = True
    calls, encodings = [], []

    def embed(tactiles, *args):
        encodings.append(len(calls))
        return tactiles["touch"], torch.ones(1, 1, dtype=torch.bool)

    def denoise(*args, **kwargs):
        touch = kwargs["tactile_pack"]
        calls.append(touch is not None)
        return torch.ones_like(args[2]) * (1 if touch is None else touch[0].mean())

    model.embed_tactile = embed
    model.denoise_step = denoise
    noise = torch.ones(1, 30, 1)
    initial, cache = model.sample_actions(
        "cpu", observation, noise=noise, vlm_cache=vlm_cache, return_flow_cache=True
    )
    assert calls == [False] * 6 + [True] * 4
    assert encodings == [6]
    snapshot = cache.x_split.clone()
    calls.clear()
    encodings.clear()
    fresh = replace(observation, tactiles={"touch": torch.full((1, 1, 1), 3.0)})
    different, other_cache = model.sample_actions(
        "cpu", fresh, noise=noise, vlm_cache=vlm_cache, return_flow_cache=True
    )
    assert torch.equal(cache.x_split, other_cache.x_split)
    assert not torch.equal(initial, different)
    assert encodings == [6]
    calls.clear()
    encodings.clear()
    prefix = torch.arange(30)[None] < 13
    updated = model.sample_actions(
        "cpu", fresh, flow_cache=cache, rtc_prefix_actions=initial, rtc_prefix_mask=prefix
    )
    assert calls == [True] * 4
    assert encodings == [0]
    assert torch.equal(updated[:, :13], initial[:, :13])
    assert torch.equal(cache.x_split, snapshot)


def test_late_tactile_training_selects_only_low_time_rows_and_keeps_gradients():
    model, _, _, _ = _sampler()
    model.config.tactile_rtc_late_fusion = True
    touch = torch.arange(6.0).reshape(3, 1, 2).requires_grad_()
    areas = torch.tensor([[1], [2], [3]])
    sensors = ["first", "second", "third"]
    calls = []

    def embed(tactiles, function_areas, sensor_names):
        calls.append(tactiles["touch"].shape[0])
        assert torch.equal(function_areas["touch"], areas[1:])
        assert sensor_names["touch"] == sensors[1:]
        tokens = tactiles["touch"]
        return tokens, torch.ones(tokens.shape[:2], dtype=torch.bool)

    model.embed_tactile = embed
    tokens, masks, indices = model._embed_flow_tactile(
        {"touch": touch}, {"touch": areas}, {"touch": sensors}, torch.tensor([0.8, 0.4, 0.1])
    )
    assert calls == [2]
    assert torch.equal(indices, torch.tensor([1, 2]))
    assert not masks[0].any()
    assert masks[1:].all()
    assert tokens[0].eq(0).all()
    tokens.sum().backward()
    assert touch.grad[0].eq(0).all()
    assert touch.grad[1:].eq(1).all()
    model.embed_tactile = lambda *args: pytest.fail("Early flow must not encode tactile images")
    assert model._embed_flow_tactile(None, None, None, torch.tensor([0.8, 0.5])) == (None, None, None)
    with pytest.raises(ValueError, match="global flow time"):
        model._embed_flow_tactile(None, None, None, torch.ones(2, 30))


def test_late_tactile_sampling_can_still_return_a_visual_cache():
    model, observation, cache, _ = _sampler()
    model.config.tactile_rtc_late_fusion = True
    model.denoise_step = lambda *args, **kwargs: torch.ones_like(args[2])
    actions, visual_cache = model.sample_actions(
        "cpu", observation, noise=torch.ones(1, 30, 1), vlm_cache=cache, return_vlm_cache=True
    )
    assert isinstance(visual_cache, FTP1VLMCache)
    assert visual_cache.model_id == id(model)
    torch.testing.assert_close(actions, torch.zeros_like(actions), atol=1e-6, rtol=0)
