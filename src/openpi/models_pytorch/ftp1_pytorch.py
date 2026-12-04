from dataclasses import dataclass
from dataclasses import fields
from dataclasses import replace
import logging
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812
from torch.utils._pytree import tree_map
from transformers.cache_utils import DynamicCache

from openpi.ftp1_action_groups import compute_weighted_masked_loss
from openpi.ftp1_action_groups import zero_invalid_action_dims
import openpi.models.gemma as _gemma
from openpi.models_pytorch.ftp1_attention_masks import build_action_denoise_layout
from openpi.models_pytorch.ftp1_attention_masks import build_expert_attention_layout
from openpi.models_pytorch.ftp1_attention_masks import build_prefix_attention_layout
from openpi.models_pytorch.ftp1_attention_masks import build_tactile_attention_layout
from openpi.models_pytorch.ftp1_blocks import FourierStateEncoder
from openpi.models_pytorch.ftp1_blocks import FTP1HptTactileEncoder
from openpi.models_pytorch.ftp1_gemma_pytorch import FTP1PaliGemmaWithExpertModel
from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding
from openpi.models_pytorch.pi0_pytorch import sample_beta
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing


@dataclass(frozen=True)
class FTP1VLMCache:
    """Visual prefix cache bound to a single model and action chunk."""

    past_key_values: DynamicCache
    prefix_pad_masks: Tensor
    prefix_position_ids: Tensor
    model_id: int
    pooled_hidden: Tensor | None = None


@dataclass(frozen=True)
class FTP1FlowCache:
    """Immutable chunk-start context and partially denoised actions."""

    vlm_cache: FTP1VLMCache
    x_split: Tensor
    observation: object
    split_time: float
    num_steps: int


def _snapshot_flow_observation(observation):
    """Own the chunk's static inputs without retaining targets or copying VLM K/V."""
    transient = {"actions", "action_loss_weights", "initial_tactiles", "index", "rtc_prefix_mask"}
    snapshot = {
        field.name: tree_map(
            lambda value: value.detach().clone() if isinstance(value, Tensor) else value,
            getattr(observation, field.name),
        )
        for field in fields(observation)
        if field.name not in transient | {"tactiles"}
    }
    # Continuations replace tactile values before consuming them. Retain only an
    # owned mapping here so the serving wrapper can check the original sensor keys.
    snapshot["tactiles"] = None if observation.tactiles is None else dict.fromkeys(observation.tactiles)
    return replace(observation, **snapshot, **dict.fromkeys(transient))


def build_rtc_prefix_mask(
    index: Tensor,
    *,
    action_horizon: int,
    frozen_future_steps: int,
    action_masks: Tensor | None = None,
) -> Tensor:
    """Freeze all actions before index + delay; index zero is a cold start."""
    if frozen_future_steps < 0:
        raise ValueError("frozen_future_steps must be non-negative")
    target_device = action_masks.device if action_masks is not None else index.device
    index = torch.as_tensor(index, dtype=torch.long, device=target_device)
    if index.ndim == 2 and index.shape[1] == 1:
        index = index[:, 0]
    if index.ndim != 1:
        raise ValueError(f"index must have shape (B,), got {tuple(index.shape)}")
    if torch.any((index < 0) | (index >= action_horizon)):
        raise ValueError(f"index must be in [0, {action_horizon})")

    # Index zero is a cold start and has no previous plan to freeze.
    frozen_until = torch.where(
        index > 0,
        torch.clamp(index + frozen_future_steps, max=action_horizon),
        torch.zeros_like(index),
    )
    steps = torch.arange(action_horizon, device=index.device)
    mask = steps[None, :] < frozen_until[:, None]
    if action_masks is None:
        return mask[:, :, None]
    return mask[:, :, None] & action_masks.to(dtype=torch.bool, device=index.device)


def apply_rtc_clean_constraint(latent: Tensor, prefix_actions: Tensor, clean_mask: Tensor) -> Tensor:
    """Keep the committed future RTC actions completely clean throughout sampling."""
    return torch.where(clean_mask, prefix_actions, latent)


def build_per_action_flow_time(
    base_time: Tensor,
    *,
    batch_size: int,
    action_horizon: int,
    clean_prefix_mask: Tensor | None = None,
) -> Tensor:
    """Expand a sample time to action tokens and mark clean/masked tokens as data time zero."""
    if base_time.ndim == 1 and base_time.shape == (batch_size,):
        action_time = base_time[:, None].expand(-1, action_horizon)
    elif base_time.ndim == 2 and base_time.shape == (batch_size, action_horizon):
        action_time = base_time
    else:
        raise ValueError(
            f"Action time must have shape ({batch_size},) or ({batch_size}, {action_horizon}), "
            f"got {tuple(base_time.shape)}"
        )

    if clean_prefix_mask is not None:
        clean_token_mask = clean_prefix_mask
        if clean_token_mask.ndim == 3:
            clean_token_mask = clean_token_mask.any(dim=-1)
        if clean_token_mask.shape != action_time.shape:
            raise ValueError(
                f"Clean-prefix token mask must have shape {tuple(action_time.shape)}, "
                f"got {tuple(clean_token_mask.shape)}"
            )
        action_time = torch.where(clean_token_mask, torch.zeros_like(action_time), action_time)

    return action_time


class FTP1Pytorch(nn.Module):
    def __init__(self, config: FTP1ModelConfig):
        # Updation from Pi0Pytorch:
        # 1. add action_dim, then adjust action_in_proj & action_out_proj
        # 2. add state dim & processing logic (could be selected):
        #    (1) ignore, just pass through
        #    (2) add to vlm backbones
        #    (3) add to action expert backbones
        #    (4) add to adarms conditioning
        # 2.5. pi05 (ours, minimal change from original pi05): by setting pi05=True & add state to vlm branch, we get trivial pi05 model.
        # 2.9. design config of tactile shape for different domains, generated by dataset(training) or set manually(deployment).
        # 3. create tactile encoder + expert branch
        super().__init__()
        self.config = config
        self.action_dim = config.action_dim
        # FTP1 uses pi05 mode (always uses adarms for action expert)
        self.pi05 = True

        paligemma_config = _gemma.get_config(config.paligemma_variant)  # default: 2b
        action_expert_config = _gemma.get_config(config.action_expert_variant)  # default: 300m
        tactile_expert_config = _gemma.get_config(config.tactile_expert_variant)

        # Conditionally create tactile encoder and expert branch.
        if config.use_tactile_input:
            self.hpt_tactile_encoder = FTP1HptTactileEncoder(config, token_dim=tactile_expert_config.width)
            model_use_tactile_expert = True
        else:
            self.hpt_tactile_encoder = None
            model_use_tactile_expert = False

        if not model_use_tactile_expert:
            tactile_expert_config = None
        self.use_tactile_expert_branch = model_use_tactile_expert

        self.paligemma_with_expert = FTP1PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            tactile_expert_config=tactile_expert_config,
            use_tactile_input=model_use_tactile_expert,
            use_adarms=[False, True],
            use_state_adarms_cond=(config.state_input_mode == "adarms"),
            precision=config.dtype,
        )
        self.vlm_cache_num_layers = int(self.paligemma_with_expert.paligemma.config.text_config.num_hidden_layers)

        self.state_input_mode = config.state_input_mode
        if self.state_input_mode == "none":
            pass
        elif self.state_input_mode == "vl_expert":
            self.state_encoder = FourierStateEncoder(config.action_dim, paligemma_config.width)
        elif self.state_input_mode in ["action_expert", "adarms"]:
            self.state_encoder = FourierStateEncoder(config.action_dim, action_expert_config.width)
        else:
            raise ValueError(
                f"Invalid state input mode: {self.state_input_mode}, should be one of ['none', 'vl_expert', 'action_expert', 'adarms']."
            )

        self.action_in_proj = nn.Linear(self.action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, self.action_dim)

        self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
        self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        torch.set_float32_matmul_precision("high")
        # self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False
        self._flash_attn_infer_fallback_logged = False

        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            self.paligemma_with_expert.gemma_tactile_expert.model.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for FTP1Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            self.paligemma_with_expert.gemma_tactile_expert.model.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for FTP1Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks, *, dtype: torch.dtype):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        zero = torch.zeros((), dtype=dtype, device=att_2d_masks_4d.device)
        neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=att_2d_masks_4d.device)
        return torch.where(att_2d_masks_4d, zero, neg_inf)

    def _get_action_adarms_dtype(self) -> torch.dtype:
        """Get dtype expected by action expert adaRMS conditioning projection."""
        input_layernorm = self.paligemma_with_expert.gemma_expert.model.layers[0].input_layernorm
        if hasattr(input_layernorm, "dense") and input_layernorm.dense is not None:
            return input_layernorm.dense.weight.dtype
        if hasattr(input_layernorm, "weight"):
            return input_layernorm.weight.dtype
        return torch.float32

    def _cast_action_adarms_cond(self, adarms_cond: Tensor | None) -> Tensor | None:
        if adarms_cond is None:
            return None
        target_dtype = self._get_action_adarms_dtype()
        if adarms_cond.dtype != target_dtype:
            adarms_cond = adarms_cond.to(dtype=target_dtype)
        return adarms_cond

    def _get_vlm_branch_dtype(self) -> torch.dtype:
        return self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype

    def _get_action_branch_dtype(self) -> torch.dtype:
        return self.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype

    def _get_tactile_branch_dtype(self) -> torch.dtype:
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            return self.paligemma_with_expert.gemma_tactile_expert.model.layers[0].self_attn.q_proj.weight.dtype
        return self._get_action_branch_dtype()

    def _resolve_attn_implementation(self, *, for_inference: bool) -> str:
        attn_impl = str(getattr(self.config, "attn_implementation", "eager"))
        if for_inference and attn_impl == "flash_attention_2":
            if not self._flash_attn_infer_fallback_logged:
                logging.warning(
                    "FTP1 sample_actions falls back to eager attention when model.attn_implementation=flash_attention_2 to keep validation stable."
                )
                self._flash_attn_infer_fallback_logged = True
            return "eager"
        return attn_impl

    def _forward_action_branch_full(
        self,
        prefix_embs: Tensor,
        prefix_pad_masks: Tensor,
        suffix_embs: Tensor,
        suffix_pad_masks: Tensor,
        suffix_att_masks: Tensor,
        adarms_cond: Tensor | None,
        *,
        action_active_tail_tokens: int,
        tactile_embs: Tensor | None = None,
        tactile_pad_masks: Tensor | None = None,
        tactile_batch_indices: Tensor | None = None,
        attn_implementation: str | None = None,
    ) -> Tensor:
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            if tactile_embs is not None:
                tactile_embs = tactile_embs.to(dtype=torch.bfloat16)

        attn_impl = attn_implementation or self._resolve_attn_implementation(for_inference=False)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = attn_impl  # noqa: SLF001
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            self.paligemma_with_expert.gemma_tactile_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001

        expert_layout = build_expert_attention_layout(
            prefix_pad_masks,
            suffix_pad_masks,
            suffix_att_masks,
            tactile_pad_masks=tactile_pad_masks,
        )
        att_2d_masks_4d = self._prepare_attention_masks_4d(
            expert_layout.att_2d_masks,
            dtype=self._get_action_branch_dtype(),
        )

        if self.use_tactile_expert_branch:
            outputs, _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=expert_layout.position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, tactile_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, None, adarms_cond],
                adarms_active_tail_tokens=[None, None, action_active_tail_tokens],
                tactile_batch_indices=tactile_batch_indices,
            )
            return outputs[2]

        outputs, _ = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=expert_layout.position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
            adarms_active_tail_tokens=[None, action_active_tail_tokens],
        )
        return outputs[1]

    def _preprocess_observation(self, observation, *, train=True):
        """Preprocess RGB once and retain named observation fields."""
        prepared = _preprocessing.preprocess_observation_pytorch(observation, train=train, image_keys=None)
        if prepared.action_masks is not None:
            prepared.action_masks = prepared.action_masks > 0
        return prepared

    def _validate_vlm_cache(self, cache: FTP1VLMCache, batch_size: int, device: torch.device) -> None:
        device = torch.device(device)
        if cache.model_id != id(self):
            raise ValueError("VLM cache was created by a different model instance")
        if cache.prefix_pad_masks.ndim != 2 or cache.prefix_position_ids.ndim != 2:
            raise ValueError("VLM cache prefix mask and position ids must both have shape (B, L)")
        expected_shape = (batch_size, cache.prefix_pad_masks.shape[1])
        if cache.prefix_pad_masks.shape != expected_shape or cache.prefix_position_ids.shape != expected_shape:
            raise ValueError(
                "VLM cache prefix metadata shape mismatch: "
                f"mask={tuple(cache.prefix_pad_masks.shape)}, "
                f"positions={tuple(cache.prefix_position_ids.shape)}, expected={expected_shape}"
            )
        if cache.prefix_pad_masks.device != device or cache.prefix_position_ids.device != device:
            raise ValueError(
                "VLM cache device mismatch: "
                f"mask={cache.prefix_pad_masks.device}, positions={cache.prefix_position_ids.device}, request={device}"
            )
        if len(cache.past_key_values) != self.vlm_cache_num_layers:
            raise ValueError(
                f"VLM cache layer count mismatch: got {len(cache.past_key_values)}, "
                f"expected {self.vlm_cache_num_layers}"
            )
        prefix_length = cache.prefix_pad_masks.shape[1]
        for layer_index in range(self.vlm_cache_num_layers):
            key, value = cache.past_key_values[layer_index]
            if key.ndim < 3 or value.ndim < 3:
                raise ValueError(f"VLM cache layer {layer_index} K/V tensors have invalid rank")
            if key.shape != value.shape:
                raise ValueError(f"VLM cache layer {layer_index} key/value shapes do not match")
            if key.device != device or value.device != device:
                raise ValueError(f"VLM cache layer {layer_index} K/V device does not match the request")
            if key.shape[0] != batch_size:
                raise ValueError(f"VLM cache layer {layer_index} batch size does not match the request")
            if key.shape[2] != prefix_length:
                raise ValueError(f"VLM cache layer {layer_index} length does not match prefix metadata")

    def _encode_state_tokens(
        self,
        state: Tensor,
        state_masks: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        state_embs_raw = self.state_encoder(state)
        if state_masks is None:
            state_pad_masks = torch.ones(state.shape[0], state.shape[1], dtype=torch.bool, device=state.device)
        else:
            state_pad_masks = state_masks.to(dtype=torch.bool, device=state.device)
        state_att_masks = torch.zeros(state_pad_masks.shape, dtype=torch.bool, device=state.device)
        state_embs = state_embs_raw * state_pad_masks.unsqueeze(-1).to(dtype=state_embs_raw.dtype)
        return state_embs_raw, state_embs, state_pad_masks, state_att_masks

    def _build_adarms_cond_from_state(self, state_embs_raw: Tensor, adarms_cond: Tensor) -> Tensor:
        state_emb_mean = state_embs_raw.mean(dim=1)
        state_emb_mean = nn.functional.layer_norm(
            state_emb_mean,
            normalized_shape=(state_emb_mean.shape[-1],),
        )
        adarms_cond_norm = nn.functional.layer_norm(
            adarms_cond,
            normalized_shape=(adarms_cond.shape[-1],),
        )
        if adarms_cond_norm.ndim == 3:
            state_emb_mean = state_emb_mean[:, None, :].expand(-1, adarms_cond_norm.shape[1], -1)
        return torch.cat([state_emb_mean, adarms_cond_norm], dim=-1)

    @staticmethod
    def _align_action_adarms_cond(
        adarms_cond: Tensor | None,
        *,
        suffix_token_count: int,
        action_token_count: int,
    ) -> Tensor | None:
        """Prepend inert conditions for non-action tokens when time conditioning is per action."""
        if adarms_cond is None or adarms_cond.ndim == 2:
            return adarms_cond
        if adarms_cond.ndim != 3:
            raise ValueError(f"Action adaRMS condition must have rank 2 or 3, got {adarms_cond.ndim}")
        if adarms_cond.shape[1] == suffix_token_count:
            return adarms_cond
        if adarms_cond.shape[1] != action_token_count:
            raise ValueError(
                "Per-action adaRMS condition length must match the action horizon: "
                f"got {adarms_cond.shape[1]}, expected {action_token_count}"
            )
        leading_token_count = suffix_token_count - action_token_count
        if leading_token_count < 0:
            raise ValueError(f"Suffix has fewer tokens ({suffix_token_count}) than actions ({action_token_count})")
        if leading_token_count == 0:
            return adarms_cond
        leading = torch.zeros(
            adarms_cond.shape[0],
            leading_token_count,
            adarms_cond.shape[-1],
            dtype=adarms_cond.dtype,
            device=adarms_cond.device,
        )
        return torch.cat([leading, adarms_cond], dim=1)

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):  # List[(B, C, H, W)], List[(B, )]

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)  # (B, 16*16, 2048)

            bsize, num_img_embs = img_emb.shape[:2]

            # Cache the number of tokens per image (all images have the same count after resize)
            if not hasattr(self, "_image_tokens_per_image") or self._image_tokens_per_image is None:
                self._image_tokens_per_image = num_img_embs

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))  # (B, ) --> (B, 16x16)

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]

        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)  # (N, )

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))  # (B, N)

        return embs, pad_masks, att_masks  # (B, N, D), (B, N), (B, N)

    def embed_suffix(
        self,
        noisy_actions,
        timestep,
    ):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        # self.action_in_proj.in_features = 32, self.action_in_proj.out_features = action_expert_config.width
        if timestep.ndim == 1:
            time_emb = create_sinusoidal_pos_embedding(
                timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
            )  # (B, D)
        elif timestep.ndim == 2:
            if timestep.shape != noisy_actions.shape[:2]:
                raise ValueError(
                    f"Per-action timestep shape must be {tuple(noisy_actions.shape[:2])}, got {tuple(timestep.shape)}"
                )
            time_emb = create_sinusoidal_pos_embedding(
                timestep.reshape(-1),
                self.action_in_proj.out_features,
                min_period=4e-3,
                max_period=4.0,
                device=timestep.device,
            ).reshape(*timestep.shape, self.action_in_proj.out_features)
        else:
            raise ValueError(f"Timestep must have shape (B,) or (B, T), got {tuple(timestep.shape)}")
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)  # (B, T, 32) --> (B, T, 1024)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        # time MLP (for adaRMS)
        def time_mlp_func(time_emb):
            x = self.time_mlp_in(time_emb)  # (B, 1024) --> (B, 1024)
            x = F.silu(x)  # swish == silu
            x = self.time_mlp_out(x)  # (B, 1024) --> (B, 1024)
            return F.silu(x)  # (B, 1024) --> (B, 1024)

        time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
        action_time_emb = action_emb  # (B, T, 1024)
        adarms_cond = time_emb  # (B, 1024)

        # Add to input tokens
        embs.append(action_time_emb)

        # embs = [T action tokens], timestamp is an independent adarms_cond token (timestamps transformed through 1 MLP)

        bsize = noisy_actions.shape[0]
        pad_masks.append(torch.ones(noisy_actions.shape[:2], dtype=torch.bool, device=noisy_actions.device))

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))  # (1, N) --> (B, N)

        return embs, pad_masks, att_masks, adarms_cond  # (B, N, D), (B, N), (B, N), (B, 1024)

    def embed_tactile(self, tactiles, tactile_function_areas, tactile_sensors):
        """Embed tactile inputs using FTP1HptTactileEncoder."""
        if (
            not self.config.use_tactile_input
            or self.hpt_tactile_encoder is None
            or tactiles is None
            or tactile_function_areas is None
            or tactile_sensors is None
        ):
            return None, None

        def tactile_embed_func(tactiles, tactile_function_areas, tactile_sensors):
            tactile_embs, tactile_pad_masks = self.hpt_tactile_encoder(
                tactiles, tactile_function_areas, tactile_sensors
            )
            return tactile_embs, tactile_pad_masks

        tactile_embs, tactile_pad_masks = self._apply_checkpoint(
            tactile_embed_func, tactiles, tactile_function_areas, tactile_sensors
        )

        if tactile_embs is None:
            return None, None
        return tactile_embs, tactile_pad_masks

    def _embed_flow_tactile(self, tactiles, function_areas, sensors, time):
        """Encode only late-flow rows; the global time also gates clean RTC tokens."""
        if not getattr(self.config, "tactile_rtc_late_fusion", False):
            tokens, masks = self.embed_tactile(tactiles, function_areas, sensors)
            return tokens, masks, None
        if time.ndim != 1:
            raise ValueError("Late tactile gating requires one global flow time per sample")
        indices = torch.nonzero(time <= self.config.tactile_rtc_split_time, as_tuple=True)[0]
        if indices.numel() == 0:
            return None, None, None
        if indices.numel() == time.shape[0]:
            tokens, masks = self.embed_tactile(tactiles, function_areas, sensors)
            if tokens is None:
                raise ValueError("Late flow samples require valid tactile inputs and metadata")
            return tokens, masks, None
        if tactiles is None:
            raise ValueError("Late flow samples require tactile inputs")
        selected = {key: value.index_select(0, indices) for key, value in tactiles.items()}
        selected_areas = (
            None if function_areas is None
            else {key: value.index_select(0, indices) for key, value in function_areas.items()}
        )
        selected_sensors = None
        if sensors is not None:
            rows = indices.tolist()
            selected_sensors = {key: [values[row] for row in rows] for key, values in sensors.items()}
        tokens, masks = self.embed_tactile(selected, selected_areas, selected_sensors)
        if tokens is None:
            raise ValueError("Late flow samples require valid tactile inputs and metadata")
        batch_size = time.shape[0]
        full_tokens = tokens.new_zeros((batch_size, *tokens.shape[1:])).index_copy(0, indices, tokens)
        full_masks = masks.new_zeros((batch_size, *masks.shape[1:])).index_copy(0, indices, masks)
        return full_tokens, full_masks, indices

    def forward(self, observation, actions=None, noise=None, time=None) -> dict[str, Tensor]:
        if actions is None:
            actions = observation.actions
        if actions is None:
            raise ValueError("Training requires observation.actions or an explicit actions argument")
        if not getattr(getattr(self, "config", None), "tactile_rtc", False):
            return self._forward_flow_loss(observation, actions, noise=noise, time=time)
        if observation.index is None or observation.action_masks is None:
            raise ValueError("RTC training requires observation.index and action_masks")
        index = observation.index.to(device=actions.device)
        if index.dtype not in (torch.int32, torch.int64) or index.shape != (actions.shape[0],):
            raise ValueError("RTC index must be an integer tensor with shape (B,)")
        prefix = build_rtc_prefix_mask(
            index,
            action_horizon=actions.shape[1],
            frozen_future_steps=getattr(self.config, "tactile_rtc_prefix_steps", 3),
        ).squeeze(-1)
        if observation.rtc_prefix_mask is not None and not torch.equal(
            observation.rtc_prefix_mask.to(device=actions.device, dtype=torch.bool), prefix
        ):
            raise ValueError("RTC prefix mask must match index + tactile_rtc_prefix_steps (index=0 is a cold start)")
        weights = observation.action_loss_weights
        if weights is None:
            weights = torch.ones_like(actions)
        weights = weights * (~prefix)[..., None]
        if not ((weights > 0) & (observation.action_masks > 0)).flatten(1).any(dim=1).all():
            raise ValueError("Every RTC sample must leave at least one valid supervised postfix action")
        # One observation, one flow time, one forward and one postfix loss.
        # RGB/state stay anchored to the chunk start; tactile corresponds to index.
        observation = replace(observation, rtc_prefix_mask=prefix, action_loss_weights=weights)
        result = self._forward_flow_loss(observation, actions, noise=noise, time=time)
        result["supervised_steps"] = ((weights > 0) & (observation.action_masks > 0)).any(-1).float().sum(-1).mean()
        return result

    def _forward_flow_loss(
        self, observation, actions, noise=None, time=None, *, preprocessed=None
    ) -> dict[str, Tensor]:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""

        prepared = preprocessed if preprocessed is not None else self._preprocess_observation(observation, train=True)
        images = list(prepared.images.values())
        img_masks = list(prepared.image_masks.values())
        lang_tokens, lang_masks = prepared.tokenized_prompt, prepared.tokenized_prompt_mask
        state, state_masks = prepared.state, prepared.state_masks
        tactiles = prepared.tactiles
        tactile_function_areas, tactile_sensors = prepared.tactile_function_areas, prepared.tactile_sensors
        action_masks, action_loss_weights = prepared.action_masks, prepared.action_loss_weights

        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"Action dim mismatch: batch actions last dim is {actions.shape[-1]}, "
                f"but model.action_dim is {self.action_dim}. "
                "Please align dataset output dim with model config."
            )
        if action_masks is not None and action_masks.shape[-1] != self.action_dim:
            raise ValueError(
                f"Action-mask dim mismatch: action_mask last dim is {action_masks.shape[-1]}, "
                f"but model.action_dim is {self.action_dim}. "
                "Please align dataset output dim with model config."
            )
        if action_loss_weights is not None and action_loss_weights.shape != actions.shape:
            raise ValueError(
                f"Action-loss-weight shape mismatch: got {action_loss_weights.shape}, expected {actions.shape}."
            )
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)  # (B, T, D)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)  # (B, )

        if getattr(observation, "rtc_prefix_mask", None) is not None:
            clean_prefix_mask = observation.rtc_prefix_mask.to(device=actions.device, dtype=torch.bool)
            action_time = build_per_action_flow_time(
                time,
                batch_size=actions.shape[0],
                action_horizon=self.config.action_horizon,
                clean_prefix_mask=clean_prefix_mask,
            )
            time_expanded = action_time[:, :, None]
        else:
            if time.ndim != 1 or time.shape != (actions.shape[0],):
                raise ValueError(f"Action time must have shape ({actions.shape[0]},), got {tuple(time.shape)}")
            action_time = time
            time_expanded = time[:, None, None]  # (B, 1, 1)
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        # Invalid layout slots (including all Daimon force channels)
        # must not enter the shared action expert as random diffusion noise.
        x_t = zero_invalid_action_dims(x_t, action_masks)
        u_t = zero_invalid_action_dims(u_t, action_masks)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            x_t,
            action_time,
        )  # dim=1024 for 300m gemma
        tactile_embs, tactile_pad_masks, tactile_batch_indices = self._embed_flow_tactile(
            tactiles, tactile_function_areas, tactile_sensors, time
        )
        if (
            self.config.use_tactile_input
            and tactile_embs is None
            and not getattr(self.config, "tactile_rtc_late_fusion", False)
        ):
            raise ValueError(
                "self.config.use_tactile_input=True, requires valid tactile inputs, but tactile embeddings are None."
            )

        if self.state_input_mode != "none":
            state_embs_raw, state_embs, state_pad_masks, state_att_masks = self._encode_state_tokens(
                state,
                state_masks,
            )

        if self.state_input_mode == "vl_expert":
            prefix_embs = torch.cat([state_embs, prefix_embs], dim=1)
            prefix_pad_masks = torch.cat([state_pad_masks, prefix_pad_masks], dim=1)
            prefix_att_masks = torch.cat([state_att_masks, prefix_att_masks], dim=1)
        elif self.state_input_mode == "action_expert":
            suffix_embs = torch.cat([state_embs, suffix_embs], dim=1)
            suffix_pad_masks = torch.cat([state_pad_masks, suffix_pad_masks], dim=1)
            suffix_att_masks = torch.cat([state_att_masks, suffix_att_masks], dim=1)
        elif self.state_input_mode == "adarms":
            adarms_cond = self._build_adarms_cond_from_state(state_embs_raw, adarms_cond)
        else:
            pass

        # Current FTP1 action branch:
        # - suffix_embs are action tokens (+ optional state tokens for state_input_mode='action_expert'),
        # - timestep is injected via adarms_cond (not an explicit suffix token).
        action_active_tail_tokens = min(self.config.action_horizon, suffix_pad_masks.shape[1])
        adarms_cond = self._align_action_adarms_cond(
            adarms_cond,
            suffix_token_count=suffix_embs.shape[1],
            action_token_count=action_active_tail_tokens,
        )
        adarms_cond = self._cast_action_adarms_cond(adarms_cond)
        action_out = self._forward_action_branch_full(
            prefix_embs,
            prefix_pad_masks,
            suffix_embs,
            suffix_pad_masks,
            suffix_att_masks,
            adarms_cond,
            action_active_tail_tokens=action_active_tail_tokens,
            tactile_embs=tactile_embs if self.use_tactile_expert_branch else None,
            tactile_pad_masks=tactile_pad_masks if self.use_tactile_expert_branch else None,
            tactile_batch_indices=tactile_batch_indices,
            attn_implementation=self._resolve_attn_implementation(for_inference=False),
        )

        action_out = action_out[:, -self.config.action_horizon :]
        action_out = action_out.to(dtype=torch.float32)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(action_out):
            return self.action_out_proj(action_out)  # (B, T, self.action_dim), self.action_dim is set in the confifg

        v_t = self._apply_checkpoint(action_out_proj_func, action_out)

        loss_per_element = F.mse_loss(u_t, v_t, reduction="none")
        loss = compute_weighted_masked_loss(
            loss_per_element,
            action_masks=action_masks,
            action_loss_weights=action_loss_weights,
            # Indexed samples are drawn uniformly, so average each supervised
            # suffix independently instead of shrinking late-index gradients.
            normalize_by_supervised_count_per_sample=(getattr(self.config, "tactile_rtc", False)),
        )

        result = {"loss": loss}
        if getattr(self.config, "tactile_rtc", False):
            # Detached diagnostics keep the optimized objective unchanged.
            metric_weights = action_masks.float() * action_loss_weights
            for name, slots in (("robot_mse", slice(None, -2)), ("contact_mse", slice(-2, None))):
                weights = metric_weights[..., slots].detach()
                errors = loss_per_element[..., slots].detach()
                result[name] = ((errors * weights).sum(dim=(1, 2)) / (weights > 0).sum(dim=(1, 2)).clamp_min(1)).mean()
        return result

    @torch.no_grad()
    def sample_actions(
        self,
        device,
        observation,
        noise=None,
        num_steps=10,
        *,
        vlm_cache: FTP1VLMCache | None = None,
        return_vlm_cache: bool = False,
        rtc_prefix_actions: Tensor | None = None,
        flow_cache: FTP1FlowCache | None = None,
        return_flow_cache: bool = False,
        cache_vlm_hidden: bool = False,
        rtc_prefix_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, FTP1VLMCache | FTP1FlowCache]:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}")
        # The committed boundary belongs to this update, not the cached
        # chunk-start observation replaced below. Mask-only updates can express
        # an observed delay, while an accompanying index must agree with it.
        observation_prefix_mask = getattr(observation, "rtc_prefix_mask", None)
        if rtc_prefix_mask is None:
            rtc_prefix_mask = observation_prefix_mask
        if getattr(self.config, "tactile_rtc", False) and observation.index is not None:
            indexed_prefix = build_rtc_prefix_mask(
                observation.index,
                action_horizon=self.config.action_horizon,
                frozen_future_steps=getattr(self.config, "tactile_rtc_prefix_steps", 3),
            ).squeeze(-1)
            for supplied_mask in (observation_prefix_mask, rtc_prefix_mask):
                if supplied_mask is not None and not torch.equal(
                    supplied_mask.to(device=indexed_prefix.device, dtype=torch.bool), indexed_prefix
                ):
                    raise ValueError("rtc_prefix_mask must match index and tactile_rtc_prefix_steps")
            rtc_prefix_mask = indexed_prefix
        if flow_cache is not None and rtc_prefix_actions is None:
            rtc_prefix_actions = observation.actions

        split_step = None
        if cache_vlm_hidden and (not return_flow_cache or vlm_cache is not None):
            raise ValueError("Pool VLM features only when creating a new chunk")
        pooled_hidden = None
        if flow_cache is not None and return_flow_cache:
            raise ValueError("The split cache is created once at the chunk start")
        late_tactile = getattr(self.config, "tactile_rtc_late_fusion", False)
        if return_flow_cache or flow_cache is not None or late_tactile:
            if not getattr(self.config, "tactile_rtc", False):
                raise ValueError("Flow caching requires model.tactile_rtc=True")
            if (return_flow_cache or flow_cache is not None) and (
                return_vlm_cache or (vlm_cache is not None and flow_cache is not None)
            ):
                raise ValueError("Use the flow cache as the only cache source")
            split_time = float(self.config.tactile_rtc_split_time)
            split_step = round((1 - split_time) * num_steps)
            if not 0 < split_step < num_steps or not math.isclose(
                1 - split_step / num_steps,
                split_time,
                abs_tol=1e-6,
            ):
                raise ValueError("num_steps must place an Euler boundary at tactile_rtc_split_time")
        if flow_cache is not None:
            if flow_cache.num_steps != num_steps or flow_cache.split_time != split_time:
                raise ValueError("Flow cache integration settings do not match this request")
            # State, RGB, prompt, action layout, and their normalization stay
            # bound to the original chunk. Only tactile observations are fresh.
            fresh = observation
            observation = replace(
                flow_cache.observation,
                tactiles=fresh.tactiles,
                tactile_function_areas=fresh.tactile_function_areas,
                tactile_sensors=fresh.tactile_sensors,
            )
            noise = flow_cache.x_split.clone()
            vlm_cache = flow_cache.vlm_cache
            if rtc_prefix_mask is not None and rtc_prefix_actions is not None:
                if rtc_prefix_actions.shape != noise.shape or rtc_prefix_mask.shape != noise.shape[:2]:
                    raise ValueError("RTC action prefix/mask must match the fixed action chunk")
                if rtc_prefix_mask.to(dtype=torch.bool).all():
                    self._validate_vlm_cache(vlm_cache, observation.state.shape[0], device)
                    return zero_invalid_action_dims(
                        rtc_prefix_actions.to(device=device, dtype=noise.dtype).clone(), observation.action_masks
                    )
        if rtc_prefix_mask is not None and torch.any(rtc_prefix_mask) and rtc_prefix_actions is None:
            raise ValueError("A committed RTC prefix mask requires the corresponding executed actions")

        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        prepared = self._preprocess_observation(observation, train=False)
        images = list(prepared.images.values())
        img_masks = list(prepared.image_masks.values())
        lang_tokens, lang_masks = prepared.tokenized_prompt, prepared.tokenized_prompt_mask
        state, state_masks = prepared.state, prepared.state_masks
        tactiles = prepared.tactiles
        tactile_function_areas, tactile_sensors = prepared.tactile_function_areas, prepared.tactile_sensors
        action_masks, action_loss_weights = prepared.action_masks, prepared.action_loss_weights
        _ = action_loss_weights

        rtc_clean_prefix_mask = None
        if rtc_prefix_actions is not None and rtc_prefix_mask is not None:
            rtc_prefix_actions = rtc_prefix_actions.to(device=device, dtype=noise.dtype)
            if rtc_prefix_actions.shape != noise.shape or rtc_prefix_mask.shape != noise.shape[:2]:
                raise ValueError("RTC action prefix/mask must match the fixed action chunk")
            rtc_clean_prefix_mask = rtc_prefix_mask.to(device=device, dtype=torch.bool)[..., None]
            if action_masks is not None:
                rtc_clean_prefix_mask = rtc_clean_prefix_mask & action_masks.bool()

        # Touch is encoded once, only when the first tactile-enabled step starts.
        # All subsequent update requests already start at the cached split.
        tactile_pack = None

        if self.state_input_mode != "none":
            state_embs_raw, state_embs, state_pad_masks, state_att_masks = self._encode_state_tokens(
                state,
                state_masks,
            )
            state_embs_pack = (state_embs_raw, state_embs, state_pad_masks, state_att_masks)
        else:
            state_embs_pack = None
        if vlm_cache is not None and self.state_input_mode == "vl_expert":
            raise ValueError("VLM cache reuse is incompatible with state_input_mode='vl_expert'")

        if vlm_cache is None:
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
            if self.state_input_mode == "vl_expert":
                prefix_embs = torch.cat([state_embs, prefix_embs], dim=1)
                prefix_pad_masks = torch.cat([state_pad_masks, prefix_pad_masks], dim=1)
                prefix_att_masks = torch.cat([state_att_masks, prefix_att_masks], dim=1)
        else:
            self._validate_vlm_cache(vlm_cache, bsize, device)
            prefix_embs = None
            prefix_pad_masks = vlm_cache.prefix_pad_masks
            prefix_att_masks = None
        attn_impl = self._resolve_attn_implementation(for_inference=True)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = attn_impl  # noqa: SLF001
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001

        if vlm_cache is None:
            prefix_layout = build_prefix_attention_layout(prefix_pad_masks, prefix_att_masks)
            prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(
                prefix_layout.att_2d_masks,
                dtype=self._get_vlm_branch_dtype(),
            )
            prefix_outputs, vlm_past_key_values = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_layout.position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None, None] if self.use_tactile_expert_branch else [prefix_embs, None],
                use_cache=True,
            )
            if cache_vlm_hidden:
                # Same valid-token mean as ftp1-policy-fs, from the existing VLM pass.
                valid = prefix_pad_masks.bool()
                if not valid.any(dim=1).all():
                    raise ValueError("Empty VLM prefix")
                hidden = torch.where(valid[..., None], prefix_outputs[0].float(), 0.0)
                pooled_hidden = (hidden.sum(dim=1) / valid.sum(dim=1, keepdim=True)).detach()
            del prefix_outputs
            prefix_position_ids = prefix_layout.position_ids
        else:
            vlm_past_key_values = vlm_cache.past_key_values
            prefix_position_ids = vlm_cache.prefix_position_ids

        past_key_values = vlm_past_key_values
        tactile_prepared = False

        x_t = zero_invalid_action_dims(noise, action_masks)
        if rtc_clean_prefix_mask is not None:
            x_t = apply_rtc_clean_constraint(x_t, rtc_prefix_actions, rtc_clean_prefix_mask)
        x_split = None
        for step in range(split_step if flow_cache is not None else 0, num_steps):
            if return_flow_cache and step == split_step:
                x_split = x_t.detach().clone()
            if (
                self.config.use_tactile_input
                and not tactile_prepared
                and (not late_tactile or step >= split_step)
            ):
                tactile_embs, tactile_pad_masks = self.embed_tactile(
                    tactiles, tactile_function_areas, tactile_sensors
                )
                if tactile_embs is None:
                    raise ValueError("Tactile-enabled flow steps require valid tactile inputs and metadata")
                tactile_pack = (tactile_embs, tactile_pad_masks)
                if self.use_tactile_expert_branch:
                    tactile_model = self.paligemma_with_expert.gemma_tactile_expert.model
                    tactile_model.config._attn_implementation = attn_impl  # noqa: SLF001
                    tactile_branch_dtype = self._get_tactile_branch_dtype()
                    tactile_embs = tactile_embs.to(dtype=tactile_branch_dtype)
                    tactile_layout = build_tactile_attention_layout(
                        tactile_pad_masks, position_offset=prefix_position_ids[:, -1:] + 1
                    )
                    _, tactile_past_key_values = self.paligemma_with_expert.forward(
                        attention_mask=self._prepare_attention_masks_4d(
                            tactile_layout.att_2d_masks, dtype=tactile_branch_dtype
                        ),
                        position_ids=tactile_layout.position_ids,
                        past_key_values=None,
                        inputs_embeds=[None, tactile_embs, None],
                        use_cache=True,
                    )
                    past_key_values = DynamicCache()
                    for layer_idx in range(len(vlm_past_key_values)):
                        vlm_kv = vlm_past_key_values[layer_idx]
                        tactile_kv = tactile_past_key_values[layer_idx]
                        past_key_values.update(
                            torch.cat([vlm_kv[0], tactile_kv[0]], dim=2),
                            torch.cat([vlm_kv[1], tactile_kv[1]], dim=2),
                            layer_idx,
                        )
                tactile_prepared = True
            time = torch.tensor((num_steps - step) / num_steps, dtype=torch.float32, device=device)
            next_time = torch.tensor((num_steps - step - 1) / num_steps, dtype=torch.float32, device=device)
            dt = next_time - time
            if rtc_clean_prefix_mask is None:
                expanded_time = time.expand(bsize)
            else:
                expanded_time = build_per_action_flow_time(
                    time.expand(bsize),
                    batch_size=bsize,
                    action_horizon=self.config.action_horizon,
                    clean_prefix_mask=rtc_clean_prefix_mask,
                )

            v_t = self.denoise_step(
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
                prefix_embs=prefix_embs,
                tactile_pack=tactile_pack,
                state_embs_pack=state_embs_pack,
                attn_implementation=attn_impl,
            )

            # Keep the conditioned RTC actions clean after every Euler step.
            x_t = x_t + dt * v_t
            if rtc_clean_prefix_mask is not None:
                x_t = apply_rtc_clean_constraint(x_t, rtc_prefix_actions, rtc_clean_prefix_mask)
            x_t = zero_invalid_action_dims(x_t, action_masks)
        if return_flow_cache:
            if x_split is None:
                raise RuntimeError("The flow split boundary was not reached")
            saved_vlm = FTP1VLMCache(
                past_key_values=vlm_past_key_values,
                prefix_pad_masks=prefix_pad_masks.detach().clone(),
                prefix_position_ids=prefix_position_ids.detach().clone(),
                model_id=id(self),
                pooled_hidden=pooled_hidden,
            )
            return x_t, FTP1FlowCache(
                saved_vlm, x_split, _snapshot_flow_observation(observation), split_time, num_steps
            )
        if not return_vlm_cache:
            return x_t
        return x_t, FTP1VLMCache(
            past_key_values=vlm_past_key_values,
            prefix_pad_masks=prefix_pad_masks.detach(),
            prefix_position_ids=prefix_position_ids.detach(),
            model_id=id(self),
        )

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        prefix_embs=None,
        tactile_pack=None,
        state_embs_pack=None,
        attn_implementation: str | None = None,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            x_t,
            timestep,
        )

        if state_embs_pack is not None:
            state_embs_raw, state_embs, state_pad_masks, state_att_masks = state_embs_pack
        if self.state_input_mode == "action_expert":
            assert state_embs_pack is not None
            suffix_embs = torch.cat([state_embs, suffix_embs], dim=1)
            suffix_pad_masks = torch.cat([state_pad_masks, suffix_pad_masks], dim=1)
            suffix_att_masks = torch.cat([state_att_masks, suffix_att_masks], dim=1)
        elif self.state_input_mode == "adarms":
            assert state_embs_pack is not None
            adarms_cond = self._build_adarms_cond_from_state(state_embs_raw, adarms_cond)
        else:
            pass

        action_active_tail_tokens = min(self.config.action_horizon, suffix_pad_masks.shape[1])
        adarms_cond = self._align_action_adarms_cond(
            adarms_cond,
            suffix_token_count=suffix_embs.shape[1],
            action_token_count=action_active_tail_tokens,
        )
        adarms_cond = self._cast_action_adarms_cond(adarms_cond)
        attn_impl = attn_implementation or self._resolve_attn_implementation(for_inference=False)

        if self.use_tactile_expert_branch:
            tactile_pad_masks = tactile_pack[1] if tactile_pack is not None else None
            denoise_layout = build_action_denoise_layout(
                prefix_pad_masks,
                suffix_pad_masks,
                suffix_att_masks,
                tactile_pad_masks=tactile_pad_masks,
            )
            full_att_2d_masks_4d = self._prepare_attention_masks_4d(
                denoise_layout.att_2d_masks,
                dtype=self._get_action_branch_dtype(),
            )
            self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001

            outputs_embeds, _ = self.paligemma_with_expert.forward(
                attention_mask=full_att_2d_masks_4d,
                position_ids=denoise_layout.position_ids,
                past_key_values=past_key_values,
                inputs_embeds=[None, None, suffix_embs],
                use_cache=False,
                adarms_cond=[None, None, adarms_cond],
                adarms_active_tail_tokens=[None, None, action_active_tail_tokens],
            )
            action_out = outputs_embeds[2]
        else:
            denoise_layout = build_action_denoise_layout(
                prefix_pad_masks,
                suffix_pad_masks,
                suffix_att_masks,
            )
            full_att_2d_masks_4d = self._prepare_attention_masks_4d(
                denoise_layout.att_2d_masks,
                dtype=self._get_action_branch_dtype(),
            )
            self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001
            outputs_embeds, _ = self.paligemma_with_expert.forward(
                attention_mask=full_att_2d_masks_4d,
                position_ids=denoise_layout.position_ids,
                past_key_values=past_key_values,
                inputs_embeds=[None, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
                adarms_active_tail_tokens=[None, action_active_tail_tokens],
            )
            action_out = outputs_embeds[1]

        action_out = action_out[:, -self.config.action_horizon :]
        action_out = action_out.to(dtype=torch.float32)
        return self.action_out_proj(action_out)
