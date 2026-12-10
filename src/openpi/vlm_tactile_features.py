"""Frozen, VLM-only chunk features. No action/tactile expert is constructed."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from openpi.workspace_paths import logical_path
from openpi.workspace_paths import physical_path

POOLING = "last_hidden_state_masked_mean_v1"
DEFAULT_VTLA_CHECKPOINT = Path(os.environ.get("VTLA_CHECKPOINT_DIR", "checkpoints/vla"))
DEFAULT_TOKENIZER = (
    Path(os.environ.get("OPENPI_DATA_HOME", str(Path.home() / ".cache/openpi")))
    / "big_vision/paligemma_tokenizer.model"
)


def file_sha256(path: Path) -> str:
    path = physical_path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_signature(checkpoint: Path, tokenizer_path: Path) -> dict:
    checkpoint, tokenizer_path = physical_path(checkpoint), physical_path(tokenizer_path)
    model = json.loads((checkpoint / "model_config.json").read_text())
    if model.get("state_input_mode") not in ("none", "action_expert", "adarms"):
        raise ValueError("VLM-only extraction requires a checkpoint without state tokens in the VLM prefix")
    if model.get("action_horizon") != 30:
        raise ValueError("This workflow requires a 30-step VTLA checkpoint")
    return {
        "checkpoint": str(logical_path(checkpoint)),
        "weights_sha256": file_sha256(checkpoint / "model.safetensors"),
        "model_config_sha256": file_sha256(checkpoint / "model_config.json"),
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "pooling": POOLING,
        "image_preprocessing": "rgb_inter_area_224_div255_times2_minus1",
        "camera_order": ["observation.images.camera_f", "observation.images.camera_l"],
        "chunk_size_30hz": 30,
    }


def pool_vlm_features(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2] or not mask.any(dim=1).all():
        raise ValueError("Need nonempty valid token masks matching the VLM hidden sequence")
    selected = torch.where(mask[..., None], hidden.float(), 0.0)
    return selected.sum(dim=1) / mask.sum(dim=1, keepdim=True)


def read_vlm_state(checkpoint: Path, model: torch.nn.Module, *, validate_only: bool = False) -> dict:
    """Selective safetensors read, including the tied input embedding alias."""
    from safetensors import safe_open

    prefix = "paligemma_with_expert.paligemma."
    state = {}
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as source:
        keys = set(source.keys())
        for name, expected in model.state_dict().items():
            key = prefix + "model." + name
            if key not in keys and name == "language_model.embed_tokens.weight":
                key = prefix + "lm_head.weight"
            if key not in keys or tuple(source.get_slice(key).get_shape()) != tuple(expected.shape):
                raise ValueError(f"Missing or mismatched frozen VLM weight: {name}")
            if not validate_only:
                state[name] = source.get_tensor(key)
    return state


def materialize_vlm_buffers(model: torch.nn.Module) -> None:
    """Rebuild nonpersistent position/RoPE buffers omitted from safetensors."""
    for module in model.modules():
        position = getattr(module, "position_ids", None)
        if isinstance(position, torch.Tensor) and position.is_meta:
            module.register_buffer("position_ids", torch.arange(position.shape[-1])[None], persistent=False)
        inverse = getattr(module, "inv_freq", None)
        if isinstance(inverse, torch.Tensor) and inverse.is_meta:
            inverse, scaling = module.rope_init_fn(module.config, torch.device("cpu"))
            module.register_buffer("inv_freq", inverse, persistent=False)
            module.original_inv_freq = inverse
            module.attention_scaling = scaling
    if any(value.is_meta for value in model.buffers()):
        raise ValueError("Uninitialized nonpersistent VLM buffers")


def initialize_policy_vlm(policy: torch.nn.Module, checkpoint: Path) -> set[str]:
    """Load only the base VLM, preserving fresh action/tactile parameter values."""
    model = policy.paligemma_with_expert.paligemma.model
    state = read_vlm_state(Path(checkpoint), model)
    model.load_state_dict(state, strict=True)
    return {"paligemma_with_expert.paligemma.model." + name for name in state}


class FrozenVLMExtractor:
    """SigLIP + language backbone only; no decoder LM head or policy experts."""

    def __init__(self, checkpoint: Path, *, tokenizer_path: Path = DEFAULT_TOKENIZER, device: str = "cuda:0"):
        import sentencepiece
        from transformers import PaliGemmaModel

        from openpi.models.gemma import get_config
        from openpi.models_pytorch.vla_gemma_pytorch import make_paligemma_config

        self.checkpoint = physical_path(checkpoint)
        tokenizer_path = physical_path(tokenizer_path)
        saved = json.loads((self.checkpoint / "model_config.json").read_text())
        if saved.get("state_input_mode") == "vl_expert":
            raise ValueError("Checkpoint requires state tokens, contrary to the selected image/text-only VLM input")
        self.max_len = int(saved["max_token_len"])
        self.device = torch.device(device)
        configuration = make_paligemma_config(get_config(saved["paligemma_variant"]))
        configuration.text_config._attn_implementation = "eager"  # noqa: SLF001
        with torch.device("meta"):
            self.model = PaliGemmaModel(configuration)
        self.model.load_state_dict(read_vlm_state(self.checkpoint, self.model), strict=True, assign=True)
        materialize_vlm_buffers(self.model)
        # Preserve the checkpoint's mixed norm/patch dtypes on CUDA, exactly
        # as VLA does. CPU validation uses FP32 consistently.
        if self.device.type == "cpu":
            self.model.float()
        self.model.to(self.device).eval().requires_grad_(requires_grad=False)
        self.width = int(configuration.text_config.hidden_size)
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))

    def tokenize(self, prompt: str) -> tuple[list[int], list[bool]]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        if not cleaned.endswith("."):
            cleaned += "."
        values = self.tokenizer.encode(cleaned, add_bos=True) + self.tokenizer.encode("\n")
        if len(values) > self.max_len:
            raise ValueError("Task prompt exceeds the checkpoint max_token_len")
        return values + [0] * (self.max_len - len(values)), [True] * len(values) + [False] * (
            self.max_len - len(values)
        )

    @torch.inference_mode()
    def encode(self, cameras: np.ndarray, prompts: list[str]) -> torch.Tensor:
        """Input uint8 RGB (B,2,H,W,3); output pooled final-layer (B,D), CPU FP32."""
        if cameras.dtype != np.uint8 or cameras.ndim != 5 or cameras.shape[1] != 2 or cameras.shape[-1] != 3:
            raise ValueError("VLM cameras must be uint8 RGB (B,2,H,W,3)")
        if len(prompts) != len(cameras):
            raise ValueError("One task prompt is required per camera pair")
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            embeddings, masks = [], []
            images = torch.from_numpy(cameras.copy()).to(self.device, dtype=torch.float32) / 255 * 2 - 1
            for index in range(2):
                encoded = self.model.get_image_features(images[:, index].permute(0, 3, 1, 2))
                embeddings.append(encoded)
                masks.append(torch.ones(encoded.shape[:2], device=self.device, dtype=torch.bool))
            tokenized = [self.tokenize(prompt) for prompt in prompts]
            tokens = torch.tensor([item[0] for item in tokenized], device=self.device, dtype=torch.long)
            masks.append(torch.tensor([item[1] for item in tokenized], device=self.device, dtype=torch.bool))
            embeddings.append(self.model.language_model.embed_tokens(tokens) * math.sqrt(self.width))
            hidden_input = torch.cat(embeddings, dim=1)
            mask = torch.cat(masks, dim=1)
            allowed = mask[:, None, :, None] & mask[:, None, None, :]
            attention = torch.where(allowed, 0.0, torch.finfo(hidden_input.dtype).min).to(hidden_input.dtype)
            output = self.model.language_model(
                inputs_embeds=hidden_input,
                attention_mask=attention,
                position_ids=mask.long().cumsum(-1) - 1,
                use_cache=False,
            ).last_hidden_state
            result = pool_vlm_features(output, mask).cpu()
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite VLM output")
            return result


class VLMFeatureTable:
    """Spawn-safe memory-mapped pooled features indexed by (episode, anchor)."""

    def __init__(self, path: Path, keys: list[tuple[str, int]], width: int, metadata: dict):
        self.path, self.width, self.metadata = physical_path(path), width, metadata
        self.lookup = {tuple(key): i for i, key in enumerate(keys)}
        self.values = None

    def __getitem__(self, key):
        if self.values is None:
            self.values = np.load(self.path, mmap_mode="r", allow_pickle=False)
        return self.values[self.lookup[key]]

    def __getstate__(self):
        return {**self.__dict__, "values": None}


def vlm_cache_spec(episodes, directory, identity, width=2048, *, chunk_keys=None):
    from openpi.dataset_vlm_tactile_gripper import chunk_start
    from openpi.dataset_vlm_tactile_gripper import digest_json

    keys = (
        [
            (ep.key, anchor)
            for ep in episodes
            for anchor in sorted({chunk_start(t) for t in np.flatnonzero(ep.phase >= 0)})
        ]
        if chunk_keys is None
        else list(chunk_keys)
    )
    contract = {"vlm": identity, "episodes": [[ep.key, ep.signature] for ep in episodes], "keys": keys, "width": width}
    signature = digest_json(contract)
    return keys, contract, signature, physical_path(directory) / signature


def vlm_cache_complete(episodes, directory, identity, width=2048):
    keys, _, _, folder = vlm_cache_spec(episodes, directory, identity, width)
    if not (folder / "manifest.json").is_file() or not (folder / "done.npy").is_file():
        return False
    done = np.load(folder / "done.npy", mmap_mode="r", allow_pickle=False)
    return done.shape == (len(keys),) and bool(done.all()) and (folder / "features.npy").is_file()


def merge_vlm_caches(episodes, directory, identity, shards, width=2048):
    """Merge independently committed rank caches into the standard evaluation cache."""
    from filelock import FileLock

    from openpi.dataset_vlm_tactile_gripper import atomic_json

    keys, contract, signature, folder = vlm_cache_spec(episodes, directory, identity, width)
    lookup = {key: i for i, key in enumerate(keys)}
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "extract.lock")):
        if not (folder / "manifest.json").exists():
            values = np.lib.format.open_memmap(
                folder / "features.npy", mode="w+", dtype=np.float16, shape=(len(keys), width)
            )
            values[:] = 0
            values.flush()
            done = np.lib.format.open_memmap(folder / "done.npy", mode="w+", dtype=bool, shape=(len(keys),))
            done[:] = False
            done.flush()
            atomic_json(folder / "manifest.json", {"signature": signature, "contract": contract})
        values = np.load(folder / "features.npy", mmap_mode="r+", allow_pickle=False)
        done = np.load(folder / "done.npy", mmap_mode="r+", allow_pickle=False)
        if values.shape != (len(keys), width) or done.shape != (len(keys),):
            raise ValueError("Corrupt merged VLM cache shapes")
        for shard in shards:
            if shard is None:
                continue
            path = physical_path(shard["feature_file"])
            manifest = json.loads((path.parent / "manifest.json").read_text())
            saved = manifest["contract"]
            if saved["vlm"] != identity or saved["width"] != width or saved["episodes"] != contract["episodes"]:
                raise ValueError("VLM shard contract mismatch")
            incoming = np.load(path, mmap_mode="r", allow_pickle=False)
            complete = np.load(path.parent / "done.npy", mmap_mode="r", allow_pickle=False)
            if not complete.all() or not np.isfinite(incoming).all():
                raise ValueError("Incomplete or nonfinite VLM feature shard")
            indices = [lookup[tuple(key)] for key in saved["keys"]]
            values[indices] = incoming
            values.flush()
            done[indices] = True
            done.flush()
        if not done.all() or not np.isfinite(values).all():
            raise ValueError("VLM feature shards do not cover all chunks")


def prepare_vlm_cache(
    episodes,
    directory: Path,
    identity: dict,
    *,
    width: int = 2048,
    batch_size: int = 4,
    device: str = "cuda:0",
    tokenizer_path: Path = DEFAULT_TOKENIZER,
    extractor_factory=None,
    chunk_keys=None,
):
    """Resumable deterministic extraction; reuse never constructs a VLM."""
    import gc
    import logging

    from filelock import FileLock

    from openpi.dataset_vlm_tactile_gripper import atomic_json
    from openpi.dataset_vlm_tactile_gripper import read_chunk_cameras

    keys, contract, signature, folder = vlm_cache_spec(episodes, directory, identity, width, chunk_keys=chunk_keys)
    if not keys or batch_size < 1:
        raise ValueError("Need eligible chunks and positive VLM extraction batch_size")
    folder.mkdir(parents=True, exist_ok=True)
    by_key = {ep.key: ep for ep in episodes}
    with FileLock(str(folder / "extract.lock")):
        manifest = folder / "manifest.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved["signature"] != signature:
                raise ValueError("VLM feature cache signature mismatch")
        else:
            array = np.lib.format.open_memmap(
                folder / "features.npy", mode="w+", dtype=np.float16, shape=(len(keys), width)
            )
            array[:] = 0
            array.flush()
            done = np.lib.format.open_memmap(folder / "done.npy", mode="w+", dtype=bool, shape=(len(keys),))
            done[:] = False
            done.flush()
            atomic_json(manifest, {"signature": signature, "contract": contract})
        array = np.load(folder / "features.npy", mmap_mode="r+", allow_pickle=False)
        done = np.load(folder / "done.npy", mmap_mode="r+", allow_pickle=False)
        if array.shape != (len(keys), width) or done.shape != (len(keys),):
            raise ValueError("Corrupt VLM cache shapes")
        missing = np.flatnonzero(~done)
        extractor = None
        try:
            if len(missing):
                factory = extractor_factory or (
                    lambda: FrozenVLMExtractor(
                        Path(identity["checkpoint"]), tokenizer_path=tokenizer_path, device=device
                    )
                )
                extractor = factory()
                for start in range(0, len(missing), batch_size):
                    indices = missing[start : start + batch_size]
                    batch_keys = [keys[int(index)] for index in indices]
                    cameras = np.stack([read_chunk_cameras(by_key[name], anchor) for name, anchor in batch_keys])
                    values = extractor.encode(cameras, [by_key[name].prompt for name, _ in batch_keys])
                    values = values.detach().cpu().float().numpy()
                    if values.shape != (len(indices), width) or not np.isfinite(values).all():
                        raise ValueError("Invalid VLM pooled feature batch")
                    array[indices] = values.astype(np.float16)
                    array.flush()
                    done[indices] = True
                    done.flush()
                    logging.info("VLM-only feature cache: %d/%d chunks", int(done.sum()), len(keys))
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite cached VLM features")
        finally:
            del extractor
            gc.collect()
            if str(device).startswith("cuda") and torch.cuda.is_initialized():
                with torch.cuda.device(torch.device(device)):
                    torch.cuda.empty_cache()
        del array, done
    metadata = {
        "signature": signature,
        "vlm": identity,
        "chunks": len(keys),
        "width": width,
        "feature_file": str(folder / "features.npy"),
    }
    return VLMFeatureTable(folder / "features.npy", keys, width, metadata)
