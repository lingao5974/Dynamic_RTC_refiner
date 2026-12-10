"""Frozen BGE CLS embeddings, episode prompts, and portable task-level caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F  # noqa: N812

DEFAULT_TEXT_MODEL = "BAAI/bge-small-zh-v1.5"
TEXT_PREPROCESSING = "hf_auto_model_normalized_cls_v1"


def normalize_prompt(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Each prompt must be a nonempty string")
    return " ".join(value.split())


def resolve_episode_prompts(
    names: list[str], *, prompt: str | None = None, prompt_file: str | Path | None = None
) -> dict[str, str]:
    """An explicit episode entry overrides the explicit global default."""
    if prompt is None and prompt_file is None:
        return {}
    entries = {}
    default = normalize_prompt(prompt) if prompt is not None else None
    if prompt_file is not None:
        document = json.loads(Path(prompt_file).read_text(encoding="utf-8"))
        if not isinstance(document, dict) or set(document) - {"default_prompt", "episodes"}:
            raise ValueError("Prompt JSON needs only default_prompt and/or episodes")
        if default is None and document.get("default_prompt") is not None:
            default = normalize_prompt(document["default_prompt"])
        entries = document.get("episodes", {})
        if not isinstance(entries, dict):
            raise ValueError("Prompt JSON episodes must map episode names to strings")
        entries = {key: normalize_prompt(value) for key, value in entries.items()}
    missing = [name for name in names if name not in entries and default is None]
    if missing:
        raise ValueError(f"Missing prompt for episodes: {missing[:5]}")
    return {name: entries.get(name, default) for name in names}


def text_asset_signature(directory: str | Path) -> str:
    """Hash weights AND tokenizer/config; paths and timestamps are irrelevant."""
    root = Path(directory)
    files = sorted(path for path in root.rglob("*") if path.is_file() and ".cache" not in path.parts)
    if not files or not (root / "config.json").is_file():
        raise FileNotFoundError(f"Missing saved text encoder assets: {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


class FrozenPromptEncoder:
    """Independent frozen text model. Never enters the tactile optimizer or GPU."""

    def __init__(
        self,
        model_name: str | Path,
        *,
        max_length: int = 128,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ):
        from transformers import AutoModel
        from transformers import AutoTokenizer

        if max_length < 1:
            raise ValueError("text max_length must be positive")
        options = {"local_files_only": local_files_only, "trust_remote_code": False}
        if cache_dir is not None:
            options["cache_dir"] = str(cache_dir)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_name), **options)
            self.model = AutoModel.from_pretrained(str(model_name), **options).cpu().float().eval()
        except OSError as error:
            raise RuntimeError(
                f"Cannot load frozen text encoder {model_name}. Allow its first download or set "
                "--text-model /path/to/local/bge-small-zh-v1.5 --text-local-files-only."
            ) from error
        self.model.requires_grad_(requires_grad=False)
        self.max_length = max_length
        if max_length > self.model.config.max_position_embeddings:
            raise ValueError("text max_length exceeds encoder position capacity")
        self.embedding_dim = int(self.model.config.hidden_size)
        self.cache: dict[str, torch.Tensor] = {}

    def encode(self, prompts: list[str]) -> torch.Tensor:
        prompts = [normalize_prompt(prompt) for prompt in prompts]
        missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self.cache))
        for start in range(0, len(missing), 32):
            texts = missing[start : start + 32]
            tokens = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
            if tokens["input_ids"].shape[1] > self.max_length:
                raise ValueError(f"Prompt exceeds --text-max-length={self.max_length}; shorten its description")
            with torch.inference_mode():
                values = F.normalize(self.model(**tokens).last_hidden_state[:, 0].float(), p=2, dim=-1)
            # Clone outside inference_mode: the trainable projection needs to
            # save these ordinary tensors for its weight gradient.
            for text, value in zip(texts, values, strict=True):
                self.cache[text] = value.clone()
        return torch.stack([self.cache[prompt] for prompt in prompts])

    def save(self, directory: str | Path) -> str:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory, safe_serialization=True)
        self.tokenizer.save_pretrained(directory)
        return text_asset_signature(directory)


def build_prompt_conditioning(
    episode_prompts: dict[str, str],
    directory: Path,
    *,
    model_name: str,
    max_length: int,
    cache_dir: Path | None,
    local_files_only: bool,
) -> dict:
    encoder = FrozenPromptEncoder(
        model_name, max_length=max_length, cache_dir=cache_dir, local_files_only=local_files_only
    )
    prompts = sorted(set(episode_prompts.values()))
    embeddings = encoder.encode(prompts)
    signature = encoder.save(directory)
    return {
        "preprocessing": TEXT_PREPROCESSING,
        "encoder_model": model_name,
        "encoder_signature": signature,
        "max_length": max_length,
        "embedding_dim": encoder.embedding_dim,
        "prompts": prompts,
        "embeddings": embeddings,
    }


def prompt_metadata(conditioning: dict) -> dict:
    return {key: value for key, value in conditioning.items() if key not in ("embeddings", "prompts")}


class PromptFeatureCache:
    """Known prompts need no text assets; unseen prompts lazily load the snapshot."""

    def __init__(self, conditioning: dict, asset_dir: str | Path):
        if conditioning.get("preprocessing") != TEXT_PREPROCESSING:
            raise ValueError("Unsupported prompt embedding preprocessing")
        self.metadata = prompt_metadata(conditioning)
        self.asset_dir = Path(asset_dir)
        self.prompts = [normalize_prompt(value) for value in conditioning["prompts"]]
        embeddings = conditioning["embeddings"].detach().cpu().float()
        if (
            embeddings.shape != (len(self.prompts), conditioning["embedding_dim"])
            or not torch.isfinite(embeddings).all()
            or len(set(self.prompts)) != len(self.prompts)
        ):
            raise ValueError("Invalid saved prompt embeddings")
        self.cache = dict(zip(self.prompts, embeddings.unbind(), strict=True))
        self.encoder: FrozenPromptEncoder | None = None

    def encode(self, prompts: list[str]) -> torch.Tensor:
        prompts = [normalize_prompt(prompt) for prompt in prompts]
        missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self.cache))
        if missing:
            if self.encoder is None:
                signature = text_asset_signature(self.asset_dir)
                if signature != self.metadata["encoder_signature"]:
                    raise ValueError("Saved text encoder weights/tokenizer differ from checkpoint")
                self.encoder = FrozenPromptEncoder(
                    self.asset_dir, max_length=self.metadata["max_length"], local_files_only=True
                )
            for text, value in zip(missing, self.encoder.encode(missing), strict=True):
                self.cache[text] = value
        return torch.stack([self.cache[prompt] for prompt in prompts])
