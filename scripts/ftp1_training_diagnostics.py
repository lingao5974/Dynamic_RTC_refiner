"""Bounded failure diagnostics and static-buffer handling for FTP1 training."""

from __future__ import annotations

import faulthandler
import logging
import os
from pathlib import Path
import time


def configure_training_diagnostics(directory: Path) -> None:
    """Apply before process-group creation, including single-node torchrun jobs."""
    directory.mkdir(parents=True, exist_ok=True)
    defaults = {
        "TORCH_NCCL_TRACE_BUFFER_SIZE": "4096",
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
        "TORCH_NCCL_DESYNC_DEBUG": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "TORCH_NCCL_ENABLE_MONITORING": "1",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "600",
        "TORCH_NCCL_DEBUG_INFO_TEMP_FILE": str(directory / "flight_recorder.rank"),
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "INIT,NET,ENV",
        "NCCL_DEBUG_FILE": str(directory / "nccl.%h.%p.log"),
    }
    for name, value in defaults.items():
        os.environ.setdefault(name, value)


def should_broadcast_ftp1_buffers(model) -> bool:
    """Keep synchronization for unknown buffers; skip only audited constants.

    FTP1's current buffers are SigLIP position IDs and default Gemma RoPE
    frequencies. Gradient all-reduces and DDP parameter initialization are intact.
    """
    mutable = []
    for module_name, module in model.named_modules():
        for name, _buffer in module.named_buffers(recurse=False):
            kind = type(module).__name__
            static_positions = kind == "SiglipVisionEmbeddings" and name == "position_ids"
            static_rope = (
                kind == "GemmaRotaryEmbedding"
                and name == "inv_freq"
                and not getattr(getattr(module, "config", None), "rope_scaling", None)
            )
            if not (static_positions or static_rope):
                mutable.append(f"{module_name}.{name}")
    override = os.environ.get("FTP1_DDP_BROADCAST_BUFFERS", "auto").lower()
    if override not in {"auto", "true", "false"}:
        raise ValueError("FTP1_DDP_BROADCAST_BUFFERS must be auto, true or false")
    if override == "false" and mutable:
        raise ValueError(f"Cannot disable synchronization of unaudited buffers: {mutable}")
    enabled = override == "true" or bool(mutable)
    logging.info("DDP broadcast_buffers=%s; unaudited buffers=%s", enabled, mutable)
    return enabled


class TrainingStallTrace:
    """Native faulthandler timer still captures stacks when Python's GIL stalls."""

    def __init__(self, path: Path, timeout_seconds: int = 600):
        if timeout_seconds < 0:
            raise ValueError("FTP1_STALL_TRACE_SECONDS must be non-negative (0 disables it)")
        self.path = path
        self.timeout_seconds = timeout_seconds
        self._file = None

    def __enter__(self):
        if self.timeout_seconds:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a")
            self.reset(0)
            logging.info("Training stall stack file: %s (timeout=%ss)", self.path, self.timeout_seconds)
        return self

    def reset(self, step: int) -> None:
        if self._file is None:
            return
        faulthandler.cancel_dump_traceback_later()
        if step % 100 == 0:
            self._file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} progress before step={step}\n")
            self._file.flush()
        faulthandler.dump_traceback_later(self.timeout_seconds, repeat=True, file=self._file)

    def __exit__(self, *_exc):
        if self._file is not None:
            faulthandler.cancel_dump_traceback_later()
            self._file.close()
            self._file = None
