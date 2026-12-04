import os
import time

import pytest
import torch

from scripts.ftp1_training_diagnostics import TrainingStallTrace
from scripts.ftp1_training_diagnostics import configure_training_diagnostics
from scripts.ftp1_training_diagnostics import should_broadcast_ftp1_buffers


def test_diagnostics_apply_to_single_node_and_respect_explicit_overrides(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "environ", {"TORCH_NCCL_TRACE_BUFFER_SIZE": "123"})
    configure_training_diagnostics(tmp_path)
    assert os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] == "123"
    assert os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] == "1"
    assert os.environ["TORCH_NCCL_DESYNC_DEBUG"] == "1"
    assert os.environ["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"].startswith(str(tmp_path))


def test_unaudited_mutable_buffers_keep_ddp_synchronization(monkeypatch):
    model = torch.nn.BatchNorm1d(3)
    monkeypatch.delenv("FTP1_DDP_BROADCAST_BUFFERS", raising=False)
    assert should_broadcast_ftp1_buffers(model)
    monkeypatch.setenv("FTP1_DDP_BROADCAST_BUFFERS", "false")
    with pytest.raises(ValueError, match="unaudited"):
        should_broadcast_ftp1_buffers(model)


def test_native_stall_trace_records_blocked_python_stack(tmp_path):
    path = tmp_path / "stack.log"
    with TrainingStallTrace(path, timeout_seconds=1):
        time.sleep(1.2)
    trace = path.read_text()
    assert "Timeout" in trace
    assert "test_native_stall_trace_records_blocked_python_stack" in trace


def test_disabled_stall_trace_does_not_open_file(tmp_path):
    path = tmp_path / "disabled.log"
    with TrainingStallTrace(path, timeout_seconds=0) as trace:
        trace.reset(10)
    assert not path.exists()
