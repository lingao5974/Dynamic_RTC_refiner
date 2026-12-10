"""LeRobot v3 native 90 Hz samples paired with causal 30-step VLM chunks."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
from filelock import FileLock
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from torch.utils.data import Sampler

from openpi.tactile_images import resize_tactile_image
from openpi.workspace_paths import logical_path
from openpi.workspace_paths import physical_path

CAMERAS = ("observation.images.camera_f", "observation.images.camera_l")
TACTILES = ("observation.tactile_videos.sensor_left.defm_change", "observation.tactile_videos.sensor_right.defm_change")
SAMPLE_CONTRACT = "native90_adjacent_action_delta_chunk30_contact_phases_v1"


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".json-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def path_fingerprint(path: Path) -> dict:
    path = physical_path(path)
    stat = path.stat()
    return {"path": str(logical_path(path)), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


@dataclasses.dataclass
class NativeEpisode:
    key: str
    root: Path
    parquet: Path
    episode_index: int
    positions: np.ndarray
    observed_positions: np.ndarray
    contacts: np.ndarray
    phase: np.ndarray
    videos: dict[str, Path]
    offsets: dict[str, int]
    prompt: str
    signature: str

    @property
    def length(self) -> int:
        return len(self.positions)

    @property
    def deltas(self) -> np.ndarray:
        return np.diff(self.positions).astype(np.float32)

    def summary(self) -> dict:
        return {
            "episode": self.key,
            "episode_index": self.episode_index,
            "root": str(logical_path(self.root)),
            "native_frames": self.length,
            "signature": self.signature,
            "approaching": int((self.phase == 0).sum()),
            "contact": int((self.phase == 1).sum()),
        }


def contact_phases(
    positions, contacts, *, near_frames: int = 27, closing_epsilon: float = 1e-8, stable_frames: int = 1
) -> np.ndarray:
    """Future contact is used for OFFLINE eligibility only, never as input."""
    positions = np.asarray(positions, dtype=np.float64)
    contacts = np.asarray(contacts)
    if (
        len(positions) < 2
        or contacts.shape != (len(positions), 2)
        or not np.isfinite(positions).all()
        or not np.isin(contacts, [0, 1]).all()
        or near_frames < 1
        or stable_frames < 1
    ):
        raise ValueError("Need finite adjacent positions and aligned binary left/right contacts")
    both = contacts.astype(bool).all(axis=1)
    onsets = np.flatnonzero(both & ~np.r_[False, both[:-1]])
    near = np.zeros(len(positions), dtype=bool)
    for onset in onsets:
        near[max(0, onset - near_frames) : onset] = True
    stable = both.copy()
    for offset in range(1, stable_frames):
        stable &= np.r_[np.zeros(offset, dtype=bool), both[:-offset]] if offset < len(both) else False
    phase = np.full(len(positions) - 1, -1, dtype=np.int8)
    phase[near[:-1] & ~both[:-1] & (np.diff(positions) < -closing_epsilon)] = 0
    phase[stable[:-1]] = 1
    return phase


def discover_native_episodes(
    data_dir: Path,
    *,
    near_seconds: float = 0.3,
    closing_epsilon: float = 1e-8,
    stable_frames: int = 1,
    limit: int | None = None,
    data_dirs: list[str | Path] | None = None,
) -> list[NativeEpisode]:
    """Honor v3 video offsets and episode boundaries even in shared files."""
    data_dir = physical_path(data_dir)
    if data_dirs is not None:
        roots = sorted((physical_path(path) for path in data_dirs), key=lambda path: (path.name, str(path)))
        if len(set(roots)) != len(roots) or len({path.name for path in roots}) != len(roots):
            raise ValueError("Dataset roots must be unique and have distinct directory names")
        if any(not (path / "meta/info.json").is_file() for path in roots):
            raise ValueError("Every explicit dataset root must have meta/info.json")
    else:
        roots = (
            [data_dir]
            if (data_dir / "meta/info.json").is_file()
            else sorted(p for p in data_dir.iterdir() if (p / "meta/info.json").is_file())
        )
    if not roots or not math.isfinite(near_seconds) or near_seconds <= 0:
        raise ValueError("Need LeRobot roots and a positive near-contact window")
    roots = [physical_path(root) for root in roots]
    episodes = []
    for root in roots:
        info = json.loads((root / "meta/info.json").read_text())
        if info["fps"] != 30:
            raise ValueError("VTLA dataset rows must be 30Hz")
        for key in TACTILES:
            feature = info["features"].get(key, {})
            if feature.get("video.fps") != 90:
                raise ValueError(f"Need native 90Hz defm_change video: {key}")
        names = {key: info["features"][key]["names"][-1] for key in ("observation.state", "action")}
        tasks = {row["task_index"]: row["task"] for row in pq.read_table(root / "meta/tasks.parquet").to_pylist()}
        records = []
        for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
            records.extend(pq.read_table(path).to_pylist())
        for record in sorted(records, key=lambda row: row["episode_index"]):
            index = int(record["episode_index"])
            relative = info["data_path"].format(
                chunk_index=record["data/chunk_index"], file_index=record["data/file_index"]
            )
            parquet = root / relative
            rows = pq.read_table(
                parquet,
                filters=[("episode_index", "=", index)],
                columns=["observation.state", "action", "task_index", "frame_index"],
            ).to_pylist()
            if len(rows) != record["length"] or [row["frame_index"] for row in rows] != list(range(len(rows))):
                raise ValueError(f"Invalid episode row alignment: {parquet}, episode {index}")
            state = np.asarray([row["observation.state"] for row in rows], dtype=np.float64)
            action = np.asarray([row["action"] for row in rows], dtype=np.float64)
            if (
                state.ndim != 3
                or action.ndim != 3
                or state.shape[:2] != (len(rows), 3)
                or action.shape[:2] != state.shape[:2]
            ):
                raise ValueError("Each row must hold three real aligned 90Hz state/action subframes")
            positions = action[..., names["action"].index("gripper")].reshape(-1)
            observed = state[..., names["observation.state"].index("gripper")].reshape(-1)
            contacts = state[
                ..., [names["observation.state"].index(k) for k in ("left_contact", "right_contact")]
            ].reshape(-1, 2)
            if not np.isfinite(observed).all():
                raise ValueError("Nonfinite observed gripper state")
            phase = contact_phases(
                positions,
                contacts,
                near_frames=max(1, round(near_seconds * 90)),
                closing_epsilon=closing_epsilon,
                stable_frames=stable_frames,
            )
            videos, offsets = {}, {}
            for key in (*CAMERAS, *TACTILES):
                relative = info["video_path"].format(
                    video_key=key,
                    chunk_index=record[f"videos/{key}/chunk_index"],
                    file_index=record[f"videos/{key}/file_index"],
                )
                videos[key] = root / relative
                rate = 90 if key in TACTILES else 30
                start = float(record[f"videos/{key}/from_timestamp"])
                offset = round(start * rate)
                if abs(start * rate - offset) > 0.05:
                    raise ValueError("Video episode offset is not aligned to its native frame rate")
                offsets[key] = offset
            task_ids = {row["task_index"] for row in rows}
            if len(task_ids) != 1:
                raise ValueError("Changing tasks inside an episode requires per-chunk prompts")
            prompt = str(tasks[next(iter(task_ids))]).strip()
            prompt = prompt if prompt.endswith(".") else prompt + "."
            signature = digest_json(
                {
                    "parquet": path_fingerprint(parquet),
                    "episode_index": index,
                    "positions": hashlib.sha256(positions.tobytes()).hexdigest(),
                    "observed": hashlib.sha256(observed.tobytes()).hexdigest(),
                    "contacts": hashlib.sha256(contacts.tobytes()).hexdigest(),
                    "videos": {k: path_fingerprint(p) for k, p in videos.items()},
                    "offsets": offsets,
                    "prompt": prompt,
                }
            )
            episodes.append(
                NativeEpisode(
                    f"{root.name}/episode_{index:06d}",
                    root,
                    parquet,
                    index,
                    positions,
                    observed,
                    contacts,
                    phase,
                    videos,
                    offsets,
                    prompt,
                    signature,
                )
            )
            if limit and len(episodes) >= limit:
                return episodes
    if not episodes:
        raise ValueError("No native episodes found")
    return episodes


def chunk_start(native_frame: int) -> int:
    """30Hz anchor; bookkeeping only, never a model input."""
    return (int(native_frame) // 90) * 30


def read_video_frames(path: Path, start: int, count: int, *, size: int, fps: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or abs(actual_fps - fps) > 0.5:
            raise ValueError(f"Cannot open {fps}Hz video: {path}, fps={actual_fps}")
        if start + count > capture.get(cv2.CAP_PROP_FRAME_COUNT):
            raise ValueError(f"Video too short for aligned episode: {path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(count):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Decode failed: {path}")
            frames.append(resize_tactile_image(frame, size, color_order="BGR"))
        return np.stack(frames)
    finally:
        capture.release()


def read_chunk_cameras(episode: NativeEpisode, anchor: int, *, size: int = 224) -> np.ndarray:
    return np.stack(
        [
            read_video_frames(episode.videos[key], episode.offsets[key] + anchor, 1, size=size, fps=30)[0].transpose(
                1, 2, 0
            )
            for key in CAMERAS
        ]
    )


class ChunkPixelStore:
    """Compressed chunk pixels on disk, bounded decompressed LRU per worker."""

    def __init__(self, directory: Path, image_size: int = 224, max_chunks: int = 8):
        self.directory, self.image_size, self.max_chunks = physical_path(directory), image_size, max_chunks
        self.arrays = OrderedDict()

    def __getstate__(self):
        return {**self.__dict__, "arrays": OrderedDict()}

    def read(self, episode: NativeEpisode, anchor: int, *, keep_memory: bool = True) -> np.ndarray:
        key = digest_json([episode.signature, anchor, self.image_size, "rgb_inter_area_v1"])
        if key in self.arrays:
            self.arrays.move_to_end(key)
            return self.arrays[key]
        path = self.directory / key[:2] / (key + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                count = min(90, episode.length - anchor * 3)
                values = np.stack(
                    [
                        read_video_frames(
                            episode.videos[k], episode.offsets[k] + anchor * 3, count, size=self.image_size, fps=90
                        )
                        for k in TACTILES
                    ],
                    axis=1,
                )
                fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pixels-")
                try:
                    with os.fdopen(fd, "wb") as stream:
                        np.savez_compressed(stream, images=values, nonblack=np.any(values, axis=(1, 2, 3, 4)))
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(name, path)
                finally:
                    Path(name).unlink(missing_ok=True)
            with np.load(path, allow_pickle=False) as data:
                values = data["images"]
        expected = (min(90, episode.length - anchor * 3), 2, 3, self.image_size, self.image_size)
        if values.shape != expected or values.dtype != np.uint8:
            raise ValueError(f"Invalid pixel cache: {path}")
        if keep_memory:
            self.arrays[key] = values
            while len(self.arrays) > self.max_chunks:
                self.arrays.popitem(last=False)
        return values

    def nonblack(self, episode: NativeEpisode, anchor: int) -> np.ndarray:
        key = digest_json([episode.signature, anchor, self.image_size, "rgb_inter_area_v1"])
        path = self.directory / key[:2] / (key + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if "nonblack" in data:
                    return data["nonblack"]
        pixels = self.read(episode, anchor, keep_memory=False)
        return np.any(pixels, axis=(1, 2, 3, 4))


def prepare_phase_pixels(
    episodes: list[NativeEpisode],
    store: ChunkPixelStore,
    *,
    workers: int = 4,
    rank: int = 0,
    world_size: int = 1,
    apply_filter: bool = True,
) -> dict:
    jobs = [
        (i, int(anchor))
        for i, ep in enumerate(episodes)
        for anchor in sorted({chunk_start(t) for t in np.flatnonzero(ep.phase >= 0)})
    ]

    jobs = jobs[rank::world_size]

    def prepare(job):
        index, anchor = job
        return index, anchor, store.nonblack(episodes[index], anchor)

    import logging

    removed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for completed, (index, anchor, nonblack) in enumerate(pool.map(prepare, jobs), 1):
            ep = episodes[index]
            first, stop = anchor * 3, min(anchor * 3 + len(nonblack), len(ep.phase))
            drop = ~nonblack[: stop - first] & (ep.deltas[first:stop] == 0) & (ep.phase[first:stop] >= 0)
            removed += int(drop.sum())
            if apply_filter:
                ep.phase[first:stop][drop] = -1
            if completed % 50 == 0 or completed == len(jobs):
                logging.info("defm_change chunk preparation: %d/%d", completed, len(jobs))
    return {"chunks_prepared": len(jobs), "filtered_black_holding": removed}


def split_episode_keys(episodes, *, val_fraction=0.02, seed=42) -> dict[str, list[str]]:
    if not 0 < val_fraction < 1 or len(episodes) < 2:
        raise ValueError("Need at least two episodes and a valid validation fraction")
    keys = np.random.default_rng(seed).permutation([ep.key for ep in episodes]).tolist()
    count = min(len(keys) - 1, max(1, round(len(keys) * val_fraction)))
    return {"val": keys[:count], "train": keys[count:]}


class VLMGripperDataset(Dataset):
    """Network inputs are exactly left, right and pooled VLM features."""

    def __init__(
        self,
        episodes: list[NativeEpisode],
        store: ChunkPixelStore,
        features: dict,
        *,
        delta_scale=1000.0,
        moving_epsilon=1e-8,
    ):
        self.episodes, self.store, self.features = episodes, store, features
        self.delta_scale, self.moving_epsilon = delta_scale, moving_epsilon
        self.samples = [(i, int(t)) for i, ep in enumerate(episodes) for t in np.flatnonzero(ep.phase >= 0)]
        if not self.samples:
            raise ValueError("No contact-phase samples in this split")
        self.phase = np.array([episodes[i].phase[t] for i, t in self.samples], dtype=np.int8)
        self.groups = {}
        for index, (i, t) in enumerate(self.samples):
            key = (episodes[i].key, chunk_start(t))
            self.groups.setdefault((int(self.phase[index]), key), []).append(index)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        i, t = self.samples[index]
        ep = self.episodes[i]
        anchor = chunk_start(t)
        pixels = self.store.read(ep, anchor)[t - anchor * 3]
        images = torch.from_numpy(pixels.copy()).float().div_(255)
        raw = np.asarray(self.features[(ep.key, anchor)], dtype=np.float32).copy()
        delta = float(ep.deltas[t])
        return {
            "left": images[0],
            "right": images[1],
            "vlm_features": torch.from_numpy(raw),
            "target": torch.tensor([delta * self.delta_scale]),
            "moving": torch.tensor(abs(delta) > self.moving_epsilon),
            "phase": torch.tensor(int(ep.phase[t])),
        }

    def summary(self):
        return {
            "episodes": len(self.episodes),
            "samples": len(self),
            "approaching": int((self.phase == 0).sum()),
            "contact": int((self.phase == 1).sum()),
        }


class BalancedContactBatchSampler(Sampler):
    """Exact phase balance; grouped random draws amortize chunk decoding."""

    def __init__(self, dataset: VLMGripperDataset, batch_size: int, *, seed=42, max_batches=None, chunks_per_phase=4):
        if batch_size < 2 or batch_size % 2 or chunks_per_phase < 1:
            raise ValueError("Need an even batch_size >= 2 and positive chunks_per_phase")
        self.pools = [[np.array(values) for (p, _), values in dataset.groups.items() if p == phase] for phase in (0, 1)]
        if any(not pool for pool in self.pools):
            raise ValueError("Training needs both approaching and contact sample pools")
        self.weights = [np.array([len(group) for group in pool], dtype=float) for pool in self.pools]
        self.weights = [weights / weights.sum() for weights in self.weights]
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        self.chunks_per_phase = min(chunks_per_phase, batch_size // 2)
        self.num_batches = math.ceil(len(dataset) / batch_size)
        if max_batches is not None:
            self.num_batches = min(self.num_batches, max_batches)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        sizes = [len(part) for part in np.array_split(np.arange(self.batch_size // 2), self.chunks_per_phase)]
        for _ in range(self.num_batches):
            values = []
            for phase in (0, 1):
                for size in sizes:
                    group = self.pools[phase][rng.choice(len(self.pools[phase]), p=self.weights[phase])]
                    values.extend(rng.choice(group, size=size, replace=True).tolist())
            rng.shuffle(values)
            yield values
