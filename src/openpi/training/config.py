"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from re import S
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION
from openpi.daimon_action_layout import DAIMON_TACTILE_RTC_LAYOUT_VERSION
import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
from openpi.models_pytorch.ftp1_model_config import FTP1_ACTION_HORIZON
from openpi.models_pytorch.ftp1_model_config import FTP1_RESERVED_ACTION_DIM
from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_ARM_ACTION_REP_DIM
from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_HAND_NUM_TACTILE_AREAS
from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Normalization type: 'quantile', 'zscore'
    norm_type: str = "quantile"

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # Path to the data filter file for DROID dataset
    filter_dict_path: str | None = None


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05 | _model.ModelType.FTP1:
                # assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            norm_type="quantile" if model_config.model_type != ModelType.PI0 else "zscore",
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "image": {"cam_high": "observation.image.top"},
                        "state": "observation.state",
                        "actions": "actions",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.
    # Path to the filter dictionary file.
    filter_dict_path: str | None = "gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            filter_dict_path=self.filter_dict_path,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # If true and pytorch_weight_path is set, also load the optimizer state from the same
    # checkpoint directory. global_step is NOT restored (scheduler resets from step 0).
    # This gives mode "load weights + optimizer, but fresh scheduler".
    load_optimizer_from_weight_path: bool = False

    # If true, use partial (name+shape matching) loading for model weights from pytorch_weight_path.
    # Only keys whose names AND shapes match between checkpoint and current model are loaded;
    # mismatched or missing keys are silently skipped. Default off (normal strict=False loading).
    allow_partial_load: bool = False

    # Allow a stale Daimon action-layout checkpoint to be used only as an initialization
    # source. In this mode model tensors are restored by exact name+shape matches, while
    # new or shape-incompatible tensors keep the current model's initialization. This is
    # never applied to resume checkpoints or normalization statistics.
    allow_daimon_layout_migration: bool = False

    # If true, parameters restored from pytorch_weight_path use reduced LR during warmup only.
    # After warmup, all parameter groups use the same LR schedule.
    reduce_loaded_params_lr_warmup_only: bool = False

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    # Whether to enable torch.compile for model optimization (PyTorch 2.0+).
    # This can improve training speed but may have compatibility issues with some models.
    use_torch_compile: bool = False

    # Whether to enable gradient checkpointing in PyTorch training loops (if supported by the model).
    # This trades extra compute for lower memory usage. Can be toggled per experiment via CLI.
    gradient_checkpointing_enable: bool = True

    # If true for FTP1 PyTorch training, freeze the PaliGemma VLM branch and train only
    # the action/tactile side and small adaptation heads.
    freeze_vlm_branch: bool = False

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of workers to use for the validation data loader. If None, defaults to num_workers.
    # (Useful when val is I/O heavy and you want different parallelism than training.)
    val_num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # Step interval for pure-domain train grad-norm probes (for wandb TrainDomainGradNorm/*).
    # <= 0 disables the probe.
    domain_grad_probe_interval: int = 0
    # How often (in steps) to validate the model.
    val_interval: int = 1000
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If true, will use the validation dataset for training.
    use_val_dataset: bool = False
    val_ratio: float = 0.01
    # If true, will create a train/val split from the dataset. It's used only when compute norm stats.
    create_train_val_split: bool = False

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")
        if self.domain_grad_probe_interval < 0:
            raise ValueError("domain_grad_probe_interval must be >= 0.")
        if self.val_num_workers is None:
            object.__setattr__(self, "val_num_workers", self.num_workers)


@dataclasses.dataclass(frozen=True)
class TransformMultiZarrTransDataConfig(DataConfigFactory):
    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # Prepare data for policy training
        # For Zarr dataset, the data transforms & normalization are conducted inside the dataset.
        data_transforms = _transforms.Group(
            inputs=[],
            outputs=[],
        )
        # Model transforms include things like tokenizing the prompt and action targets
        model_transforms = ModelTransformFactory()(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            assets_dirs=assets_dirs,
        )

    def create_base_config(self, assets_dirs: pathlib.Path) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or MultiZarrDataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            assets_dirs=assets_dirs,
        )


@dataclasses.dataclass(frozen=True)
class MultiZarrDataConfig(DataConfig):
    # See the note in FTP1TrainConfig for the definition of the input & output.

    assets_dirs: pathlib.Path = tyro.MISSING
    dataset_config_path: str = ""  # Path to dataset_config.json file

    single_arm_action_rep_dim: int = FTP1_SINGLE_ARM_ACTION_REP_DIM  #  defined in ftp1_model_config.py
    single_hand_num_tactile_areas: int = FTP1_SINGLE_HAND_NUM_TACTILE_AREAS  #  defined in ftp1_model_config.py
    reserved_action_dim: int = FTP1_RESERVED_ACTION_DIM  #  defined in ftp1_model_config.py
    state_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    image_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    tactile_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    disable_history: bool = True
    action_down_sample_steps: int = tyro.MISSING
    proprioception_pose_rep: str = "relative"  # 'abs' or 'relative'
    action_pose_rep: str = "relative"  # 'abs' or 'relative'
    proprioception_joint_rep: str = "abs"  # 'abs' or 'relative'
    action_joint_rep: str = "mix"  # 'abs', 'relative', or 'mix'
    use_domain_condition: bool = False  # if 'True', will add domain condition in the instruction prompt.
    independent_norm_mode: str = "all"  # 'none', 'joint' or 'all'
    norm_time_dim: bool = False
    norm_type: str = "quantile"  # 'quantile', 'zscore'
    norm_sample_ratio: float = 1.0
    norm_batch_size: int = 32
    norm_num_workers: int = 16
    # Image-type tactile channel-stat sampling budgets used when computing normalization stats.
    norm_image_tactile_mode: Literal["channel_wise", "image_norm"] = "channel_wise"
    norm_image_channel_pool_max_size: int = 2_000_000
    norm_image_channel_batch_samples: int = 0
    contact_detection_threshold_k: float = 3.0
    non_tactile_dropout_ratio: float = 0.0
    reuse_norm_repo_id: str = ""

    use_val_dataset: bool = True
    val_ratio: float = 0.01
    create_train_val_split: bool = False
    bind_train_val_split_to_dataset_config: bool = False
    seed: int = 42


@dataclasses.dataclass(frozen=True)
class DaimonLeRobotDataConfig(DataConfig):
    tactile_rtc: bool = False
    rtc_max_delay: int = 3
    rtc_hold_gripper_prefix: bool = False
    assets_dirs: pathlib.Path = tyro.MISSING
    data_dir: str = "/home/iflytek/work/tactile_lerobot/lerobot_dataset"
    lerobot_data_dir: str = "/home/iflytek/work/tactile_lerobot/lerobot_dataset"
    data_dirs: list[str] = dataclasses.field(default_factory=list)
    prompt: str = ""
    image_size: int = 224
    tactile_history_frames: int = 6
    tactile_modality: str = "defm"
    tactile_sensor_name: str = "daimon"
    max_episode_cache_size: int = 2
    daimon_video_backend: Literal["episode_cache", "opencv", "lerobot"] = "episode_cache"
    lerobot_video_tolerance_s: float = 0.02
    lerobot_video_backend: str = ""
    use_episode_batch_sampler: bool = False

    single_arm_action_rep_dim: int = FTP1_SINGLE_ARM_ACTION_REP_DIM
    single_hand_num_tactile_areas: int = FTP1_SINGLE_HAND_NUM_TACTILE_AREAS
    reserved_action_dim: int = FTP1_RESERVED_ACTION_DIM
    state_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    image_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    tactile_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    disable_history: bool = True
    action_down_sample_steps: int = 1
    proprioception_pose_rep: str = "relative"
    action_pose_rep: str = "relative"
    proprioception_joint_rep: str = "abs"
    action_joint_rep: str = "relative"
    use_domain_condition: bool = False
    independent_norm_mode: str = "all"
    norm_time_dim: bool = False
    norm_type: str = "zscore"
    norm_sample_ratio: float = 1.0
    norm_batch_size: int = 32
    norm_num_workers: int = 16
    norm_image_tactile_mode: Literal["channel_wise", "image_norm"] = "image_norm"
    norm_image_channel_pool_max_size: int = 2_000_000
    norm_image_channel_batch_samples: int = 0
    contact_detection_threshold_k: float = 3.0
    non_tactile_dropout_ratio: float = 0.0
    reuse_norm_repo_id: str = ""

    use_val_dataset: bool = True
    val_ratio: float = 0.01
    create_train_val_split: bool = True
    bind_train_val_split_to_dataset_config: bool = False
    seed: int = 42


@dataclasses.dataclass(frozen=True)
class TransformDaimonLeRobotDataConfig(DataConfigFactory):
    data_dir: str = "/home/iflytek/work/tactile_lerobot/lerobot_dataset"
    lerobot_data_dir: str = "/home/iflytek/work/tactile_lerobot/lerobot_dataset"
    data_dirs: list[str] = dataclasses.field(default_factory=list)
    prompt: str = ""
    image_size: int = 224
    tactile_history_frames: int = 6
    tactile_modality: str = "defm"
    tactile_sensor_name: str = "daimon"
    max_episode_cache_size: int = 2
    daimon_video_backend: Literal["episode_cache", "opencv", "lerobot"] = "episode_cache"
    lerobot_video_tolerance_s: float = 0.02
    lerobot_video_backend: str = ""
    use_episode_batch_sampler: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(inputs=[], outputs=[])
        model_transforms = ModelTransformFactory()(model_config)
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DaimonLeRobotDataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            assets_dirs=assets_dirs,
            data_dir=self.data_dir,
            lerobot_data_dir=self.lerobot_data_dir,
            data_dirs=self.data_dirs,
            prompt=self.prompt,
            image_size=self.image_size,
            tactile_history_frames=self.tactile_history_frames,
            tactile_modality=self.tactile_modality,
            tactile_sensor_name=self.tactile_sensor_name,
            max_episode_cache_size=self.max_episode_cache_size,
            daimon_video_backend=self.daimon_video_backend,
            lerobot_video_tolerance_s=self.lerobot_video_tolerance_s,
            lerobot_video_backend=self.lerobot_video_backend,
            use_episode_batch_sampler=self.use_episode_batch_sampler,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class FTP1TrainConfig(TrainConfig):
    repo_id: str = tyro.MISSING
    log_interval: int = 500
    val_interval: int = 50000

    # Path to dataset_config.json file that contains dataset paths and sample ratios
    dataset_config_path: str = ""
    data_dir: str = ""
    lerobot_data_dir: str = ""
    data_dirs: list[str] = dataclasses.field(default_factory=list)
    prompt: str = ""
    image_size: int = 224
    tactile_history_frames: int = 6
    rtc_max_delay: int = 3
    rtc_hold_gripper_prefix: bool = False
    tactile_modality: str = "defm"
    tactile_sensor_name: str = "daimon"
    max_episode_cache_size: int = 2
    daimon_video_backend: Literal["episode_cache", "opencv", "lerobot"] = "episode_cache"
    lerobot_video_tolerance_s: float = 0.02
    lerobot_video_backend: str = ""
    use_episode_batch_sampler: bool = False
    check_norm_params_snapshot: bool = True

    # ============================ INPUT & OUTPUT DEFINITION ============================
    # action/state definintion: left-arm-dim + right-arm-dim + head-dim
    # left-arm-dim  = 9dof-wrist-dim + hand-dim  (self.single_arm_action_rep_dim)
    # right-arm-dim = 9dof-wrist-dim + hand-dim  (self.single_arm_action_rep_dim)
    # 9dof-head-dim = 9dof-wrist-dim             (9_dim)
    # total-dim = 2 * self.single_arm_action_rep_dim + 9
    single_arm_action_rep_dim: int = FTP1_SINGLE_ARM_ACTION_REP_DIM  # defined in ftp1_model_config.py
    single_hand_num_tactile_areas: int = FTP1_SINGLE_HAND_NUM_TACTILE_AREAS  # defined in ftp1_model_config.py
    reserved_action_dim: int = FTP1_RESERVED_ACTION_DIM  # defined in ftp1_model_config.py
    state_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    image_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    tactile_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    disable_history: bool = True
    action_down_sample_steps: int = tyro.MISSING
    # 1. we define proprioception_pose in relative action-space because the absolute space is not unified due to coordinate & camera-parameters definition.
    # 2. when disable_history=True, all history lists must stay empty and the data path is restricted to current-frame inputs.
    # 3. we define action_pose in relative action-space since this is how human works. It also unified the pose definition for different embodiments.
    # 4. we define priprioception_joint in absolute action-space since this is how human proprioception works.
    # 5. we define action_joint in relative action-space since this is how human finger-action works.
    proprioception_pose_rep: str = "relative"  # 'abs' or 'relative'
    action_pose_rep: str = "relative"  # 'abs' or 'relative'
    proprioception_joint_rep: str = "abs"  # 'abs' or 'relative'
    action_joint_rep: str = "relative"  # 'abs', 'relative', or 'mix'
    use_domain_condition: bool = False  # if 'True', will add domain condition in the instruction prompt.
    # ============================ Normalization Settings ============================
    independent_norm_mode: str = "all"  # 'none', 'joint' or 'all'
    # independent_norm_mode:
    # 1. none: only do independent normalization for tactile.
    # 2. joint: do independent normalization for tactile & hand joints.
    # 3. all: do independent normalization for tactile & hand joints & wrist pose.
    norm_time_dim: bool = False
    norm_type: str = "quantile"  # 'quantile', 'zscore'
    norm_sample_ratio: float = 1.0
    norm_batch_size: int = 32
    norm_num_workers: int = 16
    # Image-type tactile channel-stat sampling budgets used when computing normalization stats.
    norm_image_tactile_mode: Literal["channel_wise", "image_norm"] = "channel_wise"
    norm_image_channel_pool_max_size: int = 2_000_000
    norm_image_channel_batch_samples: int = 0
    contact_detection_threshold_k: float = 3.0
    skip_contact_detection: bool = True
    reuse_norm_repo_id: str = ""

    # =========================== Training Dropout Settings ===========================
    non_tactile_dropout_ratio: float = 0.0
    # =========================== Validation Settings ===========================
    use_val_dataset: bool = True
    val_ratio: float = 0.01

    # =========================== Data Statistics Settings ===========================
    data_sample_ratio: float = 1.0  # Ratio of validation samples to collect for data statistics (0.0-1.0)
    norm_commit: str = ""  # Optional commit identifier for file naming (e.g., "v1", "exp1"). If not empty, files will be named as {norm_type}_{norm_commit}_{field_name}
    create_train_val_split: bool = False
    bind_train_val_split_to_dataset_config: bool = False
    seed: int = 42

    # the data config, defined in __post_init__
    data: DataConfigFactory = dataclasses.field(init=False)

    # If true, set the `decay_step` to the number of training steps.
    lr_decay_till_end: bool = True

    def _build_data_factory(self) -> DataConfigFactory:
        """(Re)build the DataConfigFactory from the current FTP1TrainConfig fields.

        Note: `data` is derived from other fields (e.g. `dataset_config_path`). Some CLI
        override paths update those fields without re-running `__post_init__`, so we
        also rebuild `data` in `finalize_config()`.
        """
        direct_data_dir = self.data_dir or self.lerobot_data_dir
        has_direct_lerobot = bool(self.data_dirs or direct_data_dir)
        # The global config registry is constructed before CLI overrides are
        # applied, so repo_id is still tyro.MISSING on this first call. Do not
        # leak that sentinel into the derived data config: Tyro would expose a
        # duplicate required --data.repo-id even though the outer --repo-id is
        # the source of truth. finalize_config() rebuilds this factory after
        # parsing and propagates the real repo id.
        common_kwargs = dict(
            repo_id="fake" if self.repo_id is tyro.MISSING else self.repo_id,
            base_config=(
                DaimonLeRobotDataConfig(
                    tactile_rtc=bool(getattr(self.model, "tactile_rtc", False)),
                    rtc_max_delay=self.rtc_max_delay,
                    rtc_hold_gripper_prefix=self.rtc_hold_gripper_prefix,
                    data_dir=direct_data_dir,
                    lerobot_data_dir=direct_data_dir,
                    data_dirs=self.data_dirs,
                    prompt=self.prompt,
                    image_size=self.image_size,
                    tactile_history_frames=self.tactile_history_frames,
                    tactile_modality=self.tactile_modality,
                    tactile_sensor_name=self.tactile_sensor_name,
                    max_episode_cache_size=self.max_episode_cache_size,
                    daimon_video_backend=self.daimon_video_backend,
                    lerobot_video_tolerance_s=self.lerobot_video_tolerance_s,
                    lerobot_video_backend=self.lerobot_video_backend,
                    use_episode_batch_sampler=self.use_episode_batch_sampler,
                    single_arm_action_rep_dim=self.single_arm_action_rep_dim,
                    single_hand_num_tactile_areas=self.single_hand_num_tactile_areas,
                    reserved_action_dim=self.reserved_action_dim,
                    state_down_sample_steps=self.state_down_sample_steps,
                    image_down_sample_steps=self.image_down_sample_steps,
                    tactile_down_sample_steps=self.tactile_down_sample_steps,
                    disable_history=self.disable_history,
                    action_down_sample_steps=self.action_down_sample_steps,
                    proprioception_pose_rep=self.proprioception_pose_rep,
                    action_pose_rep=self.action_pose_rep,
                    proprioception_joint_rep=self.proprioception_joint_rep,
                    action_joint_rep=self.action_joint_rep,
                    use_domain_condition=self.use_domain_condition,
                    independent_norm_mode=self.independent_norm_mode,
                    norm_time_dim=self.norm_time_dim,
                    norm_type=self.norm_type,
                    norm_sample_ratio=self.norm_sample_ratio,
                    norm_batch_size=self.norm_batch_size,
                    norm_num_workers=self.norm_num_workers,
                    norm_image_tactile_mode=self.norm_image_tactile_mode,
                    norm_image_channel_pool_max_size=self.norm_image_channel_pool_max_size,
                    norm_image_channel_batch_samples=self.norm_image_channel_batch_samples,
                    contact_detection_threshold_k=self.contact_detection_threshold_k,
                    reuse_norm_repo_id=self.reuse_norm_repo_id,
                    non_tactile_dropout_ratio=self.non_tactile_dropout_ratio,
                    use_val_dataset=self.use_val_dataset,
                    val_ratio=self.val_ratio,
                    create_train_val_split=self.create_train_val_split,
                    bind_train_val_split_to_dataset_config=self.bind_train_val_split_to_dataset_config,
                    seed=self.seed,
                )
                if has_direct_lerobot
                else MultiZarrDataConfig(
                dataset_config_path=self.dataset_config_path,
                single_arm_action_rep_dim=self.single_arm_action_rep_dim,
                single_hand_num_tactile_areas=self.single_hand_num_tactile_areas,
                reserved_action_dim=self.reserved_action_dim,
                state_down_sample_steps=self.state_down_sample_steps,
                image_down_sample_steps=self.image_down_sample_steps,
                tactile_down_sample_steps=self.tactile_down_sample_steps,
                disable_history=self.disable_history,
                action_down_sample_steps=self.action_down_sample_steps,
                proprioception_pose_rep=self.proprioception_pose_rep,
                action_pose_rep=self.action_pose_rep,
                proprioception_joint_rep=self.proprioception_joint_rep,
                action_joint_rep=self.action_joint_rep,
                use_domain_condition=self.use_domain_condition,
                independent_norm_mode=self.independent_norm_mode,
                norm_time_dim=self.norm_time_dim,
                norm_type=self.norm_type,
                norm_sample_ratio=self.norm_sample_ratio,
                norm_batch_size=self.norm_batch_size,
                norm_num_workers=self.norm_num_workers,
                norm_image_tactile_mode=self.norm_image_tactile_mode,
                norm_image_channel_pool_max_size=self.norm_image_channel_pool_max_size,
                norm_image_channel_batch_samples=self.norm_image_channel_batch_samples,
                contact_detection_threshold_k=self.contact_detection_threshold_k,
                reuse_norm_repo_id=self.reuse_norm_repo_id,
                non_tactile_dropout_ratio=self.non_tactile_dropout_ratio,
                use_val_dataset=self.use_val_dataset,
                val_ratio=self.val_ratio,
                create_train_val_split=self.create_train_val_split,
                bind_train_val_split_to_dataset_config=self.bind_train_val_split_to_dataset_config,
                seed=self.seed,
                )
            ),
        )
        if has_direct_lerobot:
            return TransformDaimonLeRobotDataConfig(
                **common_kwargs,
                data_dir=direct_data_dir,
                lerobot_data_dir=direct_data_dir,
                data_dirs=self.data_dirs,
                prompt=self.prompt,
                image_size=self.image_size,
                tactile_history_frames=self.tactile_history_frames,
                tactile_modality=self.tactile_modality,
                tactile_sensor_name=self.tactile_sensor_name,
                max_episode_cache_size=self.max_episode_cache_size,
                daimon_video_backend=self.daimon_video_backend,
                lerobot_video_tolerance_s=self.lerobot_video_tolerance_s,
                lerobot_video_backend=self.lerobot_video_backend,
                use_episode_batch_sampler=self.use_episode_batch_sampler,
            )
        return TransformMultiZarrTransDataConfig(
            **common_kwargs,
        )

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "data", self._build_data_factory())
        if self.lr_decay_till_end:
            assert isinstance(self.lr_schedule, _optimizer.CosineDecaySchedule), (
                "Only CosineDecaySchedule is supported for lr_decay_till_end"
            )
            object.__setattr__(
                self, "lr_schedule", dataclasses.replace(self.lr_schedule, decay_steps=self.num_train_steps)
            )
        model_updates = {}
        calculated_action_dim = 2 * self.single_arm_action_rep_dim + 9 + self.reserved_action_dim
        if self.model.action_dim != calculated_action_dim:
            model_updates["action_dim"] = calculated_action_dim
        if isinstance(self.model, FTP1ModelConfig) and self.model.disable_history != self.disable_history:
            model_updates["disable_history"] = self.disable_history
        if (
            isinstance(self.model, FTP1ModelConfig)
            and self.model.tactile_history_frames != self.tactile_history_frames
        ):
            model_updates["tactile_history_frames"] = self.tactile_history_frames
        if model_updates:
            object.__setattr__(self, "model", dataclasses.replace(self.model, **model_updates))
        self.model.set_single_hand_num_tactile_areas(self.single_hand_num_tactile_areas)

    def _validate_removed_training_modes(self) -> None:
        """Reject legacy FTP1 training-mode fields removed from the master stack.

        The March 2026 expert-only cleanup removed several FTP1-specific training toggles.
        Current CLI paths no longer expose them, but older programmatic config construction may
        still inject them onto the dataclass instance. Catch those cases with a helpful error.
        """
        removed_fields = {
            "tactile_mae_mask_ratio": "tactile MAE pretraining is no longer supported on `master`.",
            "train_vlm_branch": "partial branch-freeze training is no longer supported on `master`.",
            "train_action_branch": "partial branch-freeze training is no longer supported on `master`.",
            "train_tactile_branch": "partial branch-freeze training is no longer supported on `master`.",
        }
        legacy_fields = {name: getattr(self, name) for name in removed_fields if name in vars(self)}
        if not legacy_fields:
            return

        details = ", ".join(f"{name}={value!r}" for name, value in sorted(legacy_fields.items()))
        guidance = " ".join(removed_fields[name] for name in sorted(legacy_fields))
        raise ValueError(
            "Legacy FTP1 training-mode fields are no longer supported by the expert-only `master` stack: "
            f"{details}. {guidance}"
        )

    def finalize_config(self):
        """Finalize the config after command line arguments are applied.
        This sets all computed/derived values that depend on command line arguments.
        """
        self._validate_removed_training_modes()
        # Rebuild derived data factory after CLI overrides (e.g. dataset_config_path).
        object.__setattr__(self, "data", self._build_data_factory())

        # Prepare model updates
        model_updates = {}
        calculated_action_dim = 2 * self.single_arm_action_rep_dim + 9 + self.reserved_action_dim
        if self.model.action_dim != calculated_action_dim:
            model_updates["action_dim"] = calculated_action_dim
        if isinstance(self.model, FTP1ModelConfig) and self.model.disable_history != self.disable_history:
            model_updates["disable_history"] = self.disable_history
        if (
            isinstance(self.model, FTP1ModelConfig)
            and self.model.tactile_history_frames != self.tactile_history_frames
        ):
            model_updates["tactile_history_frames"] = self.tactile_history_frames
        # Set assets_dir from assets_base_dir if not already set
        if isinstance(self.model, FTP1ModelConfig) and self.model.assets_dir is None:
            model_updates["assets_dir"] = self.assets_base_dir
        # Apply model updates
        if model_updates:
            new_model = dataclasses.replace(self.model, **model_updates)
            object.__setattr__(self, "model", new_model)
        # Call finalize_config on model config if it has one
        if isinstance(self.model, FTP1ModelConfig):
            self.model.finalize_config(assets_dir=self.assets_base_dir)


# Keys that must match between norm compute and training (stored in norm folder as norm_params_snapshot.json).
NORM_PARAMS_SNAPSHOT_KEYS = (
    "repo_id",
    "dataset_config_path",
    "data_dir",
    "lerobot_data_dir",
    "data_dirs",
    "image_size",
    "tactile_history_frames",
    "tactile_modality",
    "tactile_sensor_name",
    "action_horizon",
    "single_arm_action_rep_dim",
    "reserved_action_dim",
    "action_down_sample_steps",
    "state_down_sample_steps",
    "image_down_sample_steps",
    "tactile_down_sample_steps",
    "disable_history",
    "proprioception_pose_rep",
    "action_pose_rep",
    "proprioception_joint_rep",
    "action_joint_rep",
    "daimon_action_layout_version",
    "norm_type",
    "independent_norm_mode",
    "norm_time_dim",
    "norm_image_tactile_mode",
    "norm_image_channel_pool_max_size",
    "norm_image_channel_batch_samples",
    "contact_detection_threshold_k",
)


def get_norm_params_snapshot(config: "TrainConfig") -> dict | None:
    """Build a JSON-serializable dict of params that must match between compute_norm_stats and training.

    Used to save in norm folder (compute_norm_stats) and to validate at train start (zarr_train_ftp1_pytorch).
    Returns None for non-FTP1 configs.
    """
    if not isinstance(config, FTP1TrainConfig):
        return None
    out = {}
    for key in NORM_PARAMS_SNAPSHOT_KEYS:
        if not hasattr(config, key):
            if key == "action_horizon" and hasattr(config, "model"):
                val = config.model.action_horizon
            elif key == "daimon_action_layout_version":
                val = (
                    DAIMON_TACTILE_RTC_LAYOUT_VERSION
                    if getattr(config.model, "tactile_rtc", False)
                    else DAIMON_ACTION_LAYOUT_VERSION
                )
            else:
                continue
        else:
            val = getattr(config, key)
        if key == "data_dir" and not val and getattr(config, "data_dirs", []):
            val = config.data_dirs[0]
        if key == "lerobot_data_dir" and not val:
            val = getattr(config, "data_dir", "") or (getattr(config, "data_dirs", []) or [""])[0]
        if isinstance(val, pathlib.Path):
            val = str(val)
        out[key] = val
    return out


def check_norm_params_snapshot_matches(
    saved: dict, current: dict, *, ignored_keys: set[str] | None = None
) -> list[str]:
    """Compare saved vs current norm params; return list of diff messages. Empty if match."""
    # Ignore the removed legacy Daimon loss-only key when comparing snapshots.
    ignored_keys = (ignored_keys or set()) | {"force_action_loss_weight"}
    legacy_optional_keys = {
        "single_arm_action_rep_dim",
        "reserved_action_dim",
    }
    diffs = []
    keys = set(saved.keys()) | set(current.keys())
    for k in sorted(keys):
        if k in ignored_keys:
            continue
        s = saved.get(k)
        c = current.get(k)
        if k in legacy_optional_keys and s is None:
            continue
        if s != c:
            diffs.append(f"  {k}: saved={s!r} vs current={c!r}")
    return diffs


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    # ================================ FTP1 Config ================================
    FTP1TrainConfig(
        name="ftp1",
        model=FTP1ModelConfig(action_horizon=FTP1_ACTION_HORIZON),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
    ),
    # ==============================================================================
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instuctions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "image": {
                                "cam_high": "observation.image.cam_high",
                                "cam_left_wrist": "observation.image.cam_left_wrist",
                                "cam_right_wrist": "observation.image.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "actions",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "image": {
                                "cam_high": "observation.image.cam_high",
                                "cam_left_wrist": "observation.image.cam_left_wrist",
                                "cam_right_wrist": "observation.image.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "actions",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
    #
    # RoboArena configs.
    #
    *roboarena_config.get_roboarena_configs(),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
