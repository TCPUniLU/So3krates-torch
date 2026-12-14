import logging
import os
from typing import Union, Optional

import torch
import torch.nn as nn
from so3krates_torch.modules.models import (
    SO3LR,
    MultiHeadSO3LR,
    num_heads_in_state_dict,
)
from so3krates_torch.tools.finetune import fuse_lora_weights, setup_finetuning
from so3krates_torch.tools.multihead_utils import (
    select_theory_level,
    to_multihead_model,
)
from so3krates_torch.tools.utils import AtomicNumberTable

DTYPE_MAP = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def create_model(config: dict, device: torch.device) -> SO3LR:
    """Create and initialize the SO3LR model."""
    arch_config = config["ARCHITECTURE"]

    # Validate long-range configuration
    r_max_lr = arch_config.get("r_max_lr", None)
    electrostatic_bool = arch_config.get("electrostatic_energy_bool", True)
    dispersion_bool = arch_config.get("dispersion_energy_bool", True)

    use_pme = arch_config.get("use_pme", False)
    electrostatics_needs_lr = electrostatic_bool and not use_pme
    dispersion_needs_lr = dispersion_bool
    if (electrostatics_needs_lr or dispersion_needs_lr) and r_max_lr is None:
        raise ValueError(
            "Long-range cutoff 'r_max_lr' must be specified when "
            "electrostatic_energy_bool or dispersion_energy_bool "
            "is True (and the corresponding PME flag is False). "
            f"Current: r_max_lr={r_max_lr}, "
            f"electrostatic_energy_bool={electrostatic_bool}, "
            f"use_pme={use_pme}, "
            f"dispersion_energy_bool={dispersion_bool}"
        )

    if r_max_lr is not None and not electrostatic_bool and not dispersion_bool:
        logging.warning(
            f"Long-range cutoff r_max_lr={r_max_lr} is set but both "
            "electrostatic_energy_bool and dispersion_energy_bool are False. "
            "Long-range neighbor lists will be computed but not used."
        )

    # Map YAML parameters to model parameters
    model_params = {
        # Base So3krates parameters
        "r_max": arch_config.get("r_max", 4.5),  # cutoff -> r_max
        "num_radial_basis_fn": arch_config.get("num_radial_basis_fn", 32),
        "degrees": arch_config["degrees"],
        "num_features": arch_config.get("num_features", 128),
        "num_heads": arch_config.get("num_heads", 4),
        "num_layers": arch_config.get("num_layers", 3),
        "num_elements": 118,  # Default for periodic table
        "energy_regression_dim": arch_config.get("energy_regression_dim", 128),
        "message_normalization": arch_config.get(
            "message_normalization", "avg_num_neighbors"
        ),
        # Not part of a state dict: a model warm-started from
        # pretrained_weights gets it only from here (training from scratch
        # overwrites it with the training data's value).
        "avg_num_neighbors": arch_config.get("avg_num_neighbors", None),
        "radial_basis_fn": arch_config.get("radial_basis_fn", "bernstein"),
        "energy_learn_atomic_type_shifts": arch_config.get(
            "energy_learn_atomic_type_shifts", False
        ),
        "energy_learn_atomic_type_scales": arch_config.get(
            "energy_learn_atomic_type_scales", False
        ),
        "layer_normalization_1": arch_config.get(
            "layer_normalization_1", False
        ),
        "layer_normalization_2": arch_config.get(
            "layer_normalization_2", False
        ),
        "use_rms_norm": arch_config.get("use_rms_norm", False),
        "residual_mlp_1": arch_config.get("residual_mlp_1", False),
        "residual_mlp_2": arch_config.get("residual_mlp_2", False),
        "use_charge_embed": arch_config.get("use_charge_embed", False),
        "use_spin_embed": arch_config.get("use_spin_embed", False),
        "qk_non_linearity": arch_config.get("qk_non_linearity", "identity"),
        "qk_norm": arch_config.get("qk_norm", False),
        "use_residual_scalars": arch_config.get("use_residual_scalars", False),
        "final_layer_bias": arch_config.get("final_layer_bias", True),
        "cutoff_fn": arch_config.get("cutoff_fn", "cosine"),
        "activation_fn": arch_config.get("activation_fn", "silu"),
        "energy_activation_fn": arch_config.get(
            "energy_activation_fn", "silu"
        ),
        "seed": config["GENERAL"].get("seed", 100),
        "device": device,
        "dtype": config["GENERAL"].get("default_dtype", "float32"),
        "layers_behave_like_identity_fn_at_init": arch_config.get(
            "layers_behave_like_identity_fn_at_init", False
        ),
        "output_is_zero_at_init": arch_config.get(
            "output_is_zero_at_init", False
        ),
        "input_convention": arch_config.get("input_convention", "positions"),
        # SO3LR specific parameters
        "zbl_repulsion_bool": arch_config.get("zbl_repulsion_bool", True),
        "electrostatic_energy_bool": arch_config.get(
            "electrostatic_energy_bool", True
        ),
        "electrostatic_energy_scale": arch_config.get(
            "electrostatic_energy_scale", 4.0
        ),
        "dispersion_energy_bool": arch_config.get(
            "dispersion_energy_bool", True
        ),
        "dispersion_energy_scale": arch_config.get(
            "dispersion_energy_scale", 1.2
        ),
        "dispersion_energy_cutoff_lr_damping": arch_config.get(
            "dispersion_energy_cutoff_lr_damping", None
        ),
        "r_max_lr": arch_config.get("r_max_lr", None),
        "use_pme": arch_config.get("use_pme", False),
        "pme_smearing": arch_config.get("pme_smearing", None),
        "pme_mesh_spacing": arch_config.get("pme_mesh_spacing", None),
        "use_pme_dispersion": arch_config.get("use_pme_dispersion", False),
        "pme_dispersion_smearing": arch_config.get(
            "pme_dispersion_smearing", None
        ),
        "pme_dispersion_mesh_spacing": arch_config.get(
            "pme_dispersion_mesh_spacing", None
        ),
        "pme_mesh_rule": arch_config.get("pme_mesh_rule", "jax"),
        "legacy_dispersion_bool": arch_config.get(
            "legacy_dispersion_bool", True
        ),
        "neighborlist_format_lr": arch_config.get(
            "neighborlist_format_lr", "sparse"
        ),
        "nhl_repulsion_bool": arch_config.get("nhl_repulsion_bool", False),
        "c6_ratios_bool": arch_config.get("c6_ratios_bool", False),
        "use_simple_hirshfeld": arch_config.get("use_simple_hirshfeld", False),
        "num_theory_levels": arch_config.get("num_theory_levels", 1),
    }

    if arch_config.get("convert_to_multihead", False):
        model_params["num_output_heads"] = arch_config.get(
            "num_output_heads", None
        )
        logging.info(
            f"Creating Multi-Head SO3LR model with {model_params['num_output_heads']} heads"
        )
        model = MultiHeadSO3LR(**model_params)
    else:
        logging.info("Creating SO3LR model")
        model = SO3LR(**model_params)

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"The model has {total_params} parameters")
    return model


def load_pretrained_model_direct(
    pretrained_path: str, device: torch.device
) -> torch.nn.Module:
    """Load a complete pretrained model directly."""
    if not os.path.exists(pretrained_path):
        raise FileNotFoundError(
            f"Pretrained model not found: {pretrained_path}"
        )

    logging.info(f"Loading complete pretrained model from: {pretrained_path}")

    # A pickled model, or a <stem>.pt/.pth + <stem>_settings.yaml pair.
    from so3krates_torch.calculator.so3 import load_so3lr_model

    loaded_object = load_so3lr_model(pretrained_path, device=str(device))

    if isinstance(loaded_object, torch.nn.Module):
        # If it's a complete model object, return it directly
        model = loaded_object.to(device)

        # Verify it's the right type of model
        if not isinstance(model, SO3LR):
            logging.warning(
                f"Loaded model type: {type(model).__name__}, "
                f"expected SO3LR"
            )

        # Ensure model has required attributes for training
        required_attrs = ["r_max"]
        missing_attrs = [
            attr for attr in required_attrs if not hasattr(model, attr)
        ]
        if missing_attrs:
            raise AttributeError(
                f"Loaded model missing required attributes: "
                f"{missing_attrs}"
            )

        logging.info("Loaded complete model object")
        total_params = sum(p.numel() for p in model.parameters())
        logging.info(f"Loaded model has {total_params} parameters")

        # Log some key model attributes for debugging
        if hasattr(model, "r_max"):
            logging.info(f"Model r_max: {model.r_max}")
        if hasattr(model, "num_features"):
            logging.info(f"Model num_features: {model.num_features}")
        if hasattr(model, "num_layers"):
            logging.info(f"Model num_layers: {model.num_layers}")

        return model
    else:
        raise ValueError(
            f"Expected a complete model object, got: " f"{type(loaded_object)}"
        )


def read_pretrained_state_dict(
    pretrained_path: str, device: torch.device
) -> dict:
    """Read a state dict from a model object, checkpoint or state dict
    file."""
    if not os.path.exists(pretrained_path):
        raise FileNotFoundError(
            f"Pretrained model not found: {pretrained_path}"
        )

    logging.info(f"Loading pretrained weights from: {pretrained_path}")

    # Load the pretrained weights
    loaded_object = torch.load(pretrained_path, map_location=device)

    if isinstance(loaded_object, torch.nn.Module):
        # If it's a model object, extract the state dict
        state_dict = loaded_object.state_dict()
        logging.info("Loaded model object, extracting state dict")
    elif isinstance(loaded_object, dict):
        if "model" in loaded_object:
            # Checkpoint format
            state_dict = loaded_object["model"]
            logging.info("Loaded checkpoint format")
        else:
            # Direct state dict
            state_dict = loaded_object
            logging.info("Loaded state dict format")
    else:
        raise ValueError(
            f"Unsupported pretrained model format: " f"{type(loaded_object)}"
        )
    return state_dict


def load_pretrained_weights(
    model: torch.nn.Module,
    pretrained_path: str,
    device: torch.device,
    state_dict: Optional[dict] = None,
) -> None:
    """Load pretrained model weights into existing model."""
    if state_dict is None:
        state_dict = read_pretrained_state_dict(pretrained_path, device)
    # Load the state dict into our model
    missing_keys, unexpected_keys = model.load_state_dict(
        state_dict, strict=False
    )
    # Other keys may differ (e.g. PME buffers), but an energy head that
    # does not match would silently stay randomly initialised.
    head_keys = [
        k
        for k in list(missing_keys) + list(unexpected_keys)
        if k.startswith("atomic_energy_output_block.")
    ]
    if head_keys:
        raise RuntimeError(
            f"The energy head of {pretrained_path} does not match the model "
            f"built from ARCHITECTURE (missing or unexpected: {head_keys}). "
            "Check that ARCHITECTURE matches the weights (e.g. copy it from "
            "the weights' *_settings.yaml)."
        )

    if missing_keys:
        logging.warning(
            f"Missing {len(missing_keys)} keys when loading "
            f"pretrained weights"
        )
    if unexpected_keys:
        logging.warning(
            f"Unexpected {len(unexpected_keys)} keys when loading "
            f"pretrained weights"
        )

    logging.info("Successfully loaded pretrained weights")


def _warn_if_avg_num_neighbors_unset(config: dict) -> None:
    """pretrained_weights hold no average number of neighbours: without
    ARCHITECTURE.avg_num_neighbors the warm-started model uses 1.0 and does
    not reproduce the pretrained model."""
    arch = config["ARCHITECTURE"]
    if (
        arch.get("avg_num_neighbors") is None
        and arch.get("message_normalization", "avg_num_neighbors")
        == "avg_num_neighbors"
        and not config["TRAINING"].get("ft_update_avg_num_neighbors", False)
    ):
        logging.warning(
            "ARCHITECTURE.avg_num_neighbors is not set, and "
            "pretrained_weights do not contain it: the model uses 1.0 and "
            "does not reproduce the pretrained model. Copy "
            "avg_num_neighbors from the checkpoint's *_settings.yaml (or "
            "set TRAINING.ft_update_avg_num_neighbors: true to compute it "
            "from the training data)."
        )


def _setup_model_for_training(
    config: dict,
    device: torch.device,
) -> tuple:
    """Create or load the model and return (model, warm_start).

    Validates that model attributes match the config, overriding
    r_max_lr and dispersion_energy_cutoff_lr_damping if they differ
    (with a warning).
    """
    pretrained_weights = config["TRAINING"].get("pretrained_weights", None)
    pretrained_model = config["TRAINING"].get("pretrained_model", None)

    if pretrained_weights and pretrained_model:
        raise ValueError(
            "Cannot specify both 'pretrained_weights' and "
            "'pretrained_model' in config. "
            "Use 'pretrained_weights' for weights only or "
            "'pretrained_model' for complete model."
        )

    warm_start = False
    if pretrained_model:
        model = load_pretrained_model_direct(pretrained_model, device)
        logging.info("Using complete pretrained model.")
        warm_start = True
    else:
        build_config = config
        state_dict = None
        if pretrained_weights:
            state_dict = read_pretrained_state_dict(pretrained_weights, device)
            heads = num_heads_in_state_dict(state_dict)
            if heads is not None:
                # Multi-head weights (e.g. to continue training): build a
                # multi-head model with their head count.
                configured = config["ARCHITECTURE"].get("num_output_heads")
                if configured is not None and configured != heads:
                    raise ValueError(
                        f"pretrained_weights have {heads} energy heads, but "
                        f"ARCHITECTURE.num_output_heads is {configured}."
                    )
                if (
                    config["ARCHITECTURE"].get("convert_theory_level")
                    is not None
                ):
                    raise ValueError(
                        f"pretrained_weights are a multi-head model "
                        f"({heads} energy heads), which has no theory "
                        "levels; remove ARCHITECTURE.convert_theory_level."
                    )
                logging.info(
                    f"Multi-head weights ({heads} heads): continuing as a "
                    "multi-head model."
                )
                build_config = {
                    **config,
                    "ARCHITECTURE": {
                        **config["ARCHITECTURE"],
                        "convert_to_multihead": True,
                        "num_output_heads": heads,
                    },
                }
            elif config["ARCHITECTURE"].get("convert_to_multihead", False):
                # Single-head weights: load them into an SO3LR; it is
                # converted to multiple heads in prepare_model_for_training.
                build_config = {
                    **config,
                    "ARCHITECTURE": {
                        **config["ARCHITECTURE"],
                        "convert_to_multihead": False,
                    },
                }
        model = create_model(build_config, device)
        if pretrained_weights:
            load_pretrained_weights(
                model, pretrained_weights, device, state_dict=state_dict
            )
            warm_start = True
            _warn_if_avg_num_neighbors_unset(config)

    config_r_max = config["ARCHITECTURE"].get("r_max", 4.5)
    if model.r_max != config_r_max:
        raise ValueError(
            f"Model r_max ({model.r_max}) does not match config "
            f"r_max ({config_r_max})"
        )

    config_r_max_lr = config["ARCHITECTURE"].get("r_max_lr", None)
    if model.r_max_lr != config_r_max_lr:
        logging.warning(
            f"Model r_max_lr ({model.r_max_lr}) does not match "
            f"config r_max_lr ({config_r_max_lr}). "
            f"Overriding model.r_max_lr with config value."
        )
        model.r_max_lr = config_r_max_lr

    config_cutoff_lr_damping = config["ARCHITECTURE"].get(
        "dispersion_energy_cutoff_lr_damping", None
    )
    if (
        hasattr(model, "dispersion_energy_cutoff_lr_damping")
        and model.dispersion_energy_cutoff_lr_damping
        != config_cutoff_lr_damping
    ):
        logging.warning(
            f"Model dispersion_energy_cutoff_lr_damping "
            f"({model.dispersion_energy_cutoff_lr_damping}) does not "
            f"match config dispersion_energy_cutoff_lr_damping "
            f"({config_cutoff_lr_damping}). "
            f"Overriding model value with config value."
        )
        model.dispersion_energy_cutoff_lr_damping = config_cutoff_lr_damping

    return model, warm_start


def set_avg_num_neighbors_in_model(
    model: Union[SO3LR, MultiHeadSO3LR],
    avg_num_neighbors: float,
) -> None:
    logging.info(f"Average number of neighbors: {avg_num_neighbors:.2f}")
    model.avg_num_neighbors = avg_num_neighbors
    for layer in model.euclidean_transformers:
        layer.euclidean_attention_block.att_norm_inv = avg_num_neighbors
        layer.euclidean_attention_block.att_norm_ev = avg_num_neighbors


def set_atomic_energy_shifts_in_model(
    model: Union[SO3LR, MultiHeadSO3LR],
    atomic_energy_shifts: Union[dict, torch.tensor, nn.Parameter],
) -> None:
    model.atomic_energy_output_block.set_defined_energy_shifts(
        atomic_energy_shifts
    )


def process_config_atomic_energies(
    atomic_shifts_config: dict,
    default_shifts: Optional[torch.Tensor] = None,
):
    atomic_energy_shifts = {}
    # turn keys to str if they are int
    atomic_shifts_config = {str(k): v for k, v in atomic_shifts_config.items()}
    # Multi-theory-level models have one shift per element and level
    # (num_elements, num_theory_levels): a configured shift applies to
    # every level, the others keep their per-level default.
    num_levels = (
        default_shifts.shape[1]
        if default_shifts is not None and default_shifts.dim() == 2
        else None
    )
    for z in range(1, 119):
        if str(z) in atomic_shifts_config:
            value = float(atomic_shifts_config[str(z)])
            atomic_energy_shifts[z] = (
                value if num_levels is None else [value] * num_levels
            )
        elif default_shifts is not None:
            row = default_shifts[z - 1].detach()
            atomic_energy_shifts[z] = (
                float(row.item()) if num_levels is None else row.tolist()
            )
        else:
            atomic_energy_shifts[z] = 0.0
    return atomic_energy_shifts


def resolve_atomic_energy_shifts(
    config: dict,
    model: Union[SO3LR, MultiHeadSO3LR],
    warm_start: bool,
    average_atomic_energy_shifts: torch.Tensor,
) -> Union[dict, torch.Tensor]:
    atomic_shifts_config = config["ARCHITECTURE"].get(
        "atomic_energy_shifts", None
    )
    force_use_average_shifts = config["TRAINING"].get(
        "force_use_average_shifts", False
    )

    if warm_start:
        if atomic_shifts_config is not None and force_use_average_shifts:
            raise ValueError(
                "ARCHITECTURE.atomic_energy_shifts and "
                "TRAINING.force_use_average_shifts cannot both be set "
                "when fine-tuning from a pretrained model."
            )
        if atomic_shifts_config is not None:
            logging.info(
                "Using provided atomic energy shifts for specified "
                "elements; retaining pretrained shifts for the rest."
            )
            return process_config_atomic_energies(
                atomic_shifts_config,
                default_shifts=model.atomic_energy_output_block.energy_shifts,
            )
        if force_use_average_shifts:
            logging.info(
                "Forcing use of average atomic energy shifts "
                "computed from training data for training."
            )
            return average_atomic_energy_shifts
        return model.atomic_energy_output_block.energy_shifts
    else:
        if atomic_shifts_config is not None:
            logging.info(
                "Using provided atomic energy shifts for " "training."
            )
            return process_config_atomic_energies(atomic_shifts_config)
        logging.info(
            "Using average atomic energy shifts computed "
            "from training data for training."
        )
        return average_atomic_energy_shifts


def set_dtype_model(model: torch.nn.Module, dtype_str: str) -> None:
    if dtype_str not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    dtype = DTYPE_MAP[dtype_str]
    # set all model params to dtype
    for param in model.parameters():
        param.data = param.data.to(dtype)


def determine_num_elements(data_loader: torch.utils.data.DataLoader) -> int:
    """Determine the number of unique elements in the dataset."""
    unique_elements = set()
    for batch in data_loader:
        one_hot = batch["node_attrs"]
        elements = one_hot.argmax(dim=-1).flatten().tolist()
        unique_elements.update(elements)
    return len(unique_elements)


def handle_finetuning(
    config: dict,
    model: torch.nn.Module,
    num_elements: int,
    device_name: str,
) -> None:
    training = config["TRAINING"]
    # `freeze_a0_ratios` is the SO3LR-tauri name for the same head
    # (hirshfeld_output_block predicts polarizability/a0 ratios there).
    freeze_hirshfeld = training.get(
        "freeze_hirshfeld", training.get("freeze_a0_ratios", True)
    )
    freeze_c6_ratios = training.get("freeze_c6_ratios", True)
    finetune_choice = training.get("finetune_choice", None)
    if finetune_choice != "naive":
        for head, frozen, weight_key in (
            (
                "polarizability (a0/Hirshfeld)",
                freeze_hirshfeld,
                "hirshfeld_weight",
            ),
            ("C6 ratio", freeze_c6_ratios, "c6_ratios_weight"),
        ):
            if frozen and training.get(weight_key, 0.0) > 0:
                logging.warning(
                    f"{weight_key} > 0 but the {head} head is frozen; its "
                    "loss only adapts the shared representation. Set "
                    "freeze_hirshfeld/freeze_a0_ratios or freeze_c6_ratios "
                    "to false to train the head itself."
                )
    return setup_finetuning(
        model=model,
        finetune_choice=finetune_choice,
        device_name=device_name,
        num_elements=num_elements,
        freeze_embedding=config["TRAINING"].get("freeze_embedding", True),
        freeze_zbl=config["TRAINING"].get("freeze_zbl", True),
        freeze_hirshfeld=freeze_hirshfeld,
        freeze_c6_ratios=freeze_c6_ratios,
        freeze_partial_charges=config["TRAINING"].get(
            "freeze_partial_charges", True
        ),
        freeze_shifts=config["TRAINING"].get("freeze_shifts", False),
        freeze_scales=config["TRAINING"].get("freeze_scales", False),
        lora_rank=config["TRAINING"].get("lora_rank", 4),
        lora_alpha=config["TRAINING"].get("lora_alpha", 8.0),
        lora_freeze_A=config["TRAINING"].get("lora_freeze_A", False),
        dora_scaling_to_one=config["TRAINING"].get(
            "dora_scaling_to_one", True
        ),
        convert_to_multihead=config["ARCHITECTURE"].get(
            "convert_to_multihead", False
        ),
        architecture_settings=config["ARCHITECTURE"],
        seed=config["GENERAL"].get("seed", 100),
        log=True,
    )


def prepare_model_for_training(
    config: dict,
    model: torch.nn.Module,
    warm_start: bool,
    avg_num_neighbors: float,
    average_atomic_energy_shifts: torch.Tensor,
    num_elements: int,
    device_name: str,
) -> torch.nn.Module:
    """Set up a created or loaded model for training: average number of
    neighbours, conversion of a pretrained single-head model to multiple
    heads (``convert_to_multihead``), atomic energy shifts, fine-tuning
    and dtype."""
    if warm_start:
        if config["TRAINING"].get("ft_update_avg_num_neighbors", False):
            logging.info(
                "Updating average number of neighbors from "
                "training data for fine-tuning."
            )
            model.avg_num_neighbors = avg_num_neighbors
        else:
            logging.info(
                "Retaining average number of neighbors from "
                "pretrained model for fine-tuning."
            )
            avg_num_neighbors = model.avg_num_neighbors
    else:
        model.avg_num_neighbors = avg_num_neighbors

    arch = config["ARCHITECTURE"]
    if (
        warm_start
        and not arch.get("convert_to_multihead", False)
        and arch.get("convert_theory_level") is not None
        and not isinstance(model, MultiHeadSO3LR)
    ):
        # Fine-tune one theory level of a multi-level model (e.g. tauri)
        # as a plain single-level model: the data needs no theory_level.
        level = arch["convert_theory_level"]
        logging.info(
            f"Keeping theory level {level} of the pretrained model "
            "(convert_theory_level); the other levels are dropped."
        )
        model = select_theory_level(model, level)
    if (
        warm_start
        and arch.get("convert_to_multihead", False)
        and not isinstance(model, MultiHeadSO3LR)
    ):
        # Convert before the shifts are resolved: they are read from the
        # (converted) energy head.
        logging.info(
            f"Converting pretrained model to {arch['num_output_heads']} "
            "energy output heads (backbone and settings kept)."
        )
        model = to_multihead_model(
            model,
            arch["num_output_heads"],
            seed=config["GENERAL"].get("seed", 100),
            theory_level=arch.get("convert_theory_level"),
        )

    atomic_energy_shifts = resolve_atomic_energy_shifts(
        config, model, warm_start, average_atomic_energy_shifts
    )

    # Setup finetuning if specified
    if config["TRAINING"].get("finetune_choice", None):
        model = handle_finetuning(config, model, num_elements, device_name)

    logging.info(f"Atomic energy shifts: {atomic_energy_shifts}")
    set_atomic_energy_shifts_in_model(model, atomic_energy_shifts)
    set_avg_num_neighbors_in_model(model, avg_num_neighbors)
    set_dtype_model(model, config["GENERAL"].get("default_dtype", "float32"))
    levels = getattr(
        getattr(model, "atomic_energy_output_block", None),
        "num_theory_levels",
        1,
    )
    if levels > 1:
        logging.warning(
            "num_theory_levels=%d: every training structure must carry "
            "atoms.info['theory_level'] = <int 0..%d>. Structures "
            "without this key will raise a KeyError at forward time. "
            "To fine-tune one level of a pretrained model on data without "
            "it, set ARCHITECTURE.convert_theory_level.",
            levels,
            levels - 1,
        )
    return model
