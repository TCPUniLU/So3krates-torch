# pylint: disable=wrong-import-position
import argparse
import os

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import torch
from ase.data import atomic_numbers as ase_atomic_numbers
from ase.data import chemical_symbols

from so3krates_torch.calculator.lammps_mliap_so3 import LAMMPS_MLIAP_SO3
from so3krates_torch.calculator.so3 import (
    _PRETRAINED_SO3LR_MODELS,
    load_pretrained_so3lr,
    load_so3lr_model,
)
from so3krates_torch.tools.multihead_utils import DEFAULT_THEORY_LEVEL
from so3krates_torch.tools.eval import (
    BUNDLED_LR_DAMPING,
    BUNDLED_R_MAX_LR,
    num_theory_levels,
    select_inference_theory_level,
)
from so3krates_torch.config import CreateLammpsArgs
from so3krates_torch.modules.models import MultiHeadSO3LR, SO3LR


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a So3krates model for use with LAMMPS MLIAP interface.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "model_path",
        type=str,
        help="Model file: pickled (.model, e.g. from torchkrates-train) "
        "or a .pt/.pth state dict with its <stem>_settings.yaml; or a "
        "bundled model name (v1, tauri-s-2606, ...)",
    )
    parser.add_argument(
        "--elements",
        type=str,
        nargs="+",
        required=True,
        help="Element symbols present in the simulation (e.g. Si O). "
        "Order must match LAMMPS pair_coeff types.",
    )
    parser.add_argument(
        "--head",
        type=str,
        nargs="?",
        help="Head name for multi-head models",
        default=None,
    )
    parser.add_argument(
        "--dtype",
        type=str,
        nargs="?",
        help="Data type for the converted model (float32 or float64)",
        default="float64",
    )
    parser.add_argument(
        "--r-max-lr",
        type=float,
        default=None,
        help="Override the long-range cutoff (default: from model; 12.0 "
        "for the bundled models, as SO3LRCalculator)",
    )
    parser.add_argument(
        "--theory-level",
        type=int,
        default=None,
        help="Theory level to export from a multi-theory-level model "
        "(e.g. the tauri models; default 5, so3lr_dev's level).",
    )
    parser.add_argument(
        "--electrostatic-energy-scale",
        type=float,
        default=None,
        help="Override the electrostatic energy scale "
        "(default: from model)",
    )
    parser.add_argument(
        "--dispersion-energy-scale",
        type=float,
        default=None,
        help="Override the dispersion energy scale " "(default: from model)",
    )
    parser.add_argument(
        "--dispersion-energy-cutoff-lr-damping",
        type=float,
        default=None,
        help="Override the dispersion cutoff damping distance "
        "(default: from model)",
    )
    return parser.parse_args()


def validate_elements(elements):
    """Validate and convert element symbols to atomic numbers."""
    z_list = []
    for elem in elements:
        if elem not in ase_atomic_numbers:
            raise ValueError(
                f"Unknown element symbol: '{elem}'. "
                f"Valid symbols: H, He, Li, Be, ..."
            )
        z_list.append(ase_atomic_numbers[elem])
    return z_list


def validate_model(model):
    """Validate model is compatible with LAMMPS MLIAP."""
    if not isinstance(model, (SO3LR, MultiHeadSO3LR)):
        raise ValueError(
            f"Model must be SO3LR or MultiHeadSO3LR, "
            f"got {type(model).__name__}. "
            "Only SO3LR-family models are supported for "
            "LAMMPS MLIAP."
        )

    zbl_status = (
        "enabled"
        if getattr(model, "zbl_repulsion_bool", False)
        else "disabled"
    )
    lr_features = []
    if getattr(model, "electrostatic_energy_bool", False):
        lr_features.append("electrostatics")
    if getattr(model, "dispersion_energy_bool", False):
        lr_features.append("dispersion")

    print(f"Model validation passed. ZBL repulsion: {zbl_status}")
    if lr_features:
        print(
            f"Long-range features: {', '.join(lr_features)} "
            f"(r_max_lr={model.r_max_lr})"
        )
    else:
        print("Short-range only model.")


def select_head(model):
    """Interactive head selection for multi-head models."""
    if hasattr(model, "heads"):
        heads = model.heads
    else:
        heads = [None]

    if len(heads) == 1:
        print(
            f"Only one head found in the model: {heads[0]}. Skipping selection."
        )
        return heads[0]

    print("Available heads in the model:")
    for i, head in enumerate(heads):
        print(f"  {i + 1}: {head}")

    selected = input(
        f"Select a head by number (default: {len(heads)}, press Enter to accept): "
    )

    if selected.isdigit() and 1 <= int(selected) <= len(heads):
        return heads[int(selected) - 1]
    if selected == "":
        print("No head selected. Proceeding without specifying a head.")
        return None
    print(f"No valid selection made. Defaulting to the last head: {heads[-1]}")
    return heads[-1]


def main():
    args = parse_args()
    CreateLammpsArgs.model_validate(vars(args))
    model_path = args.model_path

    bundled = model_path in _PRETRAINED_SO3LR_MODELS
    if not bundled and not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Validate elements
    atomic_numbers = validate_elements(args.elements)
    print(
        f"Elements: {' '.join(args.elements)} "
        f"(Z = {', '.join(str(z) for z in atomic_numbers)})"
    )

    # Load model
    print(f"Loading model from {model_path}...")
    if bundled:
        model = load_pretrained_so3lr(model_path, device="cpu")
        # As SO3LRCalculator: the checkpoints save no (v1) or a very
        # large (tauri: 1000 A) long-range cutoff.
        if args.r_max_lr is None:
            args.r_max_lr = BUNDLED_R_MAX_LR
        if args.dispersion_energy_cutoff_lr_damping is None:
            args.dispersion_energy_cutoff_lr_damping = BUNDLED_LR_DAMPING
    else:
        # A pickled model, or a <stem>.pt/.pth + <stem>_settings.yaml pair.
        model = load_so3lr_model(model_path, device="cpu")

    # LAMMPS passes no theory level: keep one level of a multi-level model
    # (default 5, so3lr_dev's level, as torchkrates-md-nvalchemi).
    if num_theory_levels(model) > 1 and args.theory_level is None:
        args.theory_level = DEFAULT_THEORY_LEVEL
        print(
            f"Using theory level {DEFAULT_THEORY_LEVEL} (so3lr_dev default) "
            f"of {num_theory_levels(model)}; change it with --theory-level."
        )
    if args.theory_level is not None:
        model = select_inference_theory_level(model, args.theory_level)
        print(f"Exporting theory level {args.theory_level}")

    # Convert dtype
    if args.dtype == "float64":
        model = model.double().to("cpu")
    elif args.dtype == "float32":
        print("Converting model to float32. This may cause loss of precision.")
        model = model.float().to("cpu")
    else:
        raise ValueError(
            f"Invalid dtype: {args.dtype}. Must be 'float32' or 'float64'."
        )

    # Validate model configuration
    validate_model(model)

    # Apply CLI overrides to model LR parameters
    if args.r_max_lr is not None:
        model.r_max_lr = args.r_max_lr
        print(f"Override r_max_lr = {args.r_max_lr}")
    if args.electrostatic_energy_scale is not None:
        model.electrostatic_energy_scale = args.electrostatic_energy_scale
        print(
            f"Override electrostatic_energy_scale = "
            f"{args.electrostatic_energy_scale}"
        )
    if args.dispersion_energy_scale is not None:
        model.dispersion_energy_scale = args.dispersion_energy_scale
        print(
            f"Override dispersion_energy_scale = "
            f"{args.dispersion_energy_scale}"
        )
    if args.dispersion_energy_cutoff_lr_damping is not None:
        model.dispersion_energy_cutoff_lr_damping = (
            args.dispersion_energy_cutoff_lr_damping
        )
        print(
            f"Override dispersion_energy_cutoff_lr_damping = "
            f"{args.dispersion_energy_cutoff_lr_damping}"
        )

    # Select head for multi-head models
    if args.head is None:
        head = select_head(model)
    else:
        head = args.head
        if hasattr(model, "heads"):
            if head not in model.heads:
                raise ValueError(
                    f"Head '{head}' not found. Available heads: {model.heads}"
                )
            print(f"Selected head: {head}")

    # Create LAMMPS model
    kwargs = {"head": head} if head is not None else {}
    lammps_model = LAMMPS_MLIAP_SO3(
        model, atomic_numbers=atomic_numbers, **kwargs
    )

    # Save
    output_path = model_path + "-mliap_lammps.pt"
    torch.save(lammps_model, output_path)
    print(f"LAMMPS MLIAP model saved to: {output_path}")
    print(
        f"\nUsage in LAMMPS:\n"
        f"  pair_style mliap unified so3lr {output_path}\n"
        f"  pair_coeff * * {' '.join(args.elements)}"
    )


if __name__ == "__main__":
    main()
