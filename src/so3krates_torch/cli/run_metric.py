from so3krates_torch.config import MetricArgs
from so3krates_torch.tools.eval import (
    BUNDLED_LR_DAMPING,
    BUNDLED_R_MAX_LR,
    cli_theory_level,
    select_ensemble_theory_level,
    test_ensemble,
)
from so3krates_torch.tools.utils import ensemble_from_folder
from so3krates_torch.calculator.so3 import _PRETRAINED_SO3LR_MODELS
import torch
import argparse
import numpy as np
from prettytable import PrettyTable
import logging
from ase.io import read


POSSIBLE_OUTPUT_ARGS = (
    "energy",
    "forces",
    "stress",
    "virials",
    "dipole",
    "hirshfeld_ratios",
    "c6_ratios",
)


def parse_output_args(names) -> dict:
    """Map CLI output names (case-insensitive) to a full bool dict."""
    output_args = {name: False for name in POSSIBLE_OUTPUT_ARGS}
    for name in names:
        name = name.lower()
        if name not in output_args:
            raise ValueError(
                f"Invalid output argument '{name}'; use one of "
                f"{POSSIBLE_OUTPUT_ARGS}."
            )
        output_args[name] = True
    return output_args


def main():
    parser = argparse.ArgumentParser(description="Test ensemble of models")
    parser.add_argument(
        "--models", type=str, help="Path to models", required=True
    )
    parser.add_argument(
        "--data", type=str, help="Path to dataset", required=True
    )
    parser.add_argument(
        "--output_args",
        type=str,
        nargs="+",
        help="List of output arguments",
        default=["energy", "forces"],
    )
    parser.add_argument(
        "--batch_size", type=int, help="Batch size", default=16
    )
    parser.add_argument("--device", type=str, help="Device", default="cpu")
    parser.add_argument(
        "--save",
        type=str,
        help="Path to folder where save results",
        default="./",
    )
    parser.add_argument(
        "--return_predictions",
        type=bool,
        help="Return predictions",
        default=False,
    )
    parser.add_argument(
        "--log_file",
        type=str,
        help="Path to log file",
        default="test_ensemble.log",
    )
    parser.add_argument(
        "--results_file",
        type=str,
        help="Path to file where save results",
        default="ensemble_test_results.npz",
    )
    parser.add_argument(
        "--r_max_lr",
        type=float,
        help="Long-range cutoff (A). Default: the model's own; 12.0 for "
        "the bundled models, as SO3LRCalculator.",
        default=None,
    )
    parser.add_argument(
        "--theory_level",
        type=int,
        help="Theory level of a multi-theory-level model (e.g. the tauri "
        "models). Default: the structures' atoms.info['theory_level'] if "
        "every structure has one, otherwise 5 (so3lr_dev's level).",
        default=None,
    )
    parser.add_argument(
        "--dispersion_energy_cutoff_lr_damping",
        type=float,
        help="Dispersion energy cutoff for long-range potentials",
        default=None,
    )
    parser.add_argument(
        "--energy_key", type=str, help="Energy key", default="REF_energy"
    )
    parser.add_argument(
        "--forces_key", type=str, help="Forces key", default="REF_forces"
    )
    parser.add_argument(
        "--stress_key", type=str, help="Stress key", default="REF_stress"
    )
    parser.add_argument(
        "--virials_key", type=str, help="Virials key", default="REF_virials"
    )
    parser.add_argument(
        "--dipole_key", type=str, help="Dipole key", default="REF_dipoles"
    )
    parser.add_argument(
        "--charges_key", type=str, help="Charges key", default="REF_charges"
    )
    parser.add_argument(
        "--total_charge_key",
        type=str,
        help="Total charge key",
        default="charge",
    )
    parser.add_argument(
        "--total_spin_key",
        type=str,
        help="Total spin key",
        default="total_spin",
    )
    parser.add_argument(
        "--c6_key",
        type=str,
        help="C6-ratio key",
        default="REF_c6_ratios",
    )
    parser.add_argument(
        "--hirshfeld_key",
        type=str,
        help="Hirshfeld key",
        default="REF_hirsh_ratios",
    )
    parser.add_argument(
        "--multihead_model", action="store_true", help="Multihead model"
    )
    parser.add_argument(
        "--multihead_return_mean",
        action="store_true",
        help="Multihead return mean",
    )
    parser.add_argument(
        "--head_key", type=str, help="Head key", default="head"
    )
    parser.add_argument(
        "--head_name", type=str, help="Head name", default="head"
    )

    args = parser.parse_args()
    MetricArgs.model_validate(vars(args))
    # setup logger to save to 'test_ensemble.log'
    logging.basicConfig(filename=args.log_file, level=logging.INFO)
    logging.info("Starting test.")
    ensemble = ensemble_from_folder(
        path_to_models=args.models, device=args.device, dtype=torch.float32
    )
    data = read(args.data, index=":")
    theory_level = cli_theory_level(
        list(ensemble.values()), args.theory_level, data
    )
    ensemble = dict(
        zip(
            ensemble,
            select_ensemble_theory_level(
                list(ensemble.values()), theory_level
            ),
        )
    )
    if args.models in _PRETRAINED_SO3LR_MODELS:
        # As SO3LRCalculator for the bundled models.
        if args.r_max_lr is None:
            args.r_max_lr = BUNDLED_R_MAX_LR
        if args.dispersion_energy_cutoff_lr_damping is None:
            args.dispersion_energy_cutoff_lr_damping = BUNDLED_LR_DAMPING

    for model in ensemble.values():
        if args.r_max_lr is not None:
            model.r_max_lr = args.r_max_lr
        if args.dispersion_energy_cutoff_lr_damping is not None:
            model.dispersion_energy_cutoff_lr_damping = (
                args.dispersion_energy_cutoff_lr_damping
            )
        if args.multihead_model and not args.multihead_return_mean:
            model.select_heads = True
            logging.info("Multihead model: Selecting heads.")
        elif args.multihead_model and args.multihead_return_mean:
            model.select_heads = False
            model.return_mean = True
            logging.info("Multihead model: Returning mean over heads.")

    output_args = parse_output_args(args.output_args)

    (avg_ensemble_metrics, ensemble_metrics) = test_ensemble(
        ensemble=ensemble,
        atoms_list=data,
        batch_size=args.batch_size,
        output_args=output_args,
        device=args.device,
        return_predictions=args.return_predictions,
        energy_key=args.energy_key,
        forces_key=args.forces_key,
        stress_key=args.stress_key,
        virials_key=args.virials_key,
        dipole_key=args.dipole_key,
        charges_key=args.charges_key,
        total_charge_key=args.total_charge_key,
        total_spin_key=args.total_spin_key,
        hirshfeld_key=args.hirshfeld_key,
        c6_key=args.c6_key,
        head_name=args.head_name,
        head_key=args.head_key,
        r_max_lr=args.r_max_lr,
        log=True,  # Enable logging for detailed output
    )
    results = {
        "avg_ensemble_metrics": avg_ensemble_metrics,
        "ensemble_metrics": ensemble_metrics,
    }
    np.savez(args.save + args.results_file, **results)

    table = PrettyTable()
    table.field_names = [
        "Model",
        "MAE E [meV/Atom]",
        "RMSE E [meV/Atom]",
        "MAE F [meV/(A*atom)]",
        "RMSE F [meV/(A*atom)]",
    ]
    for i in ensemble.keys():
        table.add_row(
            [
                i,
                f"{ensemble_metrics[i]['mae_e_per_atom'] * 10e2:.1f}",
                f"{ensemble_metrics[i]['rmse_e_per_atom'] * 10e2:.1f}",
                f"{ensemble_metrics[i]['mae_f'] * 10e2:.1f}",
                f"{ensemble_metrics[i]['rmse_f'] * 10e2:.1f}",
            ]
        )
    table.add_row(
        [
            "Average",
            f"{avg_ensemble_metrics['mae_e_per_atom'] * 10e2:.1f}",
            f"{avg_ensemble_metrics['rmse_e_per_atom'] * 10e2:.1f}",
            f"{avg_ensemble_metrics['mae_f'] * 10e2:.1f}",
            f"{avg_ensemble_metrics['rmse_f'] * 10e2:.1f}",
        ]
    )

    print(table)
    logging.info(table)


if __name__ == "__main__":
    main()
