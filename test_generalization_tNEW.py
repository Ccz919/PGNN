from pathlib import Path

import numpy as np
import torch

import test_generalization_t as core


def build_arg_parser():
    parser = core.build_arg_parser()
    parser.set_defaults(base_dir="/home/cx/Projects/ccc/双分支")
    return parser


def apply_default_paths(args):
    base_dir = Path(args.base_dir)
    defaults = {
        "pinn": base_dir / "best_unified_pinn_model_t1.0_1.2_ema_aligned.pth",
        "kan": base_dir / "best_kan_baseline.pth",
        "ft": base_dir / "best_ft_transformer_baseline.pth",
        "tabm": base_dir / "best_tabm_baseline.pth",
        "mambular": base_dir / "best_mambular_baseline.pth",
        "train_excel": base_dir / "pa_edit_22751_without_TestA.xlsx",
        "train_stiff_dir": base_dir / "dataset/stiffness matrix Without A",
        "train_vel_dir": base_dir / "dataset/Equivalent density and phase velocity Without A",
        "test_excel": base_dir / "pa_edit_1100(t).xlsx",
        "test_stiff_dir": base_dir / "dataset/stiffness matrix T 1-1.5",
        "test_vel_dir": base_dir / "dataset/Equivalent density and phase velocity T 1-1.5",
    }
    for name, path in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, str(path))
    return args


def get_pinn_scalers(checkpoint):
    required = {"x_min", "x_max", "c_min", "c_max"}
    if isinstance(checkpoint, dict) and required.issubset(checkpoint):
        print("[PINN] Using T-domain normalization stored in checkpoint.")

        def to_numpy(value):
            if torch.is_tensor(value):
                value = value.detach().cpu().numpy()
            return np.asarray(value, dtype=np.float32)

        return (
            to_numpy(checkpoint["x_min"]),
            to_numpy(checkpoint["x_max"]),
            to_numpy(checkpoint["c_min"]),
            to_numpy(checkpoint["c_max"]),
        )

    raise ValueError(
        "PINN is a pure state_dict and has no normalization metadata. "
        "Save model_state_dict, x_min, x_max, c_min and c_max in the checkpoint."
    )


def print_feature_ranges(x_train, x_test):
    train_min, train_max = x_train.min(axis=0), x_train.max(axis=0)
    test_min, test_max = x_test.min(axis=0), x_test.max(axis=0)
    outside = (x_test < train_min) | (x_test > train_max)
    print("\nFeature extrapolation diagnostics:")
    for index in range(x_train.shape[1]):
        outside_percent = outside[:, index].mean() * 100.0
        print(
            f"  x{index + 1}: train [{train_min[index]:.6g}, {train_max[index]:.6g}] | "
            f"test [{test_min[index]:.6g}, {test_max[index]:.6g}] | "
            f"outside training range: {outside_percent:.2f}%"
        )


def main():
    args = apply_default_paths(build_arg_parser().parse_args())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    solver = core.ChristoffelSolver(theta_deg=args.theta).to(device)

    required = [
        args.train_excel,
        args.train_stiff_dir,
        args.train_vel_dir,
        args.test_excel,
        args.test_stiff_dir,
        args.test_vel_dir,
    ]
    jobs = [
        ("KAN", "kan", args.kan, args.skip_kan),
        ("FT-Transformer", "ft", args.ft, args.skip_ft),
        ("TabM", "tabm", args.tabm, args.skip_tabm),
        ("Mambular", "mambular", args.mambular, args.skip_mambular),
    ]
    required.extend(path for _, _, path, skip in jobs if not skip)
    if not args.skip_pinn:
        required.append(args.pinn)
    core.validate_paths(required)

    print(f"Device: {device}")
    print("Loading train and t-extrapolation datasets...")
    x_train, _, _, _ = core.load_truth_dataset(
        args.train_excel, args.train_stiff_dir, args.train_vel_dir
    )
    x_test, c_test, v_test, rho_test = core.load_truth_dataset(
        args.test_excel, args.test_stiff_dir, args.test_vel_dir
    )
    print_feature_ranges(x_train, x_test)
    v_test_sort = np.sort(v_test, axis=1)
    results = []

    for display_name, model_type, model_path, skip in jobs:
        if skip:
            continue
        print(f"Evaluating {display_name}...")
        pred_c = core.predict_new_model_c(
            model_type, model_path, x_test, device, args.batch_size
        )
        results.append(
            core.evaluate_prediction(
                display_name,
                pred_c,
                c_test,
                v_test_sort,
                rho_test,
                solver,
                device,
                args.batch_size,
            )
        )

    if not args.skip_pinn:
        print("Evaluating PINN...")
        checkpoint = core.load_checkpoint(args.pinn, device)
        checkpoint_format = (
            "full checkpoint"
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else "pure state_dict"
        )
        print(f"[PINN] model: {args.pinn}")
        print(f"[PINN] format: {checkpoint_format}")
        x_min, x_max, c_min, c_max = get_pinn_scalers(checkpoint)
        x_test_norm = core.minmax_scale(x_test, x_min, x_max)
        pred_c = core.predict_pinn_c(
            args.pinn, x_test_norm, c_min, c_max, device, args.batch_size
        )
        results.append(
            core.evaluate_prediction(
                "PINN (Ours)",
                pred_c,
                c_test,
                v_test_sort,
                rho_test,
                solver,
                device,
                args.batch_size,
            )
        )
    core.save_results_csv(results, args.out_csv)


if __name__ == "__main__":
    main()
