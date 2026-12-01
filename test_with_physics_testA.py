"""Evaluate one PGNN checkpoint on all clean Test A samples, without a split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from test_single_unified_model import (
    build_torch_components,
    calculate_metrics,
    checkpoint_normalization,
    clean_state_dict,
    extract_state_dict,
    load_dataset,
    r2_score,
)


def build_parser(default_model, default_output):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--train-excel", default="pa_edit_22751_without_TestA.xlsx")
    parser.add_argument("--train-stiff-dir", default="dataset/stiffness matrix Without A")
    parser.add_argument(
        "--train-velocity-dir", default="dataset/Equivalent density and phase velocity Without A"
    )
    parser.add_argument("--test-excel", default="pa_edit_1000_TestA.xlsx")
    parser.add_argument("--test-stiff-dir", default="dataset/stiffness matrix TestA")
    parser.add_argument(
        "--test-velocity-dir", default="dataset/Equivalent density and phase velocity TestA"
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--theta", type=float, default=60.0)
    parser.add_argument("--out", default=default_output)
    parser.add_argument("--predictions-out", default="with_physics_testA_predictions.csv")
    return parser


def summarize_predictions(direct, reference, reconstructed):
    arrays = [np.asarray(values) for values in (direct, reference, reconstructed)]
    if arrays[0].ndim != 2 or arrays[0].shape[1] != 2 or not len(arrays[0]):
        raise ValueError("Expected nonempty (N, 2) phase-velocity arrays")
    if any(values.shape != arrays[0].shape for values in arrays):
        raise ValueError("Direct, FEM, and reconstructed velocity shapes must match")
    if any(not np.isfinite(values).all() for values in arrays):
        raise ValueError("Nonfinite velocities; no samples were removed")
    direct, reference, reconstructed = arrays

    metrics = {}
    for label, prediction in (("Direct", direct), ("Reconstructed", reconstructed)):
        overall = calculate_metrics(prediction, reference)
        qt_r2 = r2_score(prediction[:, 0], reference[:, 0])
        ql_r2 = r2_score(prediction[:, 1], reference[:, 1])
        metrics.update({
            f"{label} MAE (m/s)": overall["MAE"],
            f"{label} Acc (%)": overall["Acc"],
            f"{label} R2 flattened": overall["R2"],
            f"{label} R2 qT": qt_r2,
            f"{label} R2 qL": ql_r2,
            f"{label} R2 mean": (qt_r2 + ql_r2) / 2.0,
        })
    metrics["PCE (m/s)"] = float(np.mean(np.abs(direct - reconstructed)))
    return metrics


def main(
    default_model="best_unified_pinn_model11.pth",
    default_output="with_physics_testA_metrics.csv",
    model_label="With physics constraint",
    argv=None,
):
    parser = build_parser(default_model, default_output)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or not np.isfinite(args.theta):
        parser.error("--batch-size must be positive and --theta must be finite")

    base_dir = Path(__file__).resolve().parent
    path_names = (
        "model", "train_excel", "train_stiff_dir", "train_velocity_dir",
        "test_excel", "test_stiff_dir", "test_velocity_dir", "out", "predictions_out",
    )
    for name in path_names:
        path = Path(getattr(args, name))
        setattr(args, name, path if path.is_absolute() else base_dir / path)
    for name in path_names[:-2]:
        if not getattr(args, name).exists():
            raise FileNotFoundError(getattr(args, name))
    if args.out.resolve() == args.predictions_out.resolve():
        parser.error("Metric and per-sample CSV paths must differ")

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Checkpoint: {args.model}")
    print(f"Device: {device}; Christoffel direction: {args.theta:g} degrees")
    print("Normalization follows test_single_unified_model.py; Test A is not used to fit scalers.")
    x_train, c_train, v_train, _ = load_dataset(
        args.train_excel, args.train_stiff_dir, args.train_velocity_dir
    )
    # Match the original evaluator, including its unsorted training velocity scalers.
    fallback = {
        "x_min": x_train.min(axis=0), "x_max": x_train.max(axis=0),
        "c_min": c_train.min(axis=0), "c_max": c_train.max(axis=0),
        "v_min": v_train.min(axis=0), "v_max": v_train.max(axis=0),
    }
    print(f"Normalization source samples: {len(x_train)}")
    try:
        checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.model, map_location=device)
    normalization = checkpoint_normalization(checkpoint, fallback)
    print("Using checkpoint scalers." if normalization is not fallback else "Using training-data scalers.")

    x_raw, _, v_raw, rho = load_dataset(
        args.test_excel, args.test_stiff_dir, args.test_velocity_dir
    )
    if not len(x_raw) or not np.isfinite(x_raw).all():
        raise ValueError("Test A geometry must be nonempty and finite")
    if not np.isfinite(rho).all() or np.any(rho <= 0):
        raise ValueError("Test A effective densities must be positive and finite")
    x_normalized = (x_raw - normalization["x_min"]) / (
        normalization["x_max"] - normalization["x_min"] + 1e-10
    )
    v_true = np.sort(v_raw, axis=1)

    network_class, solver_class = build_torch_components()
    model = network_class().to(device)
    model.load_state_dict(clean_state_dict(extract_state_dict(checkpoint)), strict=True)
    model.eval()
    solver = solver_class(theta_deg=args.theta).to(device)
    predicted_c, predicted_v = [], []
    with torch.no_grad():
        for start in range(0, len(x_raw), args.batch_size):
            batch = torch.from_numpy(x_normalized[start:start + args.batch_size]).float().to(device)
            batch_c, batch_v = model(batch)
            predicted_c.append(batch_c.cpu().numpy())
            predicted_v.append(batch_v.cpu().numpy())
    predicted_c = np.concatenate(predicted_c, axis=0)
    predicted_v = np.concatenate(predicted_v, axis=0)
    predicted_c = predicted_c * (normalization["c_max"] - normalization["c_min"]) + normalization["c_min"]
    predicted_v = predicted_v * (normalization["v_max"] - normalization["v_min"]) + normalization["v_min"]
    predicted_v = np.sort(predicted_v, axis=1)
    with torch.no_grad():
        physical_v = solver(
            torch.from_numpy(predicted_c).float().to(device),
            torch.from_numpy(rho).float().to(device),
        ).cpu().numpy()
    physical_v = np.sort(physical_v, axis=1)

    metrics = summarize_predictions(predicted_v, v_true, physical_v)
    result = {
        "Model": model_label, "Dataset": "Test A", "Checkpoint": args.model.name,
        "N": len(x_raw), "Theta (degrees)": args.theta, **metrics,
    }
    rows = []
    for label in ("Direct", "Reconstructed"):
        rows.append({
            "Comparison vs FEM": label,
            "MAE (m/s)": metrics[f"{label} MAE (m/s)"],
            "Acc (%)": metrics[f"{label} Acc (%)"],
            "R2 flattened": metrics[f"{label} R2 flattened"],
            "R2 qT": metrics[f"{label} R2 qT"],
            "R2 qL": metrics[f"{label} R2 qL"],
            "R2 mean": metrics[f"{label} R2 mean"],
        })
    print(f"\nTest A: all {len(x_raw)} samples; no validation split or input noise.")
    print("MAE/accuracy average all 2N values; mean R2 averages the two separate branch R2 scores.")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"PCE (direct vs reconstructed): {metrics['PCE (m/s)']:.6f} m/s")

    prediction_df = pd.DataFrame({
        "sample_id": np.arange(1, len(x_raw) + 1),
        "a": x_raw[:, 0], "t": x_raw[:, 1], "m": x_raw[:, 2],
        "rho_eff": rho.reshape(-1),
        "FEM_cT": v_true[:, 0], "FEM_cL": v_true[:, 1],
        "pred_cT": predicted_v[:, 0], "pred_cL": predicted_v[:, 1],
        "physical_cT": physical_v[:, 0], "physical_cL": physical_v[:, 1],
    })
    for output in (args.out, args.predictions_out):
        output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(args.out, index=False, encoding="utf-8-sig")
    prediction_df.to_csv(args.predictions_out, index=False, encoding="utf-8-sig")
    print(f"Saved metrics: {args.out}")
    print(f"Saved all Test A predictions: {args.predictions_out}")


if __name__ == "__main__":
    main()
