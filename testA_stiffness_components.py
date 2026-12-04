"""Evaluate the six predicted Test A stiffness components, without CLI args.

The six output columns follow the 3x3 matrix's upper triangle:
    C11, C12, C13, C22, C23, C33.
The existing training/evaluation code calls these same positions
    C11, C12, C16, C22, C26, C66 (a different Voigt convention).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from testA_pinn_stiffness_component_mae import (
    UnifiedSelfConsistentNet,
    load_model_state,
    load_stiffness_dataset,
    minmax_inverse,
    minmax_scale,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_unified_pinn_model11.pth"
TRAIN_XLSX = BASE_DIR / "pa_edit_22751_without_TestA.xlsx"
TRAIN_STIFF_DIR = BASE_DIR / "dataset" / "stiffness matrix Without A"
TEST_XLSX = BASE_DIR / "pa_edit_1000_TestA.xlsx"
TEST_STIFF_DIR = BASE_DIR / "dataset" / "stiffness matrix TestA"
OUTPUT_CSV = BASE_DIR / "testA_stiffness_components_nrmae_r2.csv"
OUTPUT_SCATTER_DIR = BASE_DIR / "testA_stiffness_scatter"
BATCH_SIZE = 512

COMPONENTS = ("C11", "C12", "C13", "C22", "C23", "C33")
LOSS_WEIGHTS = np.array([1.0, 1.2, 15.0, 1.0, 15.0, 2.0])
LOSS_BETA = 0.01
LOSS_EPS = 1e-4


def main():
    required = (MODEL_PATH, TRAIN_XLSX, TRAIN_STIFF_DIR, TEST_XLSX, TEST_STIFF_DIR)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing input path(s):\n" + "\n".join(missing))

    x_train, c_train = load_stiffness_dataset(TRAIN_XLSX, TRAIN_STIFF_DIR)
    x_test, c_true = load_stiffness_dataset(TEST_XLSX, TEST_STIFF_DIR)
    if not len(x_train) or not len(x_test):
        raise ValueError("Training or Test A data is empty")
    print(f"Training samples: {len(x_train)}; Test A samples: {len(x_test)}")

    x_min, x_max = x_train.min(axis=0), x_train.max(axis=0)
    c_min, c_max = c_train.min(axis=0), c_train.max(axis=0)
    c_range = c_max.astype(np.float64) - c_min.astype(np.float64)
    if np.any(c_range <= 0):
        raise ValueError("At least one training stiffness component has zero range")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedSelfConsistentNet().to(device)
    model.load_state_dict(load_model_state(MODEL_PATH, device), strict=True)
    model.eval()

    x_norm = torch.as_tensor(
        minmax_scale(x_test, x_min, x_max), dtype=torch.float32
    )
    c_min_t = torch.as_tensor(c_min, dtype=torch.float32, device=device)
    c_max_t = torch.as_tensor(c_max, dtype=torch.float32, device=device)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(x_norm), BATCH_SIZE):
            x_batch = x_norm[start : start + BATCH_SIZE].to(device)
            # The first six model outputs are normalized stiffness components.
            c_norm = model(x_batch)
            batches.append(minmax_inverse(c_norm, c_min_t, c_max_t).cpu().numpy())
    c_pred = np.concatenate(batches, axis=0).astype(np.float64)
    c_true = c_true.astype(np.float64)

    if c_pred.shape != c_true.shape or c_pred.shape[1] != len(COMPONENTS):
        raise ValueError(f"Unexpected shapes: true={c_true.shape}, pred={c_pred.shape}")
    if not np.isfinite(c_true).all() or not np.isfinite(c_pred).all():
        raise ValueError("Non-finite reference or predicted stiffness value")

    true_norm = (c_true - c_min) / (c_range + 1e-10)
    pred_norm = (c_pred - c_min) / (c_range + 1e-10)
    weighted_error = (
        np.abs(pred_norm - true_norm) / (np.abs(true_norm) + LOSS_EPS)
    ) * LOSS_WEIGHTS
    per_value_loss = np.where(
        weighted_error < LOSS_BETA,
        weighted_error**2 / (2.0 * LOSS_BETA),
        weighted_error - LOSS_BETA / 2.0,
    )
    component_loss = per_value_loss.mean(axis=0)
    lc = float(component_loss.mean())
    loss_sum = float(component_loss.sum())

    rows = []
    for j, name in enumerate(COMPONENTS):
        truth, pred = c_true[:, j], c_pred[:, j]
        mae = float(np.mean(np.abs(truth - pred)))
        sse = float(np.sum((truth - pred) ** 2))
        sst = float(np.sum((truth - truth.mean()) ** 2))
        rows.append(
            {
                "Component": name,
                "N": len(truth),
                "MAE_GPa": mae,
                "Train_Range_GPa": float(c_range[j]),
                "nRMAE_percent": 100.0 * mae / c_range[j],
                "R2": 1.0 - sse / sst if sst > 0 else np.nan,
                "Test_Reference_SD_GPa": float(np.std(truth, ddof=0)),
                "Loss_weight": float(LOSS_WEIGHTS[j]),
                "Weighted_SmoothL1": float(component_loss[j]),
                "LC_contribution": float(component_loss[j] / len(COMPONENTS)),
                "LC_share_percent": 100.0 * component_loss[j] / loss_sum if loss_sum else 0.0,
            }
        )

    result = pd.DataFrame(rows)
    print("\nnRMAE = 100 * Test A MAE / training-set component range")
    print("R2 = 1 - sum((true - pred)^2) / sum((true - mean(true))^2)")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nMean component nRMAE: {result['nRMAE_percent'].mean():.6f}%")
    print(f"Test A stiffness loss LC: {lc:.6f} (sum of LC_contribution)")
    print("Loss columns reproduce the training stiffness-loss formula on Test A;")
    print("they do not include velocity or physics losses.")
    print("A low/negative R2 can occur when a component varies little in Test A.")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    OUTPUT_SCATTER_DIR.mkdir(parents=True, exist_ok=True)
    for j, name in enumerate(COMPONENTS):
        scatter_csv = OUTPUT_SCATTER_DIR / f"testA_{name}_scatter.csv"
        pd.DataFrame(
            {"True_GPa": c_true[:, j], "Pred_GPa": c_pred[:, j]}
        ).to_csv(scatter_csv, index=False, encoding="utf-8-sig")
    print(f"Saved: {OUTPUT_CSV}")
    print(f"Saved six scatter CSVs to: {OUTPUT_SCATTER_DIR}")


if __name__ == "__main__":
    main()
