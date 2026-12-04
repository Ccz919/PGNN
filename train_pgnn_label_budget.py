"""Train doubleFF PGNN at 10/20/30/50 percent total label budgets.

Run beside doubleFF.py and the existing dataset directories:
    python train_pgnn_label_budget.py
Optional independent sampling/initialization repeats:
    python train_pgnn_label_budget.py --seeds 42 43 44

A budget includes BOTH training and validation labels. Each budget uses the
original 85/15 split ratio. Validation size therefore changes with the budget.
Sample roles never cross between training and validation across budgets.
No Test A/B/C, pretrained checkpoint, unlabeled-data loss, or L-BFGS is used.
For two velocity branches, R2 is their arithmetic mean; R2_flattened is retained.
"""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import doubleFF as pgnn


TRAIN_FRACTION = 0.85
PHYSICS_WEIGHT = 0.5
PHYSICS_START = 50
PHYSICS_RAMP = 100


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent)
    result.add_argument("--excel", default="pa_edit_22751_without_TestA.xlsx")
    result.add_argument("--stiff-dir", default="dataset/stiffness matrix Without A")
    result.add_argument(
        "--velocity-dir", default="dataset/Equivalent density and phase velocity Without A"
    )
    result.add_argument("--output-dir", default="pgnn_label_budget")
    result.add_argument("--budgets", type=float, nargs="+", default=[10, 20, 30, 50,60,70,80])
    result.add_argument("--seeds", type=int, nargs="+", default=[42])
    result.add_argument("--epochs", type=int, default=1000)
    result.add_argument("--batch-size", type=int, default=512)
    result.add_argument("--eval-every", type=int, default=20)
    result.add_argument("--device", default="auto")
    result.add_argument("--no-amp", action="store_true")
    return result


def resolve_path(base, value):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_parameters(path):
    frame = pd.read_excel(path, header=None, usecols=[0, 1, 2])
    if frame.empty:
        raise ValueError(f"Empty parameter workbook: {path}")
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    has_header = numeric.iloc[0].isna().all() and frame.iloc[0].notna().all()
    if has_header:
        numeric = numeric.iloc[1:]
    values = numeric.to_numpy(dtype=np.float32)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Blank or nonnumeric parameter row in {path}; no rows were skipped")
    return values, 2 if has_header else 1


def numbered_files(directory, count):
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = {}
    for path in directory.glob("*.txt"):
        if not path.stem.isdigit():
            continue
        index = int(path.stem)
        if index in paths:
            raise ValueError(f"Duplicate numeric ID {index} in {directory}")
        paths[index] = path
    expected = set(range(1, count + 1))
    actual = set(paths)
    if actual != expected:
        raise ValueError(
            f"Parameter/label mismatch in {directory}: expected {count} samples; "
            f"missing={sorted(expected - actual)[:10]}, "
            f"extra={sorted(actual - expected)[:10]}. No truncation or renumbering."
        )
    return paths


def read_numeric_table(path):
    try:
        return np.loadtxt(path, comments="%", encoding="utf-8-sig", ndmin=2)
    except UnicodeDecodeError:
        return np.loadtxt(path, comments="%", encoding="gb18030", ndmin=2)


def load_dataset(excel, stiffness_dir, velocity_dir):
    x, first_excel_row = read_parameters(excel)
    stiffness_paths = numbered_files(stiffness_dir, len(x))
    velocity_paths = numbered_files(velocity_dir, len(x))
    c, v, rho = [], [], []
    for index in range(1, len(x) + 1):
        stiffness = read_numeric_table(stiffness_paths[index])
        velocity = read_numeric_table(velocity_paths[index])
        if stiffness.shape[0] < 3 or stiffness.shape[1] < 4:
            raise ValueError(f"Expected a three-row stiffness export: {stiffness_paths[index]}")
        if velocity.shape[0] < 2 or velocity.shape[1] < 4:
            raise ValueError(f"Expected two velocity rows: {velocity_paths[index]}")
        c.append([
            stiffness[0, 1],
            (stiffness[0, 2] + stiffness[1, 1]) / 2,
            (stiffness[0, 3] + stiffness[2, 1]) / 2,
            stiffness[1, 2],
            (stiffness[1, 3] + stiffness[2, 2]) / 2,
            stiffness[2, 3],
        ])
        # Keep the original FEM head ordering used by doubleFF during training.
        v.append(velocity[:2, 2])
        rho.append(velocity[0, 3])
    c = np.asarray(c, dtype=np.float32) / 1e9
    v = np.asarray(v, dtype=np.float32)
    rho = np.asarray(rho, dtype=np.float32).reshape(-1, 1)
    if any(not np.isfinite(a).all() for a in (c, v, rho)) or np.any(rho <= 0):
        raise ValueError("Nonfinite labels or nonpositive density; no samples were removed")
    return (x, c, v, rho), first_excel_row, stiffness_paths, velocity_paths


def make_split_orders(count, seed):
    split = int(count * TRAIN_FRACTION)
    rng = np.random.default_rng(seed)
    # Preserve doubleFF's original sequential train/validation boundary.
    return rng.permutation(split), split + rng.permutation(count - split)


def budget_indices(count, percent, training_order, validation_order):
    total = math.floor(count * percent / 100)
    train_n = math.floor(total * TRAIN_FRACTION)
    val_n = total - train_n
    if train_n < 2 or val_n < 2:
        raise ValueError(f"Budget {percent:g}% is too small: train={train_n}, validation={val_n}")
    if train_n > len(training_order) or val_n > len(validation_order):
        raise ValueError("Budget exceeds its fixed train/validation role pool")
    return training_order[:train_n], validation_order[:val_n]


def fit_normalization(data, indices):
    normalization = {}
    for prefix, values in zip(("x", "c", "v"), data[:3]):
        low, high = values[indices].min(axis=0), values[indices].max(axis=0)
        if np.any(high <= low):
            raise ValueError(f"Constant {prefix} component in the selected training labels")
        normalization[f"{prefix}_min"] = low
        normalization[f"{prefix}_max"] = high
    return normalization


def make_tensors(data, indices, normalization):
    tensors = []
    for prefix, values in zip(("x", "c", "v"), data[:3]):
        low, high = normalization[f"{prefix}_min"], normalization[f"{prefix}_max"]
        values = (values[indices] - low) / (high - low + 1e-10)
        tensors.append(torch.from_numpy(values.astype(np.float32)))
    tensors.append(torch.from_numpy(data[3][indices]))
    return TensorDataset(*tensors)


def physics_weight(epoch):
    return PHYSICS_WEIGHT * min(1.0, (epoch - PHYSICS_START) / PHYSICS_RAMP) if epoch > PHYSICS_START else 0.0


class SupervisedOnlyLoss(pgnn.TripleSelfConsistentLoss):
    """Keep doubleFF's two supervised losses; reconstruct only for evaluation."""

    def forward(self, p_C, t_C, p_v, t_v, rho, phys_w):
        err_C = torch.abs(p_C - t_C) / (torch.abs(t_C) + 1e-4) * self.c_weights
        loss_C = torch.mean(torch.nn.functional.smooth_l1_loss(
            err_C, torch.zeros_like(err_C), beta=0.01
        ))
        err_v = torch.abs(p_v - t_v) / (torch.abs(t_v) + 1e-4)
        loss_v = torch.mean(torch.nn.functional.smooth_l1_loss(
            err_v, torch.zeros_like(err_v), beta=0.01
        ))
        return loss_C + loss_v


def regression_metrics(reference, prediction):
    reference_values = np.asarray(reference, dtype=np.float64)
    prediction_values = np.asarray(prediction, dtype=np.float64)
    reference = reference_values.reshape(-1)
    prediction = prediction_values.reshape(-1)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite predictions; no outputs were clipped or removed")
    difference = prediction - reference
    sst = np.square(reference - reference.mean()).sum()
    metrics = {
        "Relative_Accuracy_percent": float(100 * np.mean(
            1 - np.clip(np.abs(difference) / (np.abs(reference) + 1e-8), 0, 1)
        )),
        "MAE_m_s": float(np.mean(np.abs(difference))),
        "R2": float(1 - np.square(difference).sum() / sst) if sst > 0 else float("nan"),
    }
    if reference_values.ndim == 2 and reference_values.shape[1] == 2:
        if prediction_values.shape != reference_values.shape:
            raise ValueError("Prediction/reference velocity shapes differ")
        metrics["R2_flattened"] = metrics["R2"]
        for index, branch in enumerate(("qT", "qL")):
            values = reference_values[:, index]
            branch_sst = np.square(values - values.mean()).sum()
            branch_sse = np.square(prediction_values[:, index] - values).sum()
            metrics[f"{branch}_R2"] = (
                float(1 - branch_sse / branch_sst) if branch_sst > 0 else float("nan")
            )
        metrics["R2"] = (metrics["qT_R2"] + metrics["qL_R2"]) / 2.0
    return metrics


def evaluate_validation(model, criterion, loader, reference, device):
    model.eval()
    direct, physical = [], []
    with torch.no_grad():
        for bx, _, _, density in loader:
            pc, pv = model(bx.to(device))
            c_real = pc.float() * (criterion.y_max - criterion.y_min) + criterion.y_min
            v_real = pv.float() * (criterion.v_max - criterion.v_min) + criterion.v_min
            direct.append(torch.sort(v_real, dim=1).values.cpu().numpy())
            physical.append(criterion.solver(c_real, density.to(device)).cpu().numpy())
    direct, physical = np.concatenate(direct), np.concatenate(physical)
    if not np.isfinite(physical).all():
        raise ValueError("Nonfinite reconstructed velocities; no samples were removed")
    reference = np.sort(reference, axis=1)
    metrics = regression_metrics(reference, direct)
    metrics["PCE_m_s"] = float(np.mean(np.abs(direct.astype(np.float64) - physical)))
    reconstructed = regression_metrics(reference, physical)
    metrics["Reconstructed_MAE_m_s"] = reconstructed["MAE_m_s"]
    metrics["Reconstructed_R2"] = reconstructed["R2"]
    for name in ("R2_flattened", "qT_R2", "qL_R2"):
        metrics[f"Reconstructed_{name}"] = reconstructed[name]
    return metrics


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_sample_ids(path, data, train_ids, val_ids, first_excel_row, stiff_paths, vel_paths):
    rows = []
    for role, indices in (("train", train_ids), ("validation", val_ids)):
        for index in indices:
            rows.append({
                "Sample_ID": int(index + 1),
                "Excel_row": int(index + first_excel_row),
                "Role": role,
                "a": float(data[0][index, 0]),
                "t": float(data[0][index, 1]),
                "m": float(data[0][index, 2]),
                "Stiffness_file": str(stiff_paths[index + 1]),
                "Velocity_file": str(vel_paths[index + 1]),
            })
    write_csv(path, rows)


def train_one(args, data, normalization, train_ids, val_ids, folder, seed, percent, device,
              *, with_physics=True, budget_counts_validation_labels=True,
              training_pool_n=None, split_id=None):
    if not budget_counts_validation_labels:
        if training_pool_n is None or not len(train_ids) <= training_pool_n <= len(data[0]):
            raise ValueError("Training-only budgets require a valid training candidate pool size")
        if len(train_ids) != math.floor(training_pool_n * percent / 100):
            raise ValueError("Training sample count differs from the training-pool budget")
    budget_definition = (
        "floor(full_pool_n * percent / 100), including training and validation labels"
        if budget_counts_validation_labels else
        "floor(training_pool_n * percent / 100) training labels; fixed validation labels additional"
    )
    pool_info = {} if budget_counts_validation_labels else {
        "Training_pool_N": training_pool_n,
        "Total_labeled_N": len(train_ids) + len(val_ids),
        "Split_ID": split_id,
    }
    set_seed(seed)
    train_dataset = make_tensors(data, train_ids, normalization)
    val_dataset = make_tensors(data, val_ids, normalization)
    batch_size = min(args.batch_size, len(train_ids))
    # BatchNorm cannot train on a singleton. Change batch size, not sample count.
    while len(train_ids) % batch_size == 1:
        batch_size += 1
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    model = pgnn.UnifiedSelfConsistentNet().to(device)
    loss_class = pgnn.TripleSelfConsistentLoss if with_physics else SupervisedOnlyLoss
    criterion = loss_class(
        normalization["c_min"], normalization["c_max"],
        normalization["v_min"], normalization["v_max"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_mae, best_epoch = float("inf"), None
    history = []
    checkpoint_path = folder / "best_pgnn.pth"
    print(
        f"\nBudget={percent:g}% | seed={seed} | "
        f"labels={len(train_ids) + len(val_ids)} | "
        f"train={len(train_ids)} | validation={len(val_ids)} | batch={batch_size}",
        flush=True,
    )
    for epoch in range(args.epochs):
        model.train()
        scheduled_weight = physics_weight(epoch)
        weight = scheduled_weight if with_physics else 0.0
        train_loss = 0.0
        for bx, bc, bv, density in train_loader:
            bx, bc, bv, density = (value.to(device) for value in (bx, bc, bv, density))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pc, pv = model(bx)
                loss = criterion(pc, bc, pv, bv, density, weight)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch + 1}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(bx)
        scheduler.step()
        if epoch != 0 and (epoch + 1) % args.eval_every and epoch + 1 != args.epochs:
            continue
        metrics = evaluate_validation(model, criterion, val_loader, data[2][val_ids], device)
        row = {
            "Epoch": epoch + 1,
            "Train_loss": train_loss / len(train_ids),
            "Physics_weight": weight,
            **metrics,
        }
        history.append(row)
        write_csv(folder / "validation_history.csv", history)
        print(
            f"  epoch {epoch + 1:4d} | loss={row['Train_loss']:.6f} | phys_w={weight:.3f} | "
            f"val RA={metrics['Relative_Accuracy_percent']:.4f}% | "
            f"MAE={metrics['MAE_m_s']:.6f} | R2={metrics['R2']:.6f} | "
            f"PCE={metrics['PCE_m_s']:.6f}", flush=True,
        )
        # Use the same checkpoint-selection epoch window in both conditions.
        if scheduled_weight == PHYSICS_WEIGHT and metrics["MAE_m_s"] < best_mae:
            best_mae, best_epoch = metrics["MAE_m_s"], epoch + 1
            torch.save({
                "model_state_dict": model.state_dict(),
                **{name: values.tolist() for name, values in normalization.items()},
                "model_source": "doubleFF.UnifiedSelfConsistentNet",
                "loss_source": (
                    "doubleFF.TripleSelfConsistentLoss" if with_physics
                    else "train_pgnn_label_budget.SupervisedOnlyLoss"
                ),
                "physics_constraint": with_physics,
                "physics_weight": weight,
                "seed": seed,
                "budget_percent": percent,
                "budget_counts_validation_labels": budget_counts_validation_labels,
                "budget_definition": budget_definition,
                **pool_info,
                "train_sample_ids": (train_ids + 1).tolist(),
                "validation_sample_ids": (val_ids + 1).tolist(),
                "best_epoch": best_epoch,
                "selection_metric": (
                    "minimum validation direct-velocity MAE after physics warmup"
                    if with_physics else
                    "minimum validation direct-velocity MAE in the same epoch window as PGNN (epoch >= 151)"
                ),
                "velocity_postprocessing": "inverse each head, then sort physical velocities",
                "validation_metrics": metrics,
            }, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    metrics = evaluate_validation(model, criterion, val_loader, data[2][val_ids], device)
    result = {
        "Budget_percent": percent,
        "Full_pool_N": len(data[0]),
        "Budget_label_N": (
            len(train_ids) + len(val_ids) if budget_counts_validation_labels else len(train_ids)
        ),
        "Train_N": len(train_ids),
        "Validation_N": len(val_ids),
        "Seed": seed,
        "Best_epoch": best_epoch,
        **pool_info,
        **metrics,
        "Checkpoint": str(checkpoint_path),
    }
    write_csv(folder / "validation_metrics.csv", [result])
    return result


def main():
    arguments = parser()
    args = arguments.parse_args()
    args.budgets = sorted(set(args.budgets))
    args.seeds = list(dict.fromkeys(args.seeds))
    if any(not math.isfinite(p) or not 0 < p <= 100 for p in args.budgets):
        arguments.error("Budgets must be percentages in (0, 100]")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        arguments.error("Seeds must be integers in [0, 2**32)")
    if args.epochs <= PHYSICS_START + PHYSICS_RAMP:
        arguments.error("Use at least 151 epochs so the original doubleFF physics warmup completes")
    if args.batch_size < 2 or args.eval_every < 1:
        arguments.error("batch-size must be >= 2 and eval-every must be >= 1")
    base = args.base_dir.resolve()
    excel = resolve_path(base, args.excel)
    stiff_dir = resolve_path(base, args.stiff_dir)
    velocity_dir = resolve_path(base, args.velocity_dir)
    output_dir = resolve_path(base, args.output_dir)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    print("PGNN total-label-budget experiment; source: doubleFF.py; AdamW only", flush=True)
    print(f"Device: {device}; budgets: {args.budgets}; seeds: {args.seeds}", flush=True)
    print("Budgets include training AND validation labels; each budget uses 85/15.", flush=True)
    print("Fresh initialization; no pretrained checkpoint, Test A/B/C, or L-BFGS.", flush=True)
    print(f"Parameters: {excel}\nStiffness: {stiff_dir}\nVelocity/density: {velocity_dir}", flush=True)
    print("Matching assumes parameter sample i belongs to label ID i; counts alone cannot prove FEM provenance.", flush=True)
    data, first_excel_row, stiffness_paths, velocity_paths = load_dataset(excel, stiff_dir, velocity_dir)
    source_path = Path(pgnn.__file__).resolve()
    plans = []
    for seed in args.seeds:
        train_order, val_order = make_split_orders(len(data[0]), seed)
        for percent in args.budgets:
            train_ids, val_ids = budget_indices(len(data[0]), percent, train_order, val_order)
            plans.append((seed, percent, train_ids, val_ids))
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "model_source": str(source_path),
        "model_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "parameter_workbook": str(excel),
        "parameter_workbook_sha256": hashlib.sha256(excel.read_bytes()).hexdigest(),
        "stiffness_dir": str(stiff_dir),
        "velocity_dir": str(velocity_dir),
        "full_pool_n": len(data[0]),
        "budget_definition": "floor(full_pool_n * budget_percent / 100); includes train and validation labels",
        "split": "85/15 within each budget; original full-pool sequential role boundary; nested subsets per seed",
        "validation_sets_identical_across_budgets": False,
        "normalization": "fit on selected training samples only; no validation/test statistics",
        "training": "fresh doubleFF PGNN; original self-consistency loss; AdamW; cosine LR; original physics warmup; no L-BFGS",
        "selection": "minimum validation direct-velocity MAE after physics weight reaches 0.5",
        "metric_definition": "physical units; MAE/accuracy average all 2N values; R2=(qT_R2+qL_R2)/2; R2_flattened retained; PCE is direct vs reconstruction MAE",
        "budgets": args.budgets,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "requested_batch_size": args.batch_size,
        "eval_every": args.eval_every,
        "data_alignment_assumption": "parameter data row i maps to stiffness and velocity file ID i; no sorting/skipping/renumbering",
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(configuration, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    results = []
    for seed, percent, train_ids, val_ids in plans:
        folder = output_dir / f"budget_{percent:g}pct_seed_{seed}"
        folder.mkdir(exist_ok=True)
        save_sample_ids(
            folder / "sample_ids.csv", data, train_ids, val_ids,
            first_excel_row, stiffness_paths, velocity_paths,
        )
        normalization = fit_normalization(data, train_ids)
        results.append(train_one(
            args, data, normalization, train_ids, val_ids, folder, seed, percent, device
        ))
        write_csv(output_dir / "pgnn_label_budget_validation_metrics.csv", results)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("\nValidation results (not independent test scores):", flush=True)
    print(pd.DataFrame(results).drop(columns="Checkpoint").to_string(index=False), flush=True)
    print(f"\nMetrics: {output_dir / 'pgnn_label_budget_validation_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
