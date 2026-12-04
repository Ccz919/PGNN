import argparse
import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ft_transformer_baseline import FTTransformerRegressor
from kan_baseline import KANRegressor
from mambular_baseline import MambularRegressor
from tabm_baseline import TabMRegressor


class UnsqueezeLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.unsqueeze(self.dim)


class ChristoffelSolver(nn.Module):
    def __init__(self, theta_deg=60.0):
        super().__init__()
        theta = math.radians(theta_deg)
        self.nx = math.cos(theta)
        self.ny = math.sin(theta)

    def forward(self, c_gpa, rho):
        c = c_gpa.double() * 1e9
        rho = rho.double().view(-1)
        c11, c12, c13 = c[:, 0], c[:, 1], c[:, 2]
        c22, c23, c33 = c[:, 3], c[:, 4], c[:, 5]

        g11 = c11 * self.nx**2 + c33 * self.ny**2 + 2 * c13 * self.nx * self.ny
        g22 = c33 * self.nx**2 + c22 * self.ny**2 + 2 * c23 * self.nx * self.ny
        g12 = c13 * self.nx**2 + c23 * self.ny**2 + (c12 + c33) * self.nx * self.ny

        trace = g11 + g22
        disc = torch.sqrt(torch.clamp((g11 - g22) ** 2 + 4 * g12**2, min=1e-12))
        lam1 = (trace + disc) / 2.0
        lam2 = (trace - disc) / 2.0
        v1 = torch.sqrt(F.relu(lam1 / rho) + 1e-6)
        v2 = torch.sqrt(F.relu(lam2 / rho) + 1e-6)
        return torch.sort(torch.stack([v1, v2], dim=1), dim=1)[0].float()


class MultiScaleFourier(nn.Module):
    def __init__(self, in_dim=3, out_dim=192):
        super().__init__()
        self.scales = [1.0, 2.5, 5.0, 10.0, 25.0, 50.0]
        feat_per_scale = out_dim // (len(self.scales) * 2)
        self.B = nn.ParameterList(
            [
                nn.Parameter(torch.randn(in_dim, feat_per_scale) * s, requires_grad=False)
                for s in self.scales
            ]
        )

    def forward(self, x):
        outs = []
        for b in self.B:
            proj = torch.matmul(x, b) * 2 * math.pi
            outs.extend([torch.sin(proj), torch.cos(proj)])
        return torch.cat(outs, dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(),
            nn.Conv1d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm1d(out_ch),
        )
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1), nn.BatchNorm1d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x):
        return F.silu(self.shortcut(x) + self.res_scale * self.conv(x))


class UnifiedSelfConsistentNet(nn.Module):
    def __init__(self, in_dim=3):
        super().__init__()
        self.encoding = MultiScaleFourier(in_dim, 192)
        self.backbone = nn.Sequential(
            nn.Linear(192, 512),
            UnsqueezeLayer(2),
            ResidualBlock(512, 1024),
            ResidualBlock(1024, 1024),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=192,
                nhead=16,
                dim_feedforward=1024,
                batch_first=True,
                activation="gelu",
            ),
            num_layers=4,
        )
        self.fusion = nn.Linear(1024 + 192, 1024)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(1024, 512),
                    nn.SiLU(),
                    nn.Linear(512, 256),
                    nn.SiLU(),
                    nn.Linear(256, 1),
                    nn.Sigmoid(),
                )
                for _ in range(8)
            ]
        )

    def forward(self, x):
        x_enc = self.encoding(x)
        c_feat = self.backbone(x_enc)
        t_feat = self.transformer(x_enc.unsqueeze(1)).squeeze(1)
        fused = self.fusion(torch.cat([c_feat, t_feat], dim=1))
        return torch.cat([head(fused) for head in self.heads[:6]], dim=1)


def calc_r2_overall(y_true, y_pred):
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)
    ss_res = np.sum((y_true_flat - y_pred_flat) ** 2)
    ss_tot = np.sum((y_true_flat - np.mean(y_true_flat)) ** 2)
    return 0.0 if ss_tot < 1e-12 else float(1.0 - ss_res / ss_tot)


def calc_acc_percent(y_true, y_pred):
    rel_err = np.abs(y_pred - y_true) / (np.abs(y_true) + 1e-8)
    return float(np.mean(1.0 - np.clip(rel_err, 0.0, 1.0)) * 100.0)


def calc_mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def parse_stiffness_txt(path):
    d = np.loadtxt(path, comments="%")
    return np.array(
        [
            d[0, 1],
            (d[0, 2] + d[1, 1]) / 2.0,
            (d[0, 3] + d[2, 1]) / 2.0,
            d[1, 2],
            (d[1, 3] + d[2, 2]) / 2.0,
            d[2, 3],
        ],
        dtype=np.float32,
    ) / 1e9


def parse_velocity_txt(path):
    d = np.loadtxt(path, comments="%")
    return np.array([d[0, 2], d[1, 2]], dtype=np.float32), np.float32(d[0, 3])


def load_truth_dataset(excel_path, stiff_dir, vel_dir):
    x_all = pd.read_excel(excel_path).iloc[:, :3].values.astype(np.float32)
    c_list, v_list, rho_list, valid_idx, missing = [], [], [], [], []

    for i in range(1, len(x_all) + 1):
        stiff_path = Path(stiff_dir) / f"{i}.txt"
        vel_path = Path(vel_dir) / f"{i}.txt"
        if not stiff_path.exists() or not vel_path.exists():
            missing.append(i)
            continue
        c_list.append(parse_stiffness_txt(stiff_path))
        velocity, rho = parse_velocity_txt(vel_path)
        v_list.append(velocity)
        rho_list.append(rho)
        valid_idx.append(i - 1)

    if missing:
        print(f"[WARN] Missing {len(missing)} samples, first ids: {missing[:20]}")

    return (
        x_all[valid_idx],
        np.asarray(c_list, dtype=np.float32),
        np.asarray(v_list, dtype=np.float32),
        np.asarray(rho_list, dtype=np.float32).reshape(-1, 1),
    )


def clean_state_dict_prefix(state):
    prefixes = ["module.", "_orig_mod.", "model.", "net."]
    if not isinstance(state, dict):
        return state
    for prefix in prefixes:
        if any(k.startswith(prefix) for k in state):
            state = {k.removeprefix(prefix): v for k, v in state.items()}
    return state


def load_pinn_state(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt
    for key in [
        "ema_state_dict",
        "model_ema_state_dict",
        "ema_model_state_dict",
        "ema",
        "model_state_dict",
        "state_dict",
        "model",
    ]:
        if isinstance(ckpt, dict) and key in ckpt:
            print(f"[PINN] Loading checkpoint key: {key}")
            state = ckpt[key]
            break
    return clean_state_dict_prefix(state)


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def get_checkpoint_scalers(ckpt, device):
    if "x_loc" in ckpt:
        x_loc = torch.as_tensor(ckpt["x_loc"], dtype=torch.float32)
        x_scale = torch.as_tensor(ckpt["x_scale"], dtype=torch.float32)
        y_loc = torch.as_tensor(ckpt["y_loc"], dtype=torch.float32, device=device)
        y_scale = torch.as_tensor(ckpt["y_scale"], dtype=torch.float32, device=device)
    else:
        x_min = torch.as_tensor(ckpt["x_min"], dtype=torch.float32)
        x_max = torch.as_tensor(ckpt["x_max"], dtype=torch.float32)
        y_min = torch.as_tensor(ckpt["y_min"], dtype=torch.float32, device=device)
        y_max = torch.as_tensor(ckpt["y_max"], dtype=torch.float32, device=device)
        x_loc = x_min
        x_scale = x_max - x_min
        y_loc = y_min
        y_scale = y_max - y_min
    return x_loc, torch.clamp(x_scale, min=1e-10), y_loc, torch.clamp(y_scale, min=1e-10)


def ckpt_uses_bounded_output(ckpt):
    train_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if "bounded_output" in train_args:
        return bool(train_args["bounded_output"])
    return "x_loc" not in ckpt


def accepts_kwarg(cls, name):
    return name in inspect.signature(cls.__init__).parameters


def build_new_model(model_type, ckpt, device):
    train_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    bounded_output = ckpt_uses_bounded_output(ckpt)

    if model_type == "kan":
        kwargs = {
            "in_dim": 3,
            "out_dim": 8,
            "hidden": train_args.get("hidden", 128),
            "grid_size": train_args.get("grid_size", 24),
        }
        if accepts_kwarg(KANRegressor, "bounded_output"):
            kwargs["bounded_output"] = bounded_output
        model = KANRegressor(**kwargs)
    elif model_type == "ft":
        kwargs = {
            "n_features": 3,
            "out_dim": 8,
            "d_token": train_args.get("d_token", 128),
            "n_heads": train_args.get("heads", train_args.get("n_heads", 8)),
            "n_layers": train_args.get("layers", train_args.get("n_layers", 4)),
            "dropout": train_args.get("dropout", 0.1),
        }
        if accepts_kwarg(FTTransformerRegressor, "bounded_output"):
            kwargs["bounded_output"] = bounded_output
        model = FTTransformerRegressor(**kwargs)
    elif model_type == "tabm":
        model = TabMRegressor(
            in_dim=3,
            out_dim=8,
            k=train_args.get("k", 16),
            hidden=train_args.get("hidden", 256),
            n_blocks=train_args.get("n_blocks", 3),
            dropout=train_args.get("dropout", 0.1),
        )
    elif model_type == "mambular":
        model = MambularRegressor(
            in_dim=3,
            out_dim=8,
            d_model=train_args.get("d_model", 96),
            n_layers=train_args.get("layers", train_args.get("n_layers", 3)),
            dropout=train_args.get("dropout", 0.15),
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def minmax_scale(values, v_min, v_max):
    return (values - v_min) / (v_max - v_min + 1e-10)


def minmax_inverse(values, v_min, v_max):
    return values * (v_max - v_min) + v_min


def predict_pinn_c(model_path, x_norm, c_min, c_max, device, batch_size):
    model = UnifiedSelfConsistentNet().to(device)
    incompatible = model.load_state_dict(load_pinn_state(model_path, device), strict=False)
    print(
        f"[PINN] missing keys: {len(incompatible.missing_keys)} | "
        f"unexpected keys: {len(incompatible.unexpected_keys)}"
    )
    if incompatible.missing_keys:
        print(f"[PINN] first missing keys: {incompatible.missing_keys[:8]}")
    if incompatible.unexpected_keys:
        print(f"[PINN] first unexpected keys: {incompatible.unexpected_keys[:8]}")
    model.eval()

    preds = []
    x_tensor = torch.as_tensor(x_norm, dtype=torch.float32)
    c_min_t = torch.as_tensor(c_min, dtype=torch.float32, device=device)
    c_max_t = torch.as_tensor(c_max, dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, len(x_tensor), batch_size):
            batch = x_tensor[start : start + batch_size].to(device)
            pred_norm = model(batch)
            pred_c = minmax_inverse(pred_norm, c_min_t, c_max_t)
            preds.append(pred_c.cpu().numpy())
    return np.concatenate(preds, axis=0)


def predict_new_model_c(model_type, model_path, x_raw, device, batch_size):
    ckpt = load_checkpoint(model_path, device)
    model = build_new_model(model_type, ckpt, device)
    x_loc, x_scale, y_loc, y_scale = get_checkpoint_scalers(ckpt, device)
    x_raw_t = torch.as_tensor(x_raw, dtype=torch.float32)
    x_norm_t = (x_raw_t - x_loc) / x_scale
    preds = []
    with torch.no_grad():
        for start in range(0, len(x_norm_t), batch_size):
            batch = x_norm_t[start : start + batch_size].to(device)
            pred_norm = model(batch)
            if model_type == "tabm":
                pred_norm = pred_norm.mean(dim=1)
            pred_raw = pred_norm * y_scale + y_loc
            preds.append(pred_raw[:, :6].cpu().numpy())
    return np.concatenate(preds, axis=0)


def solve_velocity(pred_c, rho, solver, device, batch_size):
    pred_c_t = torch.as_tensor(pred_c, dtype=torch.float32)
    rho_t = torch.as_tensor(rho, dtype=torch.float32)
    velocities = []
    with torch.no_grad():
        for start in range(0, len(pred_c_t), batch_size):
            c_batch = pred_c_t[start : start + batch_size].to(device)
            rho_batch = rho_t[start : start + batch_size].to(device)
            velocities.append(solver(c_batch, rho_batch).cpu().numpy())
    return np.concatenate(velocities, axis=0)


def evaluate_prediction(name, pred_c, c_true, v_true_sort, rho, solver, device, batch_size):
    v_calc = solve_velocity(pred_c, rho, solver, device, batch_size)
    return {
        "model": name,
        "c_acc": calc_acc_percent(c_true, pred_c),
        "c_r2": calc_r2_overall(c_true, pred_c),
        "v_acc": calc_acc_percent(v_true_sort, v_calc),
        "v_r2": calc_r2_overall(v_true_sort, v_calc),
        "v_mae": calc_mae(v_true_sort, v_calc),
    }


def print_results(results, title):
    print("\n" + "=" * 86)
    print(f"{title:^86}")
    print("=" * 86)
    print(
        f"{'Model':<18} | {'C Acc':>9} | {'C R2':>10} | "
        f"{'Phys V Acc':>11} | {'Phys V R2':>11} | {'Phys V MAE':>11}"
    )
    print("-" * 86)
    for row in results:
        print(
            f"{row['model']:<18} | {row['c_acc']:>8.2f}% | {row['c_r2']:>10.4f} | "
            f"{row['v_acc']:>10.2f}% | {row['v_r2']:>11.4f} | {row['v_mae']:>11.6f}"
        )
    print("=" * 86)


def save_results_csv(results, out_path):
    if out_path is None:
        return
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved metrics: {out_path}")


def build_arg_parser():
    base_dir = Path("/home/cx/Projects/ccc/双分支")
    parser = argparse.ArgumentParser(
        description="Physics-consistent m-extrapolation test: X -> C, then Christoffel(C, rho) -> V."
    )
    parser.add_argument("--base-dir", default=str(base_dir))
    parser.add_argument("--pinn", default=None)
    parser.add_argument("--kan", default=None)
    parser.add_argument("--ft", default=None)
    parser.add_argument("--tabm", default=None)
    parser.add_argument("--mambular", default=None)
    parser.add_argument("--train-excel", default=None)
    parser.add_argument("--train-stiff-dir", default=None)
    parser.add_argument("--train-vel-dir", default=None)
    parser.add_argument("--test-excel", default=None)
    parser.add_argument("--test-stiff-dir", default=None)
    parser.add_argument("--test-vel-dir", default=None)
    parser.add_argument("--theta", type=float, default=60.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--skip-kan", action="store_true")
    parser.add_argument("--skip-ft", action="store_true")
    parser.add_argument("--skip-tabm", action="store_true")
    parser.add_argument("--skip-mambular", action="store_true")
    parser.add_argument("--skip-pinn", action="store_true")
    parser.add_argument("--out-csv", default=None)
    return parser


def apply_default_paths(args):
    base_dir = Path(args.base_dir)
    defaults = {
        "pinn": base_dir / "best_unified_pinn_model_m4_4.2_ema_aligned.pth",
        "kan": base_dir / "best_kan_m4_4.2_adapted.pth",
        "ft": base_dir / "best_ft_m4_4.2_adapted.pth",
        "tabm": base_dir / "best_tabm_m4_4.2_adapted.pth",
        "mambular": base_dir / "best_mambular_m4_4.2_adapted.pth",
        "train_excel": base_dir / "pa_edit_22751_without_TestA.xlsx",
        "train_stiff_dir": base_dir / "dataset/stiffness matrix Without A",
        "train_vel_dir": base_dir / "dataset/Equivalent density and phase velocity Without A",
        "test_excel": base_dir / "pa_edit_1100(m=4-4.2).xlsx",
        "test_stiff_dir": base_dir / "dataset/stiffness matrix M 4.0-4.2",
        "test_vel_dir": base_dir / "dataset/Equivalent density and phase velocity M 4.0-4.2",
    }
    for name, default_path in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, str(default_path))
    return args


def validate_paths(paths):
    missing = [str(path) for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing required path(s):\n" + "\n".join(missing))


def main():
    args = apply_default_paths(build_arg_parser().parse_args())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    solver = ChristoffelSolver(theta_deg=args.theta).to(device)

    required = [
        args.train_excel,
        args.train_stiff_dir,
        args.train_vel_dir,
        args.test_excel,
        args.test_stiff_dir,
        args.test_vel_dir,
    ]
    if not args.skip_pinn:
        required.append(args.pinn)
    if not args.skip_kan:
        required.append(args.kan)
    if not args.skip_ft:
        required.append(args.ft)
    if not args.skip_tabm:
        required.append(args.tabm)
    if not args.skip_mambular:
        required.append(args.mambular)
    validate_paths(required)

    print(f"Device: {device}")
    print("Loading train and m-extrapolation datasets...")
    x_train, c_train, _, _ = load_truth_dataset(
        args.train_excel, args.train_stiff_dir, args.train_vel_dir
    )
    x_test, c_test, v_test, rho_test = load_truth_dataset(
        args.test_excel, args.test_stiff_dir, args.test_vel_dir
    )
    print(f"Train samples: {len(x_train)}")
    print(f"Test samples : {len(x_test)}")

    x_test_min, x_test_max = x_test.min(axis=0), x_test.max(axis=0)
    c_test_min, c_test_max = c_test.min(axis=0), c_test.max(axis=0)
    x_test_norm_pinn = minmax_scale(x_test, x_test_min, x_test_max)
    v_test_sort = np.sort(v_test, axis=1)

    results = []
    new_models = [
        ("KAN", "kan", args.kan, args.skip_kan),
        ("FT-Transformer", "ft", args.ft, args.skip_ft),
        ("TabM", "tabm", args.tabm, args.skip_tabm),
        ("Mambular", "mambular", args.mambular, args.skip_mambular),
    ]

    for display_name, model_type, model_path, skip in new_models:
        if skip:
            continue
        print(f"Evaluating {display_name}...")
        pred_c = predict_new_model_c(model_type, model_path, x_test, device, args.batch_size)
        results.append(
            evaluate_prediction(
                display_name, pred_c, c_test, v_test_sort, rho_test, solver, device, args.batch_size
            )
        )

    if not args.skip_pinn:
        print("Evaluating PINN...")
        pred_c = predict_pinn_c(
            args.pinn,
            x_test_norm_pinn,
            c_test_min,
            c_test_max,
            device,
            args.batch_size,
        )
        results.append(
            evaluate_prediction(
                "PINN (Ours)", pred_c, c_test, v_test_sort, rho_test, solver, device, args.batch_size
            )
        )

    save_results_csv(results, args.out_csv)


if __name__ == "__main__":
    main()
