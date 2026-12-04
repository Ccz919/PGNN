import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def relative_accuracy(prediction, reference, epsilon=1e-6):
    relative_error = np.abs(prediction - reference) / (
        np.abs(reference) + epsilon
    )
    return float(
        (1.0 - np.clip(relative_error, 0.0, 1.0)).mean() * 100.0
    )


def r2_score(prediction, reference):
    prediction = np.asarray(prediction).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    residual = np.sum((reference - prediction) ** 2)
    total = np.sum((reference - reference.mean()) ** 2)
    return float(1.0 - residual / (total + 1e-12))


def calculate_metrics(prediction, reference):
    return {
        "MAE": float(np.mean(np.abs(prediction - reference))),
        "R2": r2_score(prediction, reference),
        "Acc": relative_accuracy(prediction, reference),
    }


def parse_stiffness(path):
    data = np.loadtxt(path, comments="%")
    return [
        data[0, 1],
        (data[0, 2] + data[1, 1]) / 2.0,
        (data[0, 3] + data[2, 1]) / 2.0,
        data[1, 2],
        (data[1, 3] + data[2, 2]) / 2.0,
        data[2, 3],
    ]


def parse_velocity(path):
    data = np.loadtxt(path, comments="%")
    return [data[0, 2], data[1, 2]], data[0, 3]


def load_dataset(excel_path, stiffness_dir, velocity_dir):
    x_raw = pd.read_excel(excel_path).iloc[:, :3].to_numpy(
        dtype=np.float32
    )
    stiffness = []
    velocity = []
    density = []

    for index in range(1, len(x_raw) + 1):
        stiffness.append(
            parse_stiffness(stiffness_dir / f"{index}.txt")
        )
        sample_velocity, sample_density = parse_velocity(
            velocity_dir / f"{index}.txt"
        )
        velocity.append(sample_velocity)
        density.append(sample_density)

    return (
        x_raw,
        np.asarray(stiffness, dtype=np.float32) / 1e9,
        np.asarray(velocity, dtype=np.float32),
        np.asarray(density, dtype=np.float32).reshape(-1, 1),
    )


def build_torch_components():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class UnsqueezeLayer(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            return x.unsqueeze(self.dim)

    class MultiScaleFourier(nn.Module):
        def __init__(self, in_dim=3, out_dim=192):
            super().__init__()
            scales = [1.0, 2.5, 5.0, 10.0, 25.0, 50.0]
            features_per_scale = out_dim // (len(scales) * 2)
            self.B = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.randn(in_dim, features_per_scale) * scale,
                        requires_grad=False,
                    )
                    for scale in scales
                ]
            )

        def forward(self, x):
            outputs = []
            for matrix in self.B:
                projection = torch.matmul(x, matrix) * 2.0 * math.pi
                outputs.extend(
                    [torch.sin(projection), torch.cos(projection)]
                )
            return torch.cat(outputs, dim=-1)

    class ResidualBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.SiLU(),
                nn.Conv1d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm1d(out_channels),
            )
            self.res_scale = nn.Parameter(torch.ones(1) * 0.1)
            self.shortcut = (
                nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, 1),
                    nn.BatchNorm1d(out_channels),
                )
                if in_channels != out_channels
                else nn.Identity()
            )

        def forward(self, x):
            return F.silu(
                self.shortcut(x) + self.res_scale * self.conv(x)
            )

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
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=192,
                nhead=16,
                dim_feedforward=1024,
                batch_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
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
            encoded = self.encoding(x)
            cnn_features = self.backbone(encoded)
            transformer_features = self.transformer(
                encoded.unsqueeze(1)
            ).squeeze(1)
            fused = self.fusion(
                torch.cat(
                    [cnn_features, transformer_features],
                    dim=1,
                )
            )
            output = torch.cat(
                [head(fused) for head in self.heads],
                dim=1,
            )
            return output[:, :6], output[:, 6:]

    class ChristoffelSolver(nn.Module):
        def __init__(self, theta_deg=60.0):
            super().__init__()
            theta = math.radians(theta_deg)
            self.nx = math.cos(theta)
            self.ny = math.sin(theta)

        def forward(self, c_gpa, rho):
            c = c_gpa.double() * 1e9
            rho = rho.double().reshape(-1)
            c11, c12, c13 = c[:, 0], c[:, 1], c[:, 2]
            c22, c23, c33 = c[:, 3], c[:, 4], c[:, 5]

            g11 = (
                c11 * self.nx**2
                + c33 * self.ny**2
                + 2.0 * c13 * self.nx * self.ny
            )
            g22 = (
                c33 * self.nx**2
                + c22 * self.ny**2
                + 2.0 * c23 * self.nx * self.ny
            )
            g12 = (
                c13 * self.nx**2
                + c23 * self.ny**2
                + (c12 + c33) * self.nx * self.ny
            )

            trace = g11 + g22
            discriminant = torch.sqrt(
                torch.clamp(
                    (g11 - g22) ** 2 + 4.0 * g12**2,
                    min=1e-12,
                )
            )
            lambda_1 = (trace + discriminant) / 2.0
            lambda_2 = (trace - discriminant) / 2.0

            velocity_1 = torch.sqrt(
                F.relu(lambda_1 / rho) + 1e-6
            )
            velocity_2 = torch.sqrt(
                F.relu(lambda_2 / rho) + 1e-6
            )
            velocity = torch.stack(
                [velocity_1, velocity_2],
                dim=1,
            )
            return torch.sort(velocity, dim=1)[0].float()

    return UnifiedSelfConsistentNet, ChristoffelSolver


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in ("model", "model_state_dict", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    if checkpoint and all(
        hasattr(value, "shape") for value in checkpoint.values()
    ):
        return checkpoint

    raise ValueError("The checkpoint does not contain model weights.")


def clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        cleaned[key] = value
    return cleaned


def checkpoint_normalization(checkpoint, fallback):
    if not isinstance(checkpoint, dict):
        return fallback

    required = ("x_min", "x_max", "c_min", "c_max", "v_min", "v_max")
    if all(key in checkpoint for key in required):
        return {
            key: np.asarray(checkpoint[key], dtype=np.float32)
            for key in required
        }

    if all(key in checkpoint for key in ("x_min", "x_max", "y_min", "y_max")):
        y_min = np.asarray(checkpoint["y_min"], dtype=np.float32)
        y_max = np.asarray(checkpoint["y_max"], dtype=np.float32)
        if y_min.size == 8 and y_max.size == 8:
            return {
                "x_min": np.asarray(checkpoint["x_min"], dtype=np.float32),
                "x_max": np.asarray(checkpoint["x_max"], dtype=np.float32),
                "c_min": y_min[:6],
                "c_max": y_max[:6],
                "v_min": y_min[6:],
                "v_max": y_max[6:],
            }

    return fallback


def print_metrics(title, metrics, unit=""):
    print(f"\n{title}")
    print(f"  MAE: {metrics['MAE']:.6f}{unit}")
    print(f"  R2 : {metrics['R2']:.6f}")
    print(f"  Acc: {metrics['Acc']:.2f}%")


def main(
    default_model="best_unified_pinn_model11.pth",
    default_output="single_unified_model_metrics.csv",
    model_label="Unified model",
):
    parser = argparse.ArgumentParser(
        description=(
            "Test one UnifiedSelfConsistentNet checkpoint on the "
            "validation split."
        )
    )
    parser.add_argument(
        "--model",
        default=default_model,
    )
    parser.add_argument("--excel", default="pa_edit_22751_without_TestA.xlsx")
    parser.add_argument(
        "--stiff-dir",
        default="dataset/stiffness matrix Without A",
    )
    parser.add_argument(
        "--velocity-dir",
        default="dataset/Equivalent density and phase velocity Without A",
    )
    parser.add_argument("--split", type=float, default=0.85)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--theta", type=float, default=60.0)
    parser.add_argument(
        "--out",
        default=default_output,
    )
    args = parser.parse_args()

    import torch

    base_dir = Path(__file__).resolve().parent
    model_path = Path(args.model)
    excel_path = Path(args.excel)
    stiffness_dir = Path(args.stiff_dir)
    velocity_dir = Path(args.velocity_dir)

    if not model_path.is_absolute():
        model_path = base_dir / model_path
    if not excel_path.is_absolute():
        excel_path = base_dir / excel_path
    if not stiffness_dir.is_absolute():
        stiffness_dir = base_dir / stiffness_dir
    if not velocity_dir.is_absolute():
        velocity_dir = base_dir / velocity_dir

    for path in (
        model_path,
        excel_path,
        stiffness_dir,
        velocity_dir,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    x_raw, c_raw, v_raw, rho = load_dataset(
        excel_path,
        stiffness_dir,
        velocity_dir,
    )

    fallback_normalization = {
        "x_min": x_raw.min(axis=0),
        "x_max": x_raw.max(axis=0),
        "c_min": c_raw.min(axis=0),
        "c_max": c_raw.max(axis=0),
        "v_min": v_raw.min(axis=0),
        "v_max": v_raw.max(axis=0),
    }

    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)

    normalization = checkpoint_normalization(
        checkpoint,
        fallback_normalization,
    )
    state_dict = clean_state_dict(extract_state_dict(checkpoint))

    network_class, solver_class = build_torch_components()
    model = network_class().to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    solver = solver_class(theta_deg=args.theta).to(device)

    x_normalized = (
        (x_raw - normalization["x_min"])
        / (
            normalization["x_max"]
            - normalization["x_min"]
            + 1e-10
        )
    )
    split_index = int(len(x_normalized) * args.split)
    x_test = torch.from_numpy(x_normalized[split_index:]).float()
    c_true = c_raw[split_index:]
    v_true = np.sort(v_raw[split_index:], axis=1)
    rho_test = rho[split_index:]

    predicted_c = []
    predicted_v = []
    with torch.no_grad():
        for start in range(0, len(x_test), args.batch_size):
            batch_x = x_test[start : start + args.batch_size].to(device)
            batch_c, batch_v = model(batch_x)
            predicted_c.append(batch_c.cpu().numpy())
            predicted_v.append(batch_v.cpu().numpy())

    predicted_c = np.concatenate(predicted_c, axis=0)
    predicted_v = np.concatenate(predicted_v, axis=0)
    predicted_c = (
        predicted_c
        * (normalization["c_max"] - normalization["c_min"])
        + normalization["c_min"]
    )
    predicted_v = (
        predicted_v
        * (normalization["v_max"] - normalization["v_min"])
        + normalization["v_min"]
    )
    predicted_v = np.sort(predicted_v, axis=1)

    with torch.no_grad():
        physical_v = solver(
            torch.from_numpy(predicted_c).float().to(device),
            torch.from_numpy(rho_test).float().to(device),
        ).cpu().numpy()
    # 确保第0列为较小的cT，第1列为较大的cL
    predicted_v = np.sort(predicted_v, axis=1)
    physical_v = np.sort(physical_v, axis=1)
    v_true = np.sort(v_true, axis=1)

    # 当前测试样本对应的原始几何参数
    x_test_raw = x_raw[split_index:]
    rho_flat = rho_test.reshape(-1)

    # 导出全部逐样本预测结果
    prediction_df = pd.DataFrame({
        "sample_id": np.arange(split_index + 1, len(x_raw) + 1),
        "a": x_test_raw[:, 0],
        "t": x_test_raw[:, 1],
        "m": x_test_raw[:, 2],
        "rho_eff": rho_flat,

        "FEM_cT": v_true[:, 0],
        "FEM_cL": v_true[:, 1],

        "pred_cT": predicted_v[:, 0],
        "pred_cL": predicted_v[:, 1],

        "physical_cT": physical_v[:, 0],
        "physical_cL": physical_v[:, 1],
    })

    prediction_df.to_csv(
        "all_sample_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n已保存全部预测结果：all_sample_predictions.csv")

    def find_target_samples(
            data,
            target_cL,
            target_rho,
            label,
            tolerance_cL=20.0,
            tolerance_rho=20.0,
            top_k=20,
    ):
        result = data.copy()

        result["cL_error"] = (
                result["pred_cL"] - target_cL
        ).abs()

        result["rho_error"] = (
                result["rho_eff"] - target_rho
        ).abs()

        # 对速度误差和密度误差进行尺度归一化
        result["target_distance"] = np.sqrt(
            (result["cL_error"] / tolerance_cL) ** 2
            + (result["rho_error"] / tolerance_rho) ** 2
        )

        # 优先寻找同时处于允许误差内的样本
        matched = result[
            (result["cL_error"] <= tolerance_cL)
            & (result["rho_error"] <= tolerance_rho)
            ].copy()

        if matched.empty:
            print(
                f"\n目标{label}没有同时满足误差范围的样本，"
                f"输出距离最近的{top_k}个样本。"
            )
            matched = result.nsmallest(
                top_k, "target_distance"
            )
        else:
            matched = matched.sort_values(
                "target_distance"
            ).head(top_k)

        output_name = f"target_{label}.csv"
        matched.to_csv(
            output_name,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"\n目标{label}：")
        print(
            matched[
                [
                    "sample_id",
                    "a",
                    "t",
                    "m",
                    "rho_eff",
                    "pred_cT",
                    "pred_cL",
                    "physical_cL",
                    "cL_error",
                    "rho_error",
                    "target_distance",
                ]
            ].to_string(index=False)
        )

        print(f"已保存：{output_name}")

    # 目标1：cL=1500 m/s，rho=1000 kg/m³
    find_target_samples(
        prediction_df,
        target_cL=1500.0,
        target_rho=1000.0,
        label="cL1500_rho1000",
    )

    # 目标2：cL=750 m/s，rho=2000 kg/m³
    find_target_samples(
        prediction_df,
        target_cL=750.0,
        target_rho=2000.0,
        label="cL750_rho2000",
    )
    stiffness_metrics = calculate_metrics(predicted_c, c_true)
    direct_metrics = calculate_metrics(predicted_v, v_true)
    physical_metrics = calculate_metrics(physical_v, v_true)
    self_metrics = calculate_metrics(physical_v, predicted_v)
    low_metrics = calculate_metrics(predicted_v[:, 0], v_true[:, 0])
    high_metrics = calculate_metrics(predicted_v[:, 1], v_true[:, 1])

    print(f"Device: {device}")
    print(f"Model: {model_label}")
    print(f"Checkpoint: {model_path}")
    print(f"Test samples: {len(x_test)}")
    print_metrics("Stiffness prediction", stiffness_metrics, " GPa")
    print_metrics("Direct velocity prediction", direct_metrics, " m/s")
    print_metrics("Low-velocity branch", low_metrics, " m/s")
    print_metrics("High-velocity branch", high_metrics, " m/s")
    print_metrics(
        "Physical reconstruction vs. FEM velocity",
        physical_metrics,
        " m/s",
    )
    print_metrics(
        "Self-consistency: physical vs. direct velocity",
        self_metrics,
        " m/s",
    )

    result = {
        "Model": model_label,
        "Checkpoint": model_path.name,
        "Samples": len(x_test),
        "C MAE (GPa)": stiffness_metrics["MAE"],
        "C R2": stiffness_metrics["R2"],
        "C Acc (%)": stiffness_metrics["Acc"],
        "Direct V MAE (m/s)": direct_metrics["MAE"],
        "Direct V R2": direct_metrics["R2"],
        "Direct V Acc (%)": direct_metrics["Acc"],
        "Physical V MAE (m/s)": physical_metrics["MAE"],
        "Physical V R2": physical_metrics["R2"],
        "Physical V Acc (%)": physical_metrics["Acc"],
        "Self MAE (m/s)": self_metrics["MAE"],
        "Self R2": self_metrics["R2"],
        "Self Acc (%)": self_metrics["Acc"],
    }
    output_path = Path(args.out)
    if not output_path.is_absolute():
        output_path = base_dir / output_path
    pd.DataFrame([result]).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
