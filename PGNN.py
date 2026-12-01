import torch
import torch.nn as nn
import torch.utils.data as Data
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import math
from torch.optim.lr_scheduler import CosineAnnealingLR

# 开启性能优化
torch.backends.cudnn.benchmark = True


# ==============================
# 1. 基础辅助组件
# ==============================
class UnsqueezeLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x): return x.unsqueeze(self.dim)


# ==============================
# 2. 物理方程推导引擎
# ==============================
class ChristoffelSolver(nn.Module):
    def __init__(self, theta_deg=60.0):
        super().__init__()
        theta = math.radians(theta_deg)
        self.nx = math.cos(theta)
        self.ny = math.sin(theta)

    def forward(self, C_gpa, rho):
        C = C_gpa.double() * 1e9
        rho = rho.double().squeeze()
        c11, c12, c13 = C[:, 0], C[:, 1], C[:, 2]
        c22, c23, c33 = C[:, 3], C[:, 4], C[:, 5]
        g11 = c11 * self.nx ** 2 + c33 * self.ny ** 2
        g12 = (c12 + c33) * self.nx * self.ny
        g22 = c33 * self.nx ** 2 + c22 * self.ny ** 2
        trace = g11 + g22
        disc = torch.sqrt(torch.clamp((g11 - g22) ** 2 + 4 * g12 ** 2, min=1e-12))
        lam1, lam2 = (trace + disc) / 2.0, (trace - disc) / 2.0
        v1, v2 = torch.sqrt(F.relu(lam1 / rho) + 1e-6), torch.sqrt(F.relu(lam2 / rho) + 1e-6)
        v_stacked = torch.stack([v1, v2], dim=1)
        v_sorted, _ = torch.sort(v_stacked, dim=1, descending=False)
        return v_sorted.float()


# ==============================
# 3. 核心网络架构
# ==============================
class MultiScaleFourier(nn.Module):
    def __init__(self, in_dim=3, out_dim=192):
        super().__init__()
        self.scales = [1.0, 2.5, 5.0, 10.0, 25.0, 50.0]
        feat_per_scale = out_dim // (len(self.scales) * 2)
        self.B = nn.ParameterList(
            [nn.Parameter(torch.randn(in_dim, feat_per_scale) * s, requires_grad=False) for s in self.scales])

    def forward(self, x):
        outs = []
        for b in self.B:
            proj = torch.matmul(x, b) * 2 * math.pi
            outs.extend([torch.sin(proj), torch.cos(proj)])
        return torch.cat(outs, dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(in_ch, out_ch, 3, padding=1), nn.BatchNorm1d(out_ch), nn.SiLU(),
                                  nn.Conv1d(out_ch, out_ch, 3, padding=1), nn.BatchNorm1d(out_ch))
        self.res_scale, self.shortcut = nn.Parameter(torch.ones(1) * 0.1), nn.Sequential(nn.Conv1d(in_ch, out_ch, 1),
                                                                                         nn.BatchNorm1d(
                                                                                             out_ch)) if in_ch != out_ch else nn.Identity()

    def forward(self, x): return F.silu(self.shortcut(x) + self.res_scale * self.conv(x))


class UnifiedSelfConsistentNet(nn.Module):
    def __init__(self, in_dim=3):
        super().__init__()
        self.encoding, self.backbone = MultiScaleFourier(in_dim, 192), nn.Sequential(nn.Linear(192, 512),
                                                                                     UnsqueezeLayer(2),
                                                                                     ResidualBlock(512, 1024),
                                                                                     ResidualBlock(1024, 1024),
                                                                                     nn.AdaptiveAvgPool1d(1),
                                                                                     nn.Flatten())
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=192, nhead=16, dim_feedforward=1024, batch_first=True,
                                       activation='gelu'), num_layers=4)
        self.fusion = nn.Linear(1024 + 192, 1024)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(1024, 512), nn.SiLU(), nn.Linear(512, 256), nn.SiLU(),
                                                  nn.Linear(256, 1), nn.Sigmoid()) for _ in range(8)])

    def forward(self, x):
        x_enc = self.encoding(x)
        c_feat, t_feat = self.backbone(x_enc), self.transformer(x_enc.unsqueeze(1)).squeeze(1)
        fused = self.fusion(torch.cat([c_feat, t_feat], dim=1))
        out = torch.cat([h(fused) for h in self.heads], dim=1)
        return out[:, :6], out[:, 6:]


class TripleSelfConsistentLoss(nn.Module):
    def __init__(self, y_min, y_max, v_min, v_max):
        super().__init__()
        self.solver = ChristoffelSolver(theta_deg=60.0)
        for name, val in zip(['y_min', 'y_max', 'v_min', 'v_max'], [y_min, y_max, v_min, v_max]): self.register_buffer(
            name, torch.FloatTensor(val))
        self.register_buffer('c_weights', torch.tensor([1.0, 1.2, 15.0, 1.0, 15.0, 2.0]))

    def forward(self, p_C, t_C, p_v, t_v, rho, phys_w):
        err_C = torch.abs(p_C - t_C) / (torch.abs(t_C) + 1e-4) * self.c_weights
        loss_C = torch.mean(F.smooth_l1_loss(err_C, torch.zeros_like(err_C), beta=0.01))
        err_v = torch.abs(p_v - t_v) / (torch.abs(t_v) + 1e-4)
        loss_v = torch.mean(F.smooth_l1_loss(err_v, torch.zeros_like(err_v), beta=0.01))
        v_calc = self.solver(p_C * (self.y_max - self.y_min) + self.y_min, rho)
        v_pred_s, _ = torch.sort(p_v * (self.v_max - self.v_min) + self.v_min, dim=1)
        err_self = torch.abs(v_calc - v_pred_s) / (torch.abs(v_pred_s) + 1e-6)
        loss_self = torch.mean(F.smooth_l1_loss(err_self, torch.zeros_like(err_self), beta=0.01))
        return loss_C + loss_v + phys_w * loss_self

# ==============================
# 5. 数据读取
# ==============================
def parse_s(p):
    d = np.loadtxt(p, comments='%')
    return [d[0, 1], (d[0, 2] + d[1, 1]) / 2, (d[0, 3] + d[2, 1]) / 2, d[1, 2], (d[1, 3] + d[2, 2]) / 2, d[2, 3]]


def parse_v(p):
    d = np.loadtxt(p, comments='%')
    return [d[0, 2], d[1, 2]], d[0, 3]


def get_norm_params():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_excel(os.path.join(current_dir, "pa_edit_22751_without_TestA.xlsx"))
    x_raw, dir_s, dir_v = df.iloc[:, :3].values.astype(np.float32), os.path.join(current_dir,
                                                                                 "dataset/stiffness matrix Without A"), os.path.join(
        current_dir, "dataset/Equivalent density and phase velocity Without A")
    ys, yv_vel, yv_rho = [], [], []
    for i in range(1, len(x_raw) + 1):
        ys.append(parse_s(os.path.join(dir_s, f"{i}.txt")))
        vels, rho = parse_v(os.path.join(dir_v, f"{i}.txt"))
        yv_vel.append(vels);
        yv_rho.append(rho)
    ys_g, yv_v, yv_r = np.array(ys) / 1e9, np.array(yv_vel), np.array(yv_rho)
    return x_raw, ys_g, yv_v, yv_r, x_raw.min(0), x_raw.max(0), ys_g.min(0), ys_g.max(0), yv_v.min(0), yv_v.max(0)


# ==============================
# 6. 训练引擎
# ==============================
def train():
    xn, sn, vn, rho, xmin, xmax, ymin, ymax, vmin, vmax = get_norm_params()
    xn_n, sn_n, vn_n = (xn - xmin) / (xmax - xmin + 1e-10), (sn - ymin) / (ymax - ymin + 1e-10), (vn - vmin) / (
                vmax - vmin + 1e-10)
    split = int(len(xn_n) * 0.85)
    device = torch.device("cuda")

    xn_t, sn_t, vn_t, rho_t = torch.FloatTensor(xn_n).to(device), torch.FloatTensor(sn_n).to(device), torch.FloatTensor(
        vn_n).to(device), torch.FloatTensor(rho.reshape(-1, 1)).to(device)
    train_loader = Data.DataLoader(Data.TensorDataset(xn_t[:split], sn_t[:split], vn_t[:split], rho_t[:split]),
                                   batch_size=512, shuffle=True)
    val_loader = Data.DataLoader(Data.TensorDataset(xn_t[split:], sn_t[split:], vn_t[split:], rho_t[split:]),
                                 batch_size=512)

    model = UnifiedSelfConsistentNet().to(device)
    criterion = TripleSelfConsistentLoss(ymin, ymax, vmin, vmax).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler, scaler, best_phys_acc = CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-6), torch.amp.GradScaler(
        'cuda'), 0

    print(f"\n--- PINN 稳妥收敛版 | 撤销热重启 | 平滑下降 | 设备: {device} ---")

    for epoch in range(1000):
        model.train()
        p_w = 0.5 * min(1.0, (epoch - 50) / 100.0) if epoch > 50 else 0.0
        train_loss = 0
        for bx, bs, bv, brho in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                ps, pv = model(bx);
                loss = criterion(ps, bs, pv, bv, brho, p_w)
            scaler.scale(loss).backward();
            scaler.step(optimizer);
            scaler.update();
            train_loss += loss.item()
        scheduler.step()

        if (epoch + 1) % 20 == 0 or epoch == 0:
            model.eval()
            acc_c_l, acc_v_l, acc_p_l = [], [], []
            with torch.no_grad():
                for bx, bs, bv, brho in val_loader:
                    ps, pv = model(bx)
                    acc_c_l.append((1.0 - torch.clamp(torch.abs(ps - bs) / (bs + 1e-4), 0, 1)).mean(dim=1))
                    acc_v_l.append((1.0 - torch.clamp(torch.abs(pv - bv) / (bv + 1e-4), 0, 1)).mean(dim=1))
                    v_c = criterion.solver(ps * (criterion.y_max - criterion.y_min) + criterion.y_min, brho)
                    v_t, _ = torch.sort(bv * (criterion.v_max - criterion.v_min) + criterion.v_min, dim=1)
                    acc_p_l.append((1.0 - torch.clamp(torch.abs(v_c - v_t) / (v_t + 1e-6), 0, 1)).mean(dim=1))
            f_c, f_v, f_p = torch.cat(acc_c_l).mean().item() * 100, torch.cat(acc_v_l).mean().item() * 100, torch.cat(
                acc_p_l).mean().item() * 100
            print(
                f"Epoch {epoch + 1:4d} | Loss: {train_loss / len(train_loader):.6f} | 矩阵Acc: {f_c:.2f}% | 速度Acc: {f_v:.2f}% | 自洽Acc: {f_p:.2f}% | LR: {optimizer.param_groups[0]['lr']:.1e}")
            if f_p > best_phys_acc and epoch > 100: best_phys_acc = f_p; torch.save(model.state_dict(),
                                                                                    "best_unified_pinn_model11.pth")

  # --- 阶段 2: L-BFGS 重锤冲刺 ---
    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=40, history_size=20,
                                        line_search_fn="strong_wolfe")
    lbfgs_loader = Data.DataLoader(Data.TensorDataset(xn_t[:split], sn_t[:split], vn_t[:split], rho_t[:split]),
                                   batch_size=2048, shuffle=False)

    for i in range(15):
        l_loss = 0
        for bx, bs, bv, brho in lbfgs_loader:
            def closure():
                optimizer_lbfgs.zero_grad();
                ps, pv = model(bx);
                loss = criterion(ps, bs, pv, bv, brho, 5.0);
                loss.backward();
                return loss

            l_loss += optimizer_lbfgs.step(closure).item()

        model.eval()
        with torch.no_grad():
            ps, pv = model(xn_t[split:])
            acc_c = (1.0 - torch.clamp(torch.abs(ps - sn_t[split:]) / (sn_t[split:] + 1e-4), 0, 1)).mean().item() * 100
            acc_v = (1.0 - torch.clamp(torch.abs(pv - vn_t[split:]) / (vn_t[split:] + 1e-4), 0, 1)).mean().item() * 100
            v_c = criterion.solver(ps * (criterion.y_max - criterion.y_min) + criterion.y_min, rho_t[split:])
            v_t, _ = torch.sort(pv * (criterion.v_max - criterion.v_min) + criterion.v_min, dim=1)
            f_p = (1.0 - torch.clamp(torch.abs(v_c - v_t) / (v_t + 1e-6), 0, 1)).mean().item() * 100

        print(
            f"Epoch {1001 + i:4d} | Loss: {l_loss / len(lbfgs_loader):.6f} | 矩阵Acc: {acc_c:.2f}% | 速度Acc: {acc_v:.2f}% | 自洽Acc: {f_p:.2f}% | LR: L-BFGS")
        if f_p > best_phys_acc: best_phys_acc = f_p; torch.save(model.state_dict(), "best_unified_pinn_model11.pth")


if __name__ == "__main__": train()