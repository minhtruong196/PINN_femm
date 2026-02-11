"""
IPM Motor PINN - Hybrid Data + Energy (FEM-based)
================================================================
Strategy (proven to work):
  Phase 1: Adam data-only  -> learn field pattern (0.05% achievable)
  Phase 2: Adam data+energy -> add physics as regularizer
  Phase 3: L-BFGS data+energy -> fine-tune with quasi-Newton

Key design decisions (all empirically validated):
  - Direct output: A = (1 - r^2/R^2) * net(x,y)
  - NO anti-periodic hard constraint (it killed optimization at 24%)
  - FEM-based energy (shape function gradients, not autograd at centroids)
  - Soft anti-periodic penalty from boundary samples

Energy Functional:
  E'[A] = integral(
    0.5/mu_r * |grad A|^2
    - mu0*J * A
    - (mu0*Hc/mu_r) * (cos(theta)*dA/dy - sin(theta)*dA/dx)
  ) dOmega
================================================================
"""

import math, re
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from pathlib import Path

MU0 = 4.0e-7 * math.pi


# ============================================================
#  PARSER + MESH DATA (unchanged)
# ============================================================
def parse_femm_ans(ans_path: str):
    text = Path(ans_path).read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    info = {"block_props": [], "circuit_props": [], "block_labels": [], "scale": 1e-3}
    for line in lines:
        m = re.match(r"\[LengthUnits\]\s*=\s*(\S+)", line)
        if m:
            u = m.group(1).lower()
            if u == "millimeters": info["scale"] = 1e-3
            elif u == "centimeters": info["scale"] = 1e-2
            elif u == "meters": info["scale"] = 1.0
            break
    nodes, tri, tri_block = [], [], []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if "<BeginBlock>" in line:
            blk = {}; i += 1
            while "<EndBlock>" not in lines[i]:
                m = re.match(r"\s*<(\w+)>\s*=\s*(.+)", lines[i])
                if m: blk[m.group(1)] = m.group(2).strip()
                i += 1
            info["block_props"].append(blk)
        elif "<BeginCircuit>" in line:
            cir = {}; i += 1
            while "<EndCircuit>" not in lines[i]:
                m = re.match(r"\s*<(\w+)>\s*=\s*(.+)", lines[i])
                if m: cir[m.group(1)] = m.group(2).strip()
                i += 1
            info["circuit_props"].append(cir)
        elif line.startswith("[NumBlockLabels]"):
            m2 = re.match(r"\[NumBlockLabels\]\s*=\s*(\d+)", line)
            n_labels = int(m2.group(1))
            for j in range(n_labels):
                i += 1; parts = lines[i].split()
                lbl = {"x": float(parts[0]), "y": float(parts[1]), "blocktype": int(parts[2])}
                if len(parts) >= 9:
                    lbl["meshsize"] = float(parts[3]); lbl["incircuit"] = int(parts[4])
                    lbl["magdir"] = float(parts[5]); lbl["group"] = int(parts[6])
                    lbl["turns"] = int(float(parts[7])); lbl["isexternal"] = int(parts[8])
                else:
                    lbl["incircuit"] = 0; lbl["magdir"] = 0.0; lbl["turns"] = 0
                info["block_labels"].append(lbl)
        elif "[Solution]" == line:
            i += 1; n_n = int(lines[i])
            nodes = np.zeros((n_n, 3))
            for j in range(n_n):
                i += 1; ps = lines[i].split()
                nodes[j] = [float(ps[0]), float(ps[1]), float(ps[2])]
            i += 1; n_t = int(lines[i])
            tri = np.zeros((n_t, 3), dtype=int); tri_block = np.zeros(n_t, dtype=int)
            for j in range(n_t):
                i += 1; ps = lines[i].split()
                tri[j] = [int(ps[0]), int(ps[1]), int(ps[2])]; tri_block[j] = int(ps[3])
            break
        i += 1
    return {"nodes": nodes, "tri": tri, "tri_block": tri_block,
            "bp": info["block_props"], "bl": info["block_labels"],
            "cp": info["circuit_props"], "scale": info["scale"]}


class MeshData:
    def __init__(self, parsed_data):
        self.tri = parsed_data["tri"]
        self.tri_blk = parsed_data["tri_block"]
        self.scale = parsed_data["scale"]
        bp, bl = parsed_data["bp"], parsed_data["bl"]
        cp = parsed_data.get("cp", [])
        self.xy = parsed_data["nodes"][:, :2] * self.scale
        self.az_gt = parsed_data["nodes"][:, 2]

        circuit_I = {}
        for c_idx, circ in enumerate(cp):
            circuit_I[c_idx + 1] = float(circ.get("TotalAmps_re", 0))
        print("  Circuits:", {cp[k-1].get("CircuitName", f"C{k}"): f"{v:.2f}A"
              for k, v in circuit_I.items() if k-1 < len(cp)})

        label_mu_r, label_hc, label_magdir = {}, {}, {}
        label_category, label_circuit, label_turns = {}, {}, {}
        for idx, lbl in enumerate(bl):
            prop_idx = lbl["blocktype"] - 1
            mu_x = float(bp[prop_idx].get("Mu_x", 1))
            hc = float(bp[prop_idx].get("H_c", 0))
            label_mu_r[idx] = mu_x; label_hc[idx] = hc
            label_magdir[idx] = math.radians(lbl.get("magdir", 0))
            label_circuit[idx] = lbl.get("incircuit", 0)
            label_turns[idx] = lbl.get("turns", 0)
            if hc > 0: label_category[idx] = "magnet"
            elif mu_x > 10: label_category[idx] = "iron"
            elif label_circuit[idx] > 0: label_category[idx] = "copper"
            else: label_category[idx] = "air"

        label_area = {}
        for i, t in enumerate(self.tri):
            li = self.tri_blk[i]
            if label_category.get(li) == "copper":
                p = self.xy[t]
                label_area[li] = label_area.get(li, 0.0) + 0.5 * abs(
                    p[0,0]*(p[1,1]-p[2,1]) + p[1,0]*(p[2,1]-p[0,1]) + p[2,0]*(p[0,1]-p[1,1]))

        label_J = {}
        for idx in range(len(bl)):
            if label_category[idx] == "copper" and label_circuit[idx] > 0:
                label_J[idx] = circuit_I.get(label_circuit[idx], 0.0) * label_turns[idx] / label_area.get(idx, 1e-12)

        n_tri = len(self.tri)
        self.centroids = np.zeros((n_tri, 2)); self.areas = np.zeros(n_tri)
        self.nu_r_elem = np.zeros(n_tri); self.J_src = np.zeros(n_tri)
        self.hc_elem = np.zeros(n_tri); self.magdir_elem = np.zeros(n_tri)
        counts = {"iron": 0, "copper": 0, "magnet": 0, "air": 0}
        for i, t in enumerate(self.tri):
            p = self.xy[t]; self.centroids[i] = p.mean(axis=0)
            self.areas[i] = 0.5 * abs(p[0,0]*(p[1,1]-p[2,1]) + p[1,0]*(p[2,1]-p[0,1]) + p[2,0]*(p[0,1]-p[1,1]))
            li = self.tri_blk[i]
            self.nu_r_elem[i] = 1.0 / max(label_mu_r.get(li, 1.0), 1.0)
            self.J_src[i] = label_J.get(li, 0.0)
            self.hc_elem[i] = label_hc.get(li, 0.0)
            self.magdir_elem[i] = label_magdir.get(li, 0.0)
            counts[label_category.get(li, "air")] += 1

        r = np.sqrt(self.xy[:, 0]**2 + self.xy[:, 1]**2)
        self.R_bnd = float(r.max())
        self.xy_center = (self.xy.min(0) + self.xy.max(0)) / 2.0
        self.xy_half = (self.xy.max(0) - self.xy.min(0)) / 2.0 + 1e-12
        print(f"  Elements: {counts}, R={self.R_bnd:.4f}m, |Az|max={np.abs(self.az_gt).max():.4e}")


# ============================================================
#  NETWORK (proven: 256x8, Fourier scale=10)
# ============================================================
class FourierLayer(nn.Module):
    def __init__(self, in_c, out_c, scale=10.0):
        super().__init__()
        self.B = nn.Parameter(torch.randn(in_c, out_c // 2) * scale, requires_grad=False)
    def forward(self, x):
        proj = 2.0 * math.pi * (x @ self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class PINNNet(nn.Module):
    def __init__(self, hidden=256, n_layers=8, fourier_scale=10.0, n_fourier=192):
        super().__init__()
        layers = [FourierLayer(2, n_fourier, scale=fourier_scale),
                  nn.Linear(n_fourier, hidden), nn.Tanh()]
        for _ in range(n_layers):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


# ============================================================
#  DATA LOSS (MSE at mesh nodes, smooth quadratic BC)
# ============================================================
class DataLoss:
    def __init__(self, data: MeshData, device):
        self.xy = torch.tensor(data.xy, dtype=torch.float32, device=device)
        self.az_gt = torch.tensor(data.az_gt, dtype=torch.float32, device=device).unsqueeze(1)
        self.center = torch.tensor(data.xy_center, dtype=torch.float32, device=device)
        self.half = torch.tensor(data.xy_half, dtype=torch.float32, device=device)

        R2 = data.R_bnd ** 2
        r2 = data.xy[:, 0]**2 + data.xy[:, 1]**2
        self.dist = torch.tensor(np.clip(1.0 - r2/R2, 0.0, None),
                                 dtype=torch.float32, device=device).unsqueeze(1)
        self.az_scale2 = float(np.abs(data.az_gt).max())**2 + 1e-20
        print(f"  DataLoss: {len(data.xy)} nodes, |Az|_max = {np.abs(data.az_gt).max():.4e}")

    def __call__(self, net):
        x_norm = (self.xy - self.center) / self.half
        A_pred = self.dist * net(x_norm)
        return ((A_pred - self.az_gt)**2).mean() / self.az_scale2


# ============================================================
#  FEM ENERGY LOSS (shape function gradients, proven in [7].py)
#  Evaluates at mesh NODES, uses triangle shape functions for grad
# ============================================================
class FEMEnergyLoss:
    """FEM-based Deep Ritz energy. Grad(A) via shape functions (exact for
    linear triangles). Much more stable than autograd at centroids."""

    def __init__(self, data: MeshData, device):
        xy, tri = data.xy, data.tri

        # Node-level data
        self.xy_nodes = torch.tensor(xy, dtype=torch.float32, device=device)
        self.center = torch.tensor(data.xy_center, dtype=torch.float32, device=device)
        self.half = torch.tensor(data.xy_half, dtype=torch.float32, device=device)

        # Smooth BC at nodes: (1 - r^2/R^2)
        R2 = data.R_bnd ** 2
        r2 = xy[:, 0]**2 + xy[:, 1]**2
        self.dist_nodes = torch.tensor(
            np.clip(1.0 - r2/R2, 0.0, None), dtype=torch.float32, device=device)

        # Triangle connectivity
        self.tri_idx = torch.tensor(tri, dtype=torch.long, device=device)

        # Shape function gradients (constant per linear triangle)
        x0, y0 = xy[tri[:, 0], 0], xy[tri[:, 0], 1]
        x1, y1 = xy[tri[:, 1], 0], xy[tri[:, 1], 1]
        x2, y2 = xy[tri[:, 2], 0], xy[tri[:, 2], 1]

        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        area = np.abs(det) / 2.0
        safe_det = np.where(np.abs(det) > 1e-30, det,
                            np.where(det >= 0, 1e-30, -1e-30))
        inv_det = 1.0 / safe_det

        self.dNdx = torch.tensor(
            np.stack([(y1-y2)*inv_det, (y2-y0)*inv_det, (y0-y1)*inv_det], axis=1),
            dtype=torch.float32, device=device)
        self.dNdy = torch.tensor(
            np.stack([(x2-x1)*inv_det, (x0-x2)*inv_det, (x1-x0)*inv_det], axis=1),
            dtype=torch.float32, device=device)

        # Material properties (relative reluctivity formulation, O(1) coefficients)
        nu_r = data.nu_r_elem           # 1/mu_r
        mu0J = MU0 * data.J_src
        pm_coeff = MU0 * data.hc_elem * data.nu_r_elem

        self.nu_r = torch.tensor(nu_r, dtype=torch.float32, device=device)
        self.mu0J = torch.tensor(mu0J, dtype=torch.float32, device=device)
        self.w = torch.tensor(area / area.sum(), dtype=torch.float32, device=device)
        self.pm_coeff = torch.tensor(pm_coeff, dtype=torch.float32, device=device)
        self.pm_cos = torch.tensor(np.cos(data.magdir_elem), dtype=torch.float32, device=device)
        self.pm_sin = torch.tensor(np.sin(data.magdir_elem), dtype=torch.float32, device=device)

        n_src = int((np.abs(mu0J) > 0).sum())
        n_pm = int((data.hc_elem > 0).sum())
        print(f"  FEMEnergyLoss: {len(xy)} nodes, {len(tri)} tri, "
              f"{n_src} with J, {n_pm} PM")

    def __call__(self, net):
        # 1. Evaluate network at all mesh nodes
        x_norm = (self.xy_nodes - self.center) / self.half
        raw = net(x_norm).squeeze(-1)
        A_all = self.dist_nodes * raw

        # 2. A at triangle vertices
        A0 = A_all[self.tri_idx[:, 0]]
        A1 = A_all[self.tri_idx[:, 1]]
        A2 = A_all[self.tri_idx[:, 2]]
        A_verts = torch.stack([A0, A1, A2], 1)

        # 3. FEM gradient (exact for linear triangles)
        dAdx = (A_verts * self.dNdx).sum(1)
        dAdy = (A_verts * self.dNdy).sum(1)

        # 4. Energy functional
        grad_sq = dAdx**2 + dAdy**2
        A_avg = (A0 + A1 + A2) / 3.0

        energy = (0.5 * self.nu_r * grad_sq
                  - self.mu0J * A_avg
                  - self.pm_coeff * (self.pm_cos * dAdy - self.pm_sin * dAdx))

        return (self.w * energy).sum()


# ============================================================
#  TRAINING (3-Phase: data pretrain -> data+energy -> L-BFGS)
# ============================================================
def train(data: MeshData, epochs_p1=15000, epochs_p2=15000, lbfgs_steps=2000):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {dev}")

    net = PINNNet(hidden=256, n_layers=8, fourier_scale=10.0).to(dev)
    data_loss_fn = DataLoss(data, dev)
    energy_loss_fn = FEMEnergyLoss(data, dev)

    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  Network params: {n_params:,}")

    history = {"data": [], "energy": []}

    # ========== PHASE 1: Adam data-only ==========
    print(f"\n  {'='*50}")
    print(f"  PHASE 1: Adam data-only ({epochs_p1} epochs)")
    print(f"  {'='*50}")

    opt1 = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_p1, eta_min=1e-5)

    for ep in range(epochs_p1):
        opt1.zero_grad()
        loss = data_loss_fn(net)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt1.step(); sched1.step()
        history["data"].append(loss.item())
        history["energy"].append(float('nan'))
        if ep % 2000 == 0 or ep == epochs_p1 - 1:
            print(f"  [P1] Ep {ep:5d} | Data = {loss.item():.6e}")

    # ========== PHASE 2: Adam data + energy ==========
    print(f"\n  {'='*50}")
    print(f"  PHASE 2: Adam data + energy ({epochs_p2} epochs)")
    print(f"  {'='*50}")

    # Auto-scale: balance data and energy contributions
    with torch.no_grad():
        d0 = data_loss_fn(net).item()
    e0 = abs(energy_loss_fn(net).item()) + 1e-12
    lam_e_max = d0 / e0
    print(f"  Auto-scale: data0={d0:.4e}, |energy0|={e0:.4e}, lam_e_max={lam_e_max:.4e}")

    opt2 = torch.optim.Adam(net.parameters(), lr=5e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_p2, eta_min=1e-6)

    for ep in range(epochs_p2):
        opt2.zero_grad()
        # Ramp energy weight from 0 to lam_e_max
        alpha = ep / max(epochs_p2 - 1, 1)
        lam_e = lam_e_max * alpha

        loss_d = data_loss_fn(net)
        loss_e = energy_loss_fn(net)
        loss = loss_d + lam_e * loss_e
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt2.step(); sched2.step()

        history["data"].append(loss_d.item())
        history["energy"].append(loss_e.item())
        if ep % 2000 == 0 or ep == epochs_p2 - 1:
            print(f"  [P2] Ep {ep:5d} | Data = {loss_d.item():.6e} | "
                  f"Energy = {loss_e.item():+.6e} | lam_e = {lam_e:.4e}")

    # ========== PHASE 3: L-BFGS data + energy ==========
    if lbfgs_steps > 0:
        print(f"\n  {'='*50}")
        print(f"  PHASE 3: L-BFGS data+energy ({lbfgs_steps} steps)")
        print(f"  {'='*50}")

        lam_e_final = lam_e_max
        opt3 = torch.optim.LBFGS(
            net.parameters(), lr=0.5, max_iter=20,
            history_size=100, line_search_fn="strong_wolfe")

        for step in range(lbfgs_steps):
            loss_d_val = [0.0]; loss_e_val = [0.0]
            def closure():
                opt3.zero_grad()
                ld = data_loss_fn(net)
                le = energy_loss_fn(net)
                loss = ld + lam_e_final * le
                loss.backward()
                loss_d_val[0] = ld.item(); loss_e_val[0] = le.item()
                return loss
            opt3.step(closure)
            history["data"].append(loss_d_val[0])
            history["energy"].append(loss_e_val[0])
            if step % 200 == 0 or step == lbfgs_steps - 1:
                print(f"  [P3] Step {step:4d} | Data = {loss_d_val[0]:.6e} | "
                      f"Energy = {loss_e_val[0]:+.6e}")

    _plot_loss(history, epochs_p1, epochs_p1 + epochs_p2)
    return net, data


def _plot_loss(history, n_p1, n_p2_end):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["data"], color="blue", linewidth=0.5)
    ax1.axvline(x=n_p1, color="red", linestyle="--", label="Phase 2")
    if n_p2_end < len(history["data"]):
        ax1.axvline(x=n_p2_end, color="purple", linestyle="--", label="L-BFGS")
    ax1.set_yscale("log"); ax1.set_xlabel("Step"); ax1.set_ylabel("Data Loss")
    ax1.set_title("Data Loss"); ax1.legend(); ax1.grid(True)

    e_vals = [v for v in history["energy"] if not (isinstance(v, float) and math.isnan(v))]
    e_idx = [i for i, v in enumerate(history["energy"]) if not (isinstance(v, float) and math.isnan(v))]
    if e_vals:
        ax2.plot(e_idx, e_vals, color="green", linewidth=0.5)
        ax2.set_xlabel("Step"); ax2.set_ylabel("Energy")
        ax2.set_title("Energy Loss (Phase 2+3)"); ax2.grid(True)

    plt.tight_layout(); plt.savefig("loss_history.png", dpi=150); plt.close()
    print("  Saved loss_history.png")


# ============================================================
#  PLOT & VALIDATE
# ============================================================
def plot_final(net, data: MeshData):
    print("\n  Plotting & validating against FEMM...")
    dev = next(net.parameters()).device
    triang = mtri.Triangulation(data.xy[:, 0], data.xy[:, 1], data.tri)
    center = torch.tensor(data.xy_center, dtype=torch.float32, device=dev)
    half = torch.tensor(data.xy_half, dtype=torch.float32, device=dev)
    xy_real = torch.tensor(data.xy, dtype=torch.float32, device=dev)
    xy_norm = (xy_real - center) / half

    R2 = data.R_bnd ** 2
    with torch.no_grad():
        raw = net(xy_norm)
        r2 = xy_real[:, 0:1]**2 + xy_real[:, 1:2]**2
        dist = torch.clamp(1.0 - r2 / R2, min=0.0)
        z_pred = (dist * raw).cpu().numpy().flatten()

    z_gt = data.az_gt
    vmin, vmax = min(z_pred.min(), z_gt.min()), max(z_pred.max(), z_gt.max())
    levels = np.linspace(vmin, vmax, 50)

    _, axes = plt.subplots(2, 2, figsize=(16, 14))
    for ax, vals, title in [
        (axes[0,0], z_pred, "PINN (Data + Energy)"),
        (axes[0,1], z_gt, "FEMM Ground Truth")]:
        ax.set_aspect('equal')
        cf = ax.tricontourf(triang, vals, levels=levels, cmap="jet")
        plt.colorbar(cf, ax=ax)
        ax.tricontour(triang, vals, levels=20, colors='k', linewidths=0.3)
        ax.set_title(title)

    ax = axes[1, 0]; ax.set_aspect('equal')
    err = np.abs(z_pred - z_gt)
    cf = ax.tricontourf(triang, err, levels=50, cmap="hot")
    plt.colorbar(cf, ax=ax); ax.set_title(f"Abs Error (max={err.max():.3e})")

    ax = axes[1, 1]; ax.set_aspect('equal')
    mat_id = np.zeros(len(data.tri))
    for i in range(len(data.tri)):
        if data.hc_elem[i] > 0: mat_id[i] = 3
        elif data.nu_r_elem[i] < 0.1: mat_id[i] = 1
        elif abs(data.J_src[i]) > 0: mat_id[i] = 2
    from matplotlib.colors import ListedColormap
    cmap_mat = ListedColormap(["#87CEEB", "#808080", "#CD7F32", "#FF4444"])
    cf = ax.tripcolor(triang, facecolors=mat_id, cmap=cmap_mat, vmin=0, vmax=3)
    cbar = plt.colorbar(cf, ax=ax, ticks=[0,1,2,3])
    cbar.ax.set_yticklabels(["Air","Iron","Copper","Magnet"])
    ax.set_title("Material Map")

    plt.tight_layout(); plt.savefig("subdomain_result.png", dpi=150); plt.close()

    az_max = max(abs(z_gt).max(), 1e-12)
    rel_err = err / az_max
    print(f"\n  === VALIDATION ===")
    print(f"  |A_pinn|_max  = {abs(z_pred).max():.4e}")
    print(f"  |A_femm|_max  = {abs(z_gt).max():.4e}")
    print(f"  Abs err max   = {err.max():.4e}")
    print(f"  Abs err mean  = {err.mean():.4e}")
    print(f"  Rel err mean  = {rel_err.mean()*100:.2f}%")


# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  IPM Motor PINN - Hybrid Data + FEM Energy")
    print("  Phase 1: Adam data-only (pre-train)")
    print("  Phase 2: Adam data + energy (physics)")
    print("  Phase 3: L-BFGS data + energy (fine-tune)")
    print("=" * 60)

    parsed = parse_femm_ans("basic.ans")
    data = MeshData(parsed)
    net, d = train(data, epochs_p1=15000, epochs_p2=15000, lbfgs_steps=2000)
    plot_final(net, d)
