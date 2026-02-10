"""
pinn_energy.py - Deep Ritz Method cho bai toan tu truong
================================================================
Thay vi giai Strong-Form PDE (Laplacian), ta CUC TIEU HOA
ham nang luong (Energy Functional):

  E[A] = integral( 0.5 * nu(x) * |grad A|^2  -  J(x) * A ) dOmega

Trong do:
  - nu(x) = 1/mu(x) = reluctivity (thay doi theo vat lieu)
  - J(x)  = mat do dong dien (chi != 0 o vung dong)
  - grad A = (dA/dx, dA/dy) -> chi can dao ham BAC 1

Uu diem:
  1. Khong can Laplacian (dao ham bac 2) -> on dinh hon
  2. Interface Air/Iron tu dong thoa man qua nu(x)
  3. Chi can 1 mang duy nhat cho toan domain
  4. Functional convex -> dam bao hoi tu

Ref: "Physics-Informed Neural Networks for Solving
      Parametric Magnetostatic Problems" [7]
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

# ============================================================
#  1. HANG SO VAT LY
# ============================================================
MU0 = 4.0e-7 * math.pi
MU_R_IRON = 1000.0

# ============================================================
#  2. PARSER FILE .ans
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
                i += 1
                parts = lines[i].split()
                lbl = {
                    "x": float(parts[0]), "y": float(parts[1]),
                    "blocktype": int(parts[2]),
                }
                info["block_labels"].append(lbl)
        elif "[Solution]" == line:
            i += 1; n_n = int(lines[i])
            nodes = np.zeros((n_n, 3))
            for j in range(n_n):
                i += 1; ps = lines[i].split()
                nodes[j] = [float(ps[0]), float(ps[1]), float(ps[2])]
            i += 1; n_t = int(lines[i])
            tri = np.zeros((n_t, 3), dtype=int)
            tri_block = np.zeros(n_t, dtype=int)
            for j in range(n_t):
                i += 1; ps = lines[i].split()
                tri[j] = [int(ps[0]), int(ps[1]), int(ps[2])]
                tri_block[j] = int(ps[3])
            break
        i += 1

    return {"nodes": nodes, "tri": tri, "tri_block": tri_block,
            "bp": info["block_props"], "bl": info["block_labels"],
            "scale": info["scale"]}


# ============================================================
#  3. MESH DATA - don gian hon vi khong can interface
# ============================================================
class MeshData:
    """Xu ly mesh FEMM: tinh centroid, area, nu, J cho tung tam giac."""

    def __init__(self, parsed_data):
        self.tri = parsed_data["tri"]
        self.tri_blk = parsed_data["tri_block"]
        self.scale = parsed_data["scale"]
        bp = parsed_data["bp"]
        bl = parsed_data["bl"]

        # Toa do (m) va ground truth
        self.xy = parsed_data["nodes"][:, :2] * self.scale
        self.az_gt = parsed_data["nodes"][:, 2]

        # Map block label -> material
        label_to_mat = {}
        print("  Material mapping:")
        for idx, lbl in enumerate(bl):
            prop_idx = lbl["blocktype"] - 1
            mu_x = float(bp[prop_idx].get("Mu_x", 1))
            name = bp[prop_idx].get("BlockName", "").lower()
            if "iron" in name or mu_x > 10:
                label_to_mat[idx] = "iron"
            elif "copper" in name or "coil" in name:
                label_to_mat[idx] = "copper"
            else:
                label_to_mat[idx] = "air"
            print(f"    Label {idx} -> {label_to_mat[idx]} (mu_x={mu_x})")

        # Tinh J: I_total / Area_copper
        copper_area = 0.0
        for i, t in enumerate(self.tri):
            if label_to_mat.get(self.tri_blk[i]) == "copper":
                p = self.xy[t]
                copper_area += 0.5 * abs(
                    p[0, 0] * (p[1, 1] - p[2, 1]) +
                    p[1, 0] * (p[2, 1] - p[0, 1]) +
                    p[2, 0] * (p[0, 1] - p[1, 1]))
        J_val = 1500.0 / copper_area if copper_area > 0 else 0.0
        print(f"  Copper area: {copper_area:.4e} m2, J = {J_val:.2e} A/m2")

        # Cho moi tam giac: centroid, area, nu, J
        n_tri = len(self.tri)
        self.centroids = np.zeros((n_tri, 2))
        self.areas = np.zeros(n_tri)
        self.nu = np.zeros(n_tri)     # reluctivity = 1/mu
        self.J_src = np.zeros(n_tri)  # current density

        n_iron, n_copper, n_air = 0, 0, 0
        for i, t in enumerate(self.tri):
            p = self.xy[t]
            self.centroids[i] = p.mean(axis=0)
            self.areas[i] = 0.5 * abs(
                p[0, 0] * (p[1, 1] - p[2, 1]) +
                p[1, 0] * (p[2, 1] - p[0, 1]) +
                p[2, 0] * (p[0, 1] - p[1, 1]))

            mat = label_to_mat.get(self.tri_blk[i], "air")
            if mat == "iron":
                self.nu[i] = 1.0 / (MU_R_IRON * MU0)
                n_iron += 1
            else:
                self.nu[i] = 1.0 / MU0
                if mat == "copper":
                    self.J_src[i] = J_val
                    n_copper += 1
                else:
                    n_air += 1

        # Boundary nodes (Dirichlet A=0)
        r = np.sqrt(self.xy[:, 0]**2 + self.xy[:, 1]**2)
        self.R_bnd = float(r.max())

        # Normalization constants
        self.xy_center = (self.xy.min(0) + self.xy.max(0)) / 2.0
        self.xy_half = (self.xy.max(0) - self.xy.min(0)) / 2.0 + 1e-12

        print(f"  Elements: Iron={n_iron}, Air={n_air}, Copper={n_copper}")
        print(f"  nu_r: air=1.0, iron={1/MU_R_IRON}")
        print(f"  mu0*J = {MU0 * J_val:.4f} (source term)")
        print(f"  R_boundary={self.R_bnd:.4f} m")
        print(f"  Total area: {self.areas.sum():.4e} m2")


# ============================================================
#  4. MANG NEURAL (Fourier Features + MLP)
# ============================================================
class FourierLayer(nn.Module):
    def __init__(self, in_c, out_c, scale=10.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(in_c, out_c // 2) * scale, requires_grad=False)

    def forward(self, x):
        proj = 2.0 * math.pi * (x @ self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class PINNNet(nn.Module):
    """Single network: input (x,y) -> output A(x,y) scalar."""
    def __init__(self, hidden=160, n_layers=6, fourier_scale=3.0):
        super().__init__()
        layers = [FourierLayer(2, 128, scale=fourier_scale),
                  nn.Linear(128, hidden), nn.Tanh()]
        for _ in range(n_layers):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ============================================================
#  5. ENERGY LOSS (Deep Ritz - Relative Reluctivity)
# ============================================================
class EnergyLoss:
    """
    Nhan toan bo functional voi mu0 de chuyen sang dang TUONG DOI:

      E'[A] = mu0 * E[A] = integral( 0.5/mu_r * |grad A|^2  -  mu0*J * A ) dOmega

    He so bay gio la:
      - 1/mu_r = 1.0  (air)  hoac  0.001 (iron)   -> O(1)
      - mu0*J  = 0.754 (copper), 0 (khac)           -> O(1)
      - A      ~ 0.01-0.02                           -> O(0.01)
      - |grad A| ~ 0.1-1                             -> O(1)

    => Tat ca deu O(1), khong con so 796,000 gay bat on!
    """

    def __init__(self, data: MeshData, device):
        self.x = torch.tensor(
            data.centroids, dtype=torch.float32, device=device, requires_grad=True)

        # RELATIVE reluctivity: nu_r = 1/mu_r (KHONG phai 1/(mu_r*mu0)!)
        # air: 1.0, iron: 0.001  ->  O(1) numbers
        nu_r = data.nu * MU0  # Convert: (1/(mu_r*mu0)) * mu0 = 1/mu_r
        self.nu_r = torch.tensor(
            nu_r, dtype=torch.float32, device=device).unsqueeze(1)

        # Source: mu0 * J  (thay vi J tho)
        # air: 0, copper: mu0*600000 ≈ 0.754  ->  O(1) number
        mu0J = MU0 * data.J_src
        self.mu0J = torch.tensor(
            mu0J, dtype=torch.float32, device=device).unsqueeze(1)

        # Area weights (normalized)
        total_area = data.areas.sum()
        self.w = torch.tensor(
            data.areas / total_area, dtype=torch.float32, device=device).unsqueeze(1)

        # Hard BC constants
        self.R2 = data.R_bnd ** 2
        self.center = torch.tensor(
            data.xy_center, dtype=torch.float32, device=device)
        self.half = torch.tensor(
            data.xy_half, dtype=torch.float32, device=device)

        n_src = int((self.mu0J.abs() > 0).sum().item())
        print(f"  EnergyLoss: {len(data.centroids)} points, {n_src} with source")
        print(f"  nu_r range: [{nu_r.min():.4f}, {nu_r.max():.4f}]")
        print(f"  mu0*J max:  {mu0J.max():.4f}")

    def __call__(self, net):
        # 1. Normalize input
        x_norm = (self.x - self.center) / self.half

        # 2. Network output (predict A TRUC TIEP, khong A_ref)
        raw = net(x_norm)

        # 3. Hard BC: A = (1 - r^2/R^2) * raw
        r2 = self.x[:, 0:1]**2 + self.x[:, 1:2]**2
        dist = torch.clamp(1.0 - r2 / self.R2, min=0.0)
        A = dist * raw  # A ~ O(0.01), network tu hoc magnitude

        # 4. Gradient dA/dx (CHI BAC 1 - khong can Laplacian!)
        grad_A = torch.autograd.grad(
            A, self.x,
            grad_outputs=torch.ones_like(A),
            create_graph=True)[0]

        # 5. |grad A|^2
        grad_A_sq = (grad_A ** 2).sum(dim=1, keepdim=True)

        # 6. Energy density: 0.5/mu_r * |grad A|^2 - mu0*J * A
        #    Tat ca O(1) -> ON DINH!
        energy_density = 0.5 * self.nu_r * grad_A_sq - self.mu0J * A

        # 7. Area-weighted integral
        return (self.w * energy_density).sum()


# ============================================================
#  6. TRAINING LOOP
# ============================================================
def train(data: MeshData, epochs=20000):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Training Deep Ritz PINN on {dev}...")

    net = PINNNet(hidden=160, n_layers=6, fourier_scale=3.0).to(dev)
    energy_loss = EnergyLoss(data, dev)

    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  Network params: {n_params:,}")

    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-6)

    loss_history = []

    for ep in range(epochs):
        opt.zero_grad()

        loss = energy_loss(net)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

        loss_history.append(loss.item())

        if ep % 2000 == 0 or ep == epochs - 1:
            print(f"  Ep {ep:5d} | Energy = {loss.item():+.6e}")

    # Plot loss
    plt.figure(figsize=(10, 4))
    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Energy (relative reluctivity)")
    plt.title("Deep Ritz Training - Energy Minimization")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loss_history.png", dpi=150)
    plt.close()
    print("  Saved loss_history.png")

    return net, data


# ============================================================
#  7. PLOT & VALIDATE (so sanh voi FEMM)
# ============================================================
def plot_final(net, data: MeshData):
    print("\n  Plotting & validating against FEMM...")
    dev = next(net.parameters()).device

    triang = mtri.Triangulation(data.xy[:, 0], data.xy[:, 1], data.tri)

    center = torch.tensor(data.xy_center, dtype=torch.float32, device=dev)
    half = torch.tensor(data.xy_half, dtype=torch.float32, device=dev)

    xy_real = torch.tensor(data.xy, dtype=torch.float32, device=dev)
    xy_norm = (xy_real - center) / half

    with torch.no_grad():
        raw = net(xy_norm)
        r2 = xy_real[:, 0:1]**2 + xy_real[:, 1:2]**2
        dist = torch.clamp(1.0 - r2 / data.R_bnd**2, min=0.0)
        z_pred = (dist * raw).cpu().numpy().flatten()  # No A_ref

    z_gt = data.az_gt

    # Dung chung color scale
    vmin = min(z_pred.min(), z_gt.min())
    vmax = max(z_pred.max(), z_gt.max())
    levels = np.linspace(vmin, vmax, 50)

    _, axes = plt.subplots(1, 3, figsize=(20, 6))

    ax = axes[0]
    ax.set_aspect('equal')
    cf = ax.tricontourf(triang, z_pred, levels=levels, cmap="jet")
    plt.colorbar(cf, ax=ax)
    ax.tricontour(triang, z_pred, levels=20, colors='k', linewidths=0.3)
    ax.set_title("Deep Ritz PINN (pure physics)")

    ax = axes[1]
    ax.set_aspect('equal')
    cf = ax.tricontourf(triang, z_gt, levels=levels, cmap="jet")
    plt.colorbar(cf, ax=ax)
    ax.tricontour(triang, z_gt, levels=20, colors='k', linewidths=0.3)
    ax.set_title("FEMM Ground Truth")

    ax = axes[2]
    ax.set_aspect('equal')
    err = np.abs(z_pred - z_gt)
    cf = ax.tricontourf(triang, err, levels=50, cmap="hot")
    plt.colorbar(cf, ax=ax)
    ax.set_title(f"Abs Error (max={err.max():.3e})")

    plt.tight_layout()
    plt.savefig("subdomain_result.png", dpi=150)
    plt.close()

    # Metrics
    az_max = max(abs(z_gt).max(), 1e-12)
    rel_err = err / az_max
    print(f"\n  === VALIDATION ===")
    print(f"  |A_pinn|_max  = {abs(z_pred).max():.4e}")
    print(f"  |A_femm|_max  = {abs(z_gt).max():.4e}")
    print(f"  Abs err max   = {err.max():.4e}")
    print(f"  Abs err mean  = {err.mean():.4e}")
    print(f"  Rel err mean  = {rel_err.mean()*100:.2f}%")
    print(f"  Saved subdomain_result.png")


# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Deep Ritz PINN for Magnetostatics")
    print("  (Energy minimization - no PDE, no data supervision)")
    print("=" * 60)

    parsed = parse_femm_ans("new.ans")
    data = MeshData(parsed)
    net, d = train(data, epochs=20000)
    plot_final(net, d)
