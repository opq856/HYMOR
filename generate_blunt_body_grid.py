import numpy as np
import matplotlib.pyplot as plt

# ===========================================================================
# Blunt body (parabola) grid generation via coordinate transformation
#   Wall:  x = 4y² - 1,  x ∈ [-1, 1.5]
#   Nchi = 100, Neta = 100
#
#   Implicit form:  F(x,y) = x - 4y² + 1 = 0
#   Normal vector:  ∇F = (1, -8y),  n = ∇F / |∇F|
# ===========================================================================

Nchi = 100
Neta = 100

# --- 1. Wall points: uniform in x, then compute y -------------------------
chi_1d = np.linspace(0, 1, Nchi + 1)
x_wall = -1.0 + 2.5 * chi_1d
y_wall = np.sqrt(np.maximum((x_wall + 1.0) / 4.0, 0.0))

# --- 2. Wall normals via implicit form -------------------------------------
#     F(x,y) = x - 4y² + 1 = 0
#     ∇F = (1, -8y)  → outward normal for upper half (y ≥ 0)

nx_raw = np.ones_like(x_wall)
ny_raw = -8.0 * y_wall
n_norm = np.sqrt(nx_raw**2 + ny_raw**2)
n_norm[0] = 1.0                        # n_norm = 1 at nose (y=0)
nx_raw[0] = 1.0; ny_raw[0] = 0.0      # nose normal → pure x-direction

n_x = nx_raw / n_norm
n_y = ny_raw / n_norm

# --- 3. Extrude along normal to build grid --------------------------------
eta_1d = np.linspace(0, 1, Neta + 1)

# Outer boundary: make it larger for better shock stand-off
# Use a blended distance: small near nose, larger downstream
L_out = 1.5 + 0.5 * chi_1d                # 1.5 at nose, 2.0 at outlet

X_corner = np.zeros((Nchi + 1, Neta + 1))
Y_corner = np.zeros((Nchi + 1, Neta + 1))

for i in range(Nchi + 1):
    X_corner[i, :] = x_wall[i] + eta_1d * L_out[i] * n_x[i]
    Y_corner[i, :] = y_wall[i] + eta_1d * L_out[i] * n_y[i]

# --- 4. Cell centers & faces for CFD quantities ---------------------------
X_center = 0.25 * (X_corner[:-1, :-1] + X_corner[1:, :-1] +
                   X_corner[:-1, 1:]  + X_corner[1:, 1:])
Y_center = 0.25 * (Y_corner[:-1, :-1] + Y_corner[1:, :-1] +
                   Y_corner[:-1, 1:]  + Y_corner[1:, 1:])

# LR face centers (chi-direction faces)
X_lr = 0.5 * (X_corner[:-1, :-1] + X_corner[:-1, 1:])
Y_lr = 0.5 * (Y_corner[:-1, :-1] + Y_corner[:-1, 1:])

# BT face centers (eta-direction faces)
X_bt = 0.5 * (X_corner[:-1, :-1] + X_corner[1:, :-1])
Y_bt = 0.5 * (Y_corner[:-1, :-1] + Y_corner[1:, :-1])

# Face areas & normals
# LR faces: (Nchi+1, Neta) — between cells (i-1,j) and (i,j)
lr_area = np.zeros((Nchi + 1, Neta))
lr_nx = np.zeros((Nchi + 1, Neta))
lr_ny = np.zeros((Nchi + 1, Neta))
for i in range(Nchi + 1):
    for j in range(Neta):
        dx = X_corner[i, j+1] - X_corner[i, j]
        dy = Y_corner[i, j+1] - Y_corner[i, j]
        lr_area[i, j] = np.sqrt(dx**2 + dy**2)
        if lr_area[i, j] > 0:
            lr_nx[i, j] =  dy / lr_area[i, j]   # outward normal points +chi
            lr_ny[i, j] = -dx / lr_area[i, j]

# BT faces: (Nchi, Neta+1) — between cells (i,j-1) and (i,j)
bt_area = np.zeros((Nchi, Neta + 1))
bt_nx = np.zeros((Nchi, Neta + 1))
bt_ny = np.zeros((Nchi, Neta + 1))
for i in range(Nchi):
    for j in range(Neta + 1):
        dx = X_corner[i+1, j] - X_corner[i, j]
        dy = Y_corner[i+1, j] - Y_corner[i, j]
        bt_area[i, j] = np.sqrt(dx**2 + dy**2)
        if bt_area[i, j] > 0:
            bt_nx[i, j] = -dy / bt_area[i, j]   # outward normal points +eta
            bt_ny[i, j] =  dx / bt_area[i, j]

# Cell volumes (2D, shoelace formula)
volume = np.zeros((Nchi, Neta))
for i in range(Nchi):
    for j in range(Neta):
        xq = [X_corner[i,j], X_corner[i+1,j], X_corner[i+1,j+1], X_corner[i,j+1]]
        yq = [Y_corner[i,j], Y_corner[i+1,j], Y_corner[i+1,j+1], Y_corner[i,j+1]]
        vol = 0.0
        for k in range(4):
            vol += xq[k] * yq[(k+1)%4] - xq[(k+1)%4] * yq[k]
        volume[i, j] = abs(vol) / 2.0

# --- 5. Visualize ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# (a) Full grid
ax = axes[0]
for i in range(0, Nchi + 1, 5):
    ax.plot(X_corner[i, :], Y_corner[i, :], 'k-', linewidth=0.3)
for j in range(0, Neta + 1, 5):
    ax.plot(X_corner[:, j], Y_corner[:, j], 'k-', linewidth=0.3)
ax.plot(x_wall, y_wall, 'r-', linewidth=2, label='Wall: x = 4y² − 1')
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_title(f'Grid: {Nchi}×{Neta}')
ax.axis('equal'); ax.legend(); ax.grid(True, alpha=0.3)

# (b) Near-wall zoom
ax = axes[1]
for i in range(0, Nchi + 1, 5):
    ax.plot(X_corner[i, :], Y_corner[i, :], 'k-', linewidth=0.3)
for j in range(0, 21, 5):
    ax.plot(X_corner[:, j], Y_corner[:, j], 'k-', linewidth=0.3)
ax.plot(x_wall, y_wall, 'r-', linewidth=2)
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_title('Near-Wall Zoom')
ax.axis('equal'); ax.grid(True, alpha=0.3)

# (c) Cell volume distribution
ax = axes[2]
im = ax.pcolormesh(X_center, Y_center, volume, cmap='viridis', shading='auto')
ax.plot(x_wall, y_wall, 'r-', linewidth=1.5)
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_title('Cell Volume')
ax.axis('equal')
plt.colorbar(im, ax=ax, shrink=0.7)

plt.tight_layout()
plt.savefig('/workspace/blunt_body_grid.png', dpi=150, bbox_inches='tight')
plt.show()

# --- 6. Summary -----------------------------------------------------------
print("=" * 60)
print("Blunt Body Grid Summary")
print("=" * 60)
print(f"  Grid size:        {Nchi} × {Neta}")
print(f"  Wall:             x = 4y² - 1")
print(f"  x range:          [{x_wall[0]:.2f}, {x_wall[-1]:.2f}]")
print(f"  y range (wall):   [{y_wall[0]:.2f}, {y_wall[-1]:.2f}]")
print(f"  Min cell volume:  {volume.min():.6f}")
print(f"  Max cell volume:  {volume.max():.6f}")
print(f"  Min LR face area: {lr_area.min():.6f}")
print(f"  Max LR face area: {lr_area.max():.6f}")
print(f"  Min BT face area: {bt_area.min():.6f}")
print(f"  Max BT face area: {bt_area.max():.6f}")
print(f"  All volumes > 0:  {np.all(volume > 0)}")
print(f"  All areas > 0:    {np.all(lr_area > 0) and np.all(bt_area > 0)}")
print("=" * 60)