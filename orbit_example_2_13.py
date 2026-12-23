import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

mu = 398600.0
R_earth = 6378.0

r0 = np.array([8182.4, -6865.9], dtype=float)
v0 = np.array([0.47572, 8.8116], dtype=float)
dtheta_deg = 120.0
dtheta = np.deg2rad(dtheta_deg)

r0_mag = np.linalg.norm(r0)
v0_mag = np.linalg.norm(v0)

vr0 = np.dot(r0, v0) / r0_mag
h_vec = np.cross(np.append(r0, 0.0), np.append(v0, 0.0))
h = np.linalg.norm(h_vec)

r_mag = (h**2 / mu) / (1.0 + (h**2 / (mu * r0_mag) - 1.0) * np.cos(dtheta) - (h * vr0 / mu) * np.sin(dtheta))

f = 1.0 - (mu * r_mag / h**2) * (1.0 - np.cos(dtheta))
g = (r_mag * r0_mag / h) * np.sin(dtheta)
f_dot = (mu / h) * ((1.0 - np.cos(dtheta)) / np.sin(dtheta)) * (
    (mu / h**2) * (1.0 - np.cos(dtheta)) - (1.0 / r0_mag) - (1.0 / r_mag)
)
g_dot = 1.0 - (mu * r0_mag / h**2) * (1.0 - np.cos(dtheta))

r = f * r0 + g * v0
v = f_dot * r0 + g_dot * v0

e_vec = (1.0 / mu) * ((v0_mag**2 - mu / r0_mag) * r0 - r0_mag * vr0 * v0)
e = np.linalg.norm(e_vec)
p = h**2 / mu

u_r0 = r0 / r0_mag
u_e = e_vec / e if e > 1e-12 else u_r0
u_perp = np.array([-u_e[1], u_e[0]])

nu0 = np.arctan2(np.dot(r0, u_perp), np.dot(r0, u_e))
nu_asymptote = np.arccos(-1.0 / e) - 0.01
nu_vals = np.linspace(-nu_asymptote, nu_asymptote, 1000)
r_vals = p / (1.0 + e * np.cos(nu_vals))
rx_traj = r_vals * np.cos(nu_vals) * u_e[0] + r_vals * np.sin(nu_vals) * u_perp[0]
ry_traj = r_vals * np.cos(nu_vals) * u_e[1] + r_vals * np.sin(nu_vals) * u_perp[1]

nu_arc = np.linspace(nu0, nu0 + dtheta, 300)
r_arc = p / (1.0 + e * np.cos(nu_arc))
rx_arc = r_arc * np.cos(nu_arc) * u_e[0] + r_arc * np.sin(nu_arc) * u_perp[0]
ry_arc = r_arc * np.cos(nu_arc) * u_e[1] + r_arc * np.sin(nu_arc) * u_perp[1]

r_perigee = p / (1.0 + e) * u_e

print("--- Example 2.13 Results ---")
print(f"r0_mag  = {r0_mag:.3f} km")
print(f"v0_mag  = {v0_mag:.4f} km/s")
print(f"vr0     = {vr0:.4f} km/s")
print(f"h       = {h:.3f} km^2/s")
print(f"e       = {e:.6f}")
print(f"r_mag   = {r_mag:.1f} km")
print(f"f       = {f:.6f}")
print(f"g       = {g:.1f} s")
print(f"f_dot   = {f_dot:.4e} 1/s")
print(f"g_dot   = {g_dot:.5f}\n")
print(f"Final Position r = [{r[0]:.1f} i  {r[1]:+.1f} j] km")
print(f"Final Velocity v = [{v[0]:.4f} i  {v[1]:+.4f} j] km/s")

fig, ax = plt.subplots(figsize=(8, 8), facecolor="w")
ax.set_facecolor("w")
ax.set_aspect("equal", adjustable="box")
ax.grid(True, linewidth=0.7, alpha=0.45)

for radius in (5000.0, 10000.0, 15000.0):
    ax.add_patch(Circle((0, 0), radius, fill=False, edgecolor="0.55", linewidth=0.8, linestyle="--"))

earth = Circle((0, 0), R_earth, facecolor=(0.45, 0.75, 0.9), edgecolor="0.2", linewidth=1.2)
ax.add_patch(earth)
ax.text(0, -R_earth - 900, "Earth", ha="center", va="top", fontsize=9)

ax.plot([0, r0[0]], [0, r0[1]], color="0.25", linewidth=1.0)
ax.plot([0, r[0]], [0, r[1]], color="0.25", linewidth=1.0)

mask = (rx_traj >= -18000) & (rx_traj <= 18000) & (ry_traj >= -18000) & (ry_traj <= 18000)
ax.plot(rx_traj[mask], ry_traj[mask], color=(0.25, 0.45, 0.95), linewidth=1.5)
ax.plot(rx_arc, ry_arc, color="0.25", linewidth=2.0)

ax.plot(r0[0], r0[1], "ko", markerfacecolor="w", markersize=7)
ax.plot(r[0], r[1], "ko", markerfacecolor="w", markersize=7)

scale_v = 900.0
ax.quiver(r0[0], r0[1], v0[0] * scale_v, v0[1] * scale_v,
          angles="xy", scale_units="xy", scale=1,
          width=0.008, color=(0.20, 0.55, 0.35), zorder=5)
ax.quiver(r[0], r[1], v[0] * scale_v, v[1] * scale_v,
          angles="xy", scale_units="xy", scale=1,
          width=0.008, color=(0.45, 0.20, 0.75), zorder=5)

ax.text(r0[0] + 300, r0[1] - 700, r"$r_0$", fontsize=12, fontweight="bold")
ax.text(r0[0] + v0[0] * scale_v + 300, r0[1] + v0[1] * scale_v - 200,
        r"$v_0$", fontsize=12, fontweight="bold", color=(0.20, 0.55, 0.35))
ax.text(r[0] - 1200, r[1] + 500, r"$r$", fontsize=12, fontweight="bold")
ax.text(r[0] + v[0] * scale_v - 800, r[1] + v[1] * scale_v + 400,
        r"$v$", fontsize=12, fontweight="bold", color=(0.45, 0.20, 0.75))

ax.text(0, 16300, r"285.44$^\circ$", ha="center", va="bottom", fontsize=9)

ax.set_xlim(-18000, 18000)
ax.set_ylim(-18000, 18000)
ax.set_xticks(np.arange(-15000, 15001, 5000))
ax.set_yticks(np.arange(-15000, 15001, 5000))
ax.set_xlabel("x (km)")
ax.set_ylabel("y (km)")
ax.set_title(r"Fig. 2.31", fontsize=12)
plt.tight_layout()
plt.show()