import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from matplotlib.animation import FuncAnimation

# ====================================
# Kerr Black Hole Parameters
# ====================================

M = 1.0
a = 0.9

phi = np.linspace(0, 4*np.pi, 1500)

# ====================================
# Kerr Metric Functions
# ====================================

def delta(r):
    return r**2 - 2*M*r + a**2

# ====================================
# Null Geodesic Equation
# ====================================

def geodesic(y, phi, L, Q):

    r, dr = y

    D = delta(r)

    if abs(D) < 1e-5:
        D = 1e-5

    V_eff = (
        L**2 + Q
        - (2*M*r*L**2)/D
    ) / r**2

    d2r = -M/D + V_eff

    return [dr, d2r]

# ====================================
# Solve Geodesic
# ====================================

L = 3.0
Q = 10.0

sol = odeint(
    geodesic,
    [5.0, 0.0],
    phi,
    args=(L, Q)
)

r = sol[:, 0]

# Remove invalid values
r = np.nan_to_num(r)

x = r*np.cos(phi)
y = r*np.sin(phi)

# ====================================
# Kerr Structures
# ====================================

r_ergo = M + np.sqrt(
    M**2 - a**2*np.cos(phi)**2
)

r_horizon = M + np.sqrt(
    M**2 - a**2
)

r_photon = 3.0

# ====================================
# Figure Setup
# ====================================

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(10, 10))

# ====================================
# Static Objects
# ====================================

# Ergosphere
ax.plot(
    r_ergo*np.cos(phi),
    r_ergo*np.sin(phi),
    'r--',
    lw=2,
    label='Ergosphere'
)

# Event Horizon
ax.plot(
    r_horizon*np.cos(phi),
    r_horizon*np.sin(phi),
    color='orange',
    lw=2,
    label='Event Horizon'
)

# Photon Sphere
ax.plot(
    r_photon*np.cos(phi),
    r_photon*np.sin(phi),
    '--',
    color='lime',
    lw=2,
    label='Photon Sphere'
)

# Singularity
ax.scatter(
    0,
    0,
    s=250,
    color='white',
    label='Singularity',
    zorder=10
)

# ====================================
# Frame Dragging Arrows
# ====================================

angles = np.linspace(
    0,
    2*np.pi,
    12,
    endpoint=False
)

for ang in angles:

    rr = 2.4

    xx = rr*np.cos(ang)
    yy = rr*np.sin(ang)

    dx = -0.4*np.sin(ang)
    dy = 0.4*np.cos(ang)

    ax.arrow(
        xx,
        yy,
        dx,
        dy,
        head_width=0.12,
        color='magenta',
        alpha=0.7
    )

# ====================================
# Labels
# ====================================

ax.annotate(
    "Singularity",
    (0, 0),
    xytext=(2, 2),
    color='white'
)

ax.annotate(
    "Event Horizon",
    (r_horizon, 0),
    xytext=(4, 3),
    color='orange'
)

ax.annotate(
    "Photon Sphere",
    (r_photon, 0),
    xytext=(4, -4),
    color='lime'
)

# ====================================
# Random Stars
# ====================================

np.random.seed(42)

stars_x = np.random.uniform(-20, 20, 300)
stars_y = np.random.uniform(-20, 20, 300)

ax.scatter(
    stars_x,
    stars_y,
    s=2,
    color='white',
    alpha=0.5
)

# ====================================
# Animated Objects
# ====================================

trail, = ax.plot(
    [],
    [],
    color='cyan',
    lw=2,
    label='Null Geodesic'
)

photon, = ax.plot(
    [],
    [],
    marker='*',
    markersize=12,
    color='yellow'
)

# ====================================
# Axis Settings
# ====================================

ax.set_title(
    "Kerr Black Hole Geodesics with Carter Constant",
    fontsize=16
)

ax.set_xlabel("x")
ax.set_ylabel("y")

ax.axis("equal")

ax.grid(True, alpha=0.3)

ax.set_xlim(min(x)-5, max(x)+5)
ax.set_ylim(min(y)-5, max(y)+5)

ax.legend()

# ====================================
# Animation Functions
# ====================================

def init():

    trail.set_data([], [])
    photon.set_data([], [])

    return trail, photon

def update(frame):

    trail.set_data(
        x[:frame],
        y[:frame]
    )

    photon.set_data(
        [x[frame]],
        [y[frame]]
    )

    return trail, photon

# ====================================
# Create Animation
# ====================================

ani = FuncAnimation(
    fig,
    update,
    frames=len(x),
    init_func=init,
    interval=10,
    blit=True
)

# ====================================
# Save Animation (Optional)
# ====================================

# GIF
# ani.save(
#     "kerr_black_hole.gif",
#     writer="pillow",
#     fps=60
# )

# MP4
# ani.save(
#     "kerr_black_hole.mp4",
#     writer="ffmpeg",
#     fps=60
# )

plt.show()