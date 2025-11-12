import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# =====================================
# Parameters (EDIT THESE)
# =====================================
G   = 6.67430e-11     # gravitational constant
M   = 5.972e24        # mass causing gravity
m   = 0.17           # mass of object
C_d = 0.4             # drag coefficient
A   = 0.0026             # cross-sectional area

# =====================================
# System of ODEs
# y = [r, v, w]
# =====================================
def system(t, y):
    r, v, w = y
    if r <= 6371000:   # Earth radius in meters
        return [0, 0, 0]   # Stop motion (or raise event if you prefer)
    
    rho = 1.56591*np.exp(-0.000147354*(r-6371000))
    
    speed = np.sqrt(v**2 + (r*w)**2)
    drag_factor = 0.5/m * rho * C_d * A * speed

    drdt = v
    dvdt = r*w**2 - G*M/r**2 - drag_factor * v
    dwdt = - (2*v*w)/r - drag_factor * w

    return [drdt, dvdt, dwdt]

# =====================================
# Time span & initial conditions
# =====================================
t_span = (0, 20000)                   # simulation time
t_eval = np.linspace(*t_span, 5000)   # sample points

# Initial conditions:
# r0 (m), v0 (m/s), w0 (rad/s)
r0 = 8e6      # just above Earth surface
v0 = -3929        # radial velocity
w0 = 0.001    # angular velocity
initial_conditions = [r0, v0, w0]

# =====================================
# Solve the system
# =====================================
sol = solve_ivp(system, t_span, initial_conditions, t_eval=t_eval)

r = sol.y[0]
v = sol.y[1]
w = sol.y[2]



# =====================================
# Subplots in one window
# =====================================
fig, axs = plt.subplots(4, 1, figsize=(8, 12), sharex=False)

# r(t)
axs[0].plot(sol.t, r)
axs[0].set_ylabel("r(t) [m]")
axs[0].set_title("Radius")

# v(t)
axs[1].plot(sol.t, v)
axs[1].set_ylabel("v(t) [m/s]")
axs[1].set_title("Radial Velocity")

# w(t)
axs[2].plot(sol.t, w)
axs[2].set_ylabel("w(t) [rad/s]")
axs[2].set_title("Angular Velocity")

# Trajectory (convert to x,y)
x = r * np.cos(np.cumsum(w * np.diff(sol.t, prepend=sol.t[0])))
y = r * np.sin(np.cumsum(w * np.diff(sol.t, prepend=sol.t[0])))

axs[3].plot(x, y)
axs[3].set_aspect('equal', 'box')
axs[3].set_xlabel("x(t) [m]")
axs[3].set_ylabel("y(t) [m]")
axs[3].set_title("Orbit / Trajectory")

plt.tight_layout()
plt.show()
