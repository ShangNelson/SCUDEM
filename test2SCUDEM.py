import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---------------------------
# CONSTANTS (edit these)
# ---------------------------
G   = 6.67430e-11      # m^3 kg^-1 s^-2
M_earth = 5.972e24     # kg
R_earth = 6371000.0    # m

# Object properties
R_obj = 0.5            # object radius (m) -- cross-sectional area = pi*R_obj^2
m0 = 157.07700             # initial mass, kg
M_t = 28.0 * 1.660539e-27  # average atomic mass in kg (example: ~28 u -> N2). Edit as required.

# Aerodynamics / drag
C_d = 0.4
A_cross = np.pi * R_obj**2  # cross-sectional area (m^2)

# Atmosphere reference number densities (surface values) and scale heights (m)
# Species: N2, N, O, He, Ar, H
# Values are illustrative; replace with accurate data if needed.
species = ['N2', 'N', 'O', 'He', 'Ar', 'H']
n0 = np.array([2.5e25, 5.0e23, 1.0e23, 5.0e19, 2.5e21, 1.0e18])  # m^-3 (example)
H =  np.array([8000.0, 9000.0, 8500.0, 12000.0, 7000.0, 20000.0])  # scale heights (m)
m_atom = np.array([28.0, 14.0, 16.0, 4.0, 40.0, 1.0]) * 1.660539e-27  # kg (atomic mass units -> kg)

# Sputtering parameters (per-species) for placeholder yield function:
# Each species has (E_threshold_J, alpha, beta) for Y ~ alpha*(E - Eth)^beta (if E>Eth)
# These are placeholders — replace with literature/model values.
sput_params = {
    'N2':  (1e-18, 1e-2, 0.5),
    'N':   (5e-19, 5e-3, 0.5),
    'O':   (5e-19, 5e-3, 0.5),
    'He':  (1e-19, 1e-3, 0.4),
    'Ar':  (2e-18, 2e-2, 0.5),
    'H':   (1e-20, 1e-4, 0.4)
}

# Minimum mass to stop integration (object fully eroded)
m_min = 1e-6  # kg

# Other atmospheric constants
rho0 = 1.225  # kg/m^3 at sea level (only for reference if needed)

# ---------------------------
# Sputtering yield function Y_i(E, theta=0)
# ---------------------------
def sputtering_yield(E_J, species_name):
    """
    Placeholder sputtering yield model (theta=0).
    E_J: kinetic energy per incident particle (J)
    species_name: one of species list
    Returns dimensionless yield (atoms ejected per incident particle)
    """
    Eth, alpha, beta = sput_params[species_name]
    if E_J <= Eth:
        return 0.0
    # Simple power-law above threshold (user: replace with better model)
    return alpha * (E_J - Eth)**beta

# ---------------------------
# System of ODEs: y = [r, v, w, m]
# ---------------------------
def system(t, y):
    r, v, w, m = y

    # Prevent invalid geometry / division by zero
    if r <= R_earth:
        # On impact — return zeros; an event will stop integration
        return [0.0, 0.0, 0.0, 0.0]

    # Local number densities for each species (m^-3)
    alt = r - R_earth
    n_i = n0 * np.exp(-alt / H)   # exponential atmosphere model (simple)

    # Relative speed between object and atmosphere (magnitude)
    # Note: atmospheric rotation ignored here; if atmosphere rotates, include it
    v_rel = np.sqrt(v**2 + (r*w)**2)

    # Drag factor uses current mass m (avoid division by zero)
    if m <= 0:
        drag_factor = 0.0
    else:
        drag_factor = 0.5 / m * rho_from_numberdens(n_i, species, m_atom) * C_d * A_cross * v_rel

    # Gravitational acceleration
    grav = G * M_earth / r**2

    drdt = v
    dvdt = r * w**2 - grav - drag_factor * v
    dwdt = -2.0 * v * w / r - drag_factor * w

    # ---------- mass loss calculation ----------
    # Energy per incident atmospheric particle (J).
    # I use E = 0.5 * m_part * v_rel^2 for each species,
    # then compute yield Y_i(E, theta=0) and sum n_i * Y_i.
    # NOTE: many sputtering models use projectile energy in eV and more complex physics.
    sum_nY = 0.0
    for idx, sp in enumerate(species):
        # kinetic energy of species 'sp' in object frame
        m_part = m_atom[idx]
        E = 0.5 * m_part * v_rel**2    # J
        Y = sputtering_yield(E, sp)
        sum_nY += n_i[idx] * Y

    # dm/dt formula (as requested):
    # dm/dt = -2 * pi * R_obj^2 * v * M_t * sum_i(n_i * Y_i)
    # I will ensure dm/dt <= 0 when v_rel>0; when v_rel <=0 (outgoing) set to 0
    if v_rel <= 0:
        dmdt = 0.0
    else:
        dmdt = -2.0 * np.pi * R_obj**2 * v_rel * M_t * sum_nY

    # Guard mass from going below zero (solve_ivp will still integrate but we add event)
    return [drdt, dvdt, dwdt, dmdt]

# Helper to compute mass density from number densities if needed (for drag)
def rho_from_numberdens(n_i_array, species_list, m_atom_array):
    """
    Convert number densities (m^-3) to mass density (kg/m^3) by summing n_i * m_atom_i.
    """
    return np.sum(n_i_array * m_atom_array)

# ---------------------------
# Event functions to stop integration
# ---------------------------
def impact_event(t, y):
    r = y[0]
    return r - R_earth
impact_event.terminal = True
impact_event.direction = -1  # trigger when r decreasing through R_earth

def mass_depleted_event(t, y):
    m = y[3]
    return m - m_min
mass_depleted_event.terminal = True
mass_depleted_event.direction = -1  # trigger when mass decreasing through m_min

# ---------------------------
# Initial conditions & time span
# ---------------------------
r0 = 8.0e6      # initial radius (m)
v0 = -39290        # initial radial velocity (m/s)
w0 = 0.001      # initial angular velocity (rad/s)
initial_conditions = [r0, v0, w0, m0]

t_span = (0.0, 20000.0)                 # seconds
t_eval = np.linspace(t_span[0], t_span[1], 4000)

# ---------------------------
# Solve
# ---------------------------
sol = solve_ivp(system, t_span, initial_conditions, t_eval=t_eval,
                events=[impact_event, mass_depleted_event],
                rtol=1e-6, atol=1e-9)

# Extract solution
r = sol.y[0]
v = sol.y[1]
w = sol.y[2]
m = sol.y[3]

# ---------------------------
# Trajectory: theta(t) = integral of w dt
# ---------------------------
dt = np.diff(sol.t, prepend=sol.t[0])
theta = np.cumsum(w * dt)
x = r * np.cos(theta)
y_traj = r * np.sin(theta)

# ---------------------------
# Plotting (r, v, w, m, trajectory) together
# ---------------------------
fig, axs = plt.subplots(5, 1, figsize=(9, 14))

axs[0].plot(sol.t, r)
axs[0].set_ylabel("r (m)")
axs[0].set_title("Radius vs time")

axs[1].plot(sol.t, v)
axs[1].set_ylabel("v (m/s)")
axs[1].set_title("Radial velocity vs time")

axs[2].plot(sol.t, w)
axs[2].set_ylabel("w (rad/s)")
axs[2].set_title("Angular velocity vs time")

axs[3].plot(sol.t, m)
axs[3].set_ylabel("mass (kg)")
axs[3].set_title("Object mass vs time")

axs[4].plot(x, y_traj)
axs[4].set_aspect('equal', 'box')
axs[4].set_xlabel("x (m)")
axs[4].set_ylabel("y (m)")
axs[4].set_title("Trajectory (x,y)")


# ---------------------------
# Report events (if any)
# ---------------------------
if sol.t_events[0].size > 0:
    print(f"Impact event at t = {sol.t_events[0][0]:.2f} s")
if sol.t_events[1].size > 0:
    print(f"Mass depleted event at t = {sol.t_events[1][0]:.2f} s")
    
# Once the solver finishes (and hit_earth event has fired):
impact_time = sol.t_events[0][0]

# Reconstruct theta(t)
theta = np.cumsum(w * np.diff(sol.t, prepend=sol.t[0]))

# Find index closest to impact time
idx = np.argmin(abs(sol.t - impact_time))

landing_angle = theta[idx]
print(f"Landing angle (radians) = {landing_angle}")
print(f"Landing angle (degrees) = {np.degrees(landing_angle)}")


plt.tight_layout()
plt.show()