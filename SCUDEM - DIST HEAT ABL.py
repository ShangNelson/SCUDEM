import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---------------------------
# CONSTANTS
# ---------------------------
G = 6.67430e-11                                                     # Universal gravity constant, m^3 kg^-1 s^-2
M_earth = 5.972e24                                                  # Mass of Earth, kg
R_earth = 6371000.0                                                 # Radius of Earth, m


# ---------------------------
# Initial conditions & time span
# ---------------------------
r0 = R_earth+120000                                                 # Initial radius (m)
v0 = -7800                                                          # Initial radial velocity (m/s)
w0 = 0.001                                                          # Initial angular velocity (rad/s)
m0 = 1.3866e-8                                                      # Initial mass, kg
t_span = (0.0, 20000.0)                                             # Time spane, seconds
t_eval = np.linspace(t_span[0], t_span[1], 8000)
initial_conditions = [r0, v0, w0, m0]

M_t = 28.0 * 1.660539e-27                                           # Sverage atomic mass, kg
obj_density = 3310.16                                               # Material density, kg/m^3
C_h = 0.1                                                           # Heat transfer coefficient W/m^2*Kg [0.05,0.3]
Q_ablation = 1e7                                                    # Coefficient of thermal ablation, J/kg [1e6,1e8]
C_d = 0.4                                                           # Coefficient of drag, 
use_effective_D = False
D_effective = 1e6                                                   # Constand Arrhenius value - Approx
k_B = 1.380649e-23                                                  # Boltzmann Constant, J/K
m_min = 1e-20                                                       # Minimum mass to consider, Kg

fragment_mass = 0.01*m0                                             # Mass of each fragment, Kg
max_fragments = 20                                                  # Maximum number of fragments ( optimize time )

D0 = 1.48e-5                                                        # Arrhenius equation constant, m^2/s (ACP) 
E_A = 167e3                                                         # Activation energy, J/mol (ACP)
R_gas = 8.314462618                                                 # Universal gas constant, J/(mol*K)
T_surface = 289.0                                                   # K (temperature for diffusion)

# Atmosphere reference number densities (surface values) and scale heights (m)
# Species: N2, N, O, He, Ar, H
species = ['N2', 'N', 'O', 'He', 'Ar', 'H']
n0 = np.array([2.5e25, 5.0e23, 1.0e23, 5.0e19, 2.5e21, 1.0e18])     # Number Densities, m^-3
H =  np.array([8000.0, 9000.0, 8500.0, 12000.0, 7000.0, 20000.0])   # Scale heights, m
m_atom = np.array([28.0, 14.0, 16.0, 4.0, 40.0, 1.0]) * 1.660539e-27# Atomic mass units, kg


# Sputtering parameters (per-species) for placeholder yield function:
# Each species has (E_threshold_J, alpha, beta) for Y ~ alpha*(E - Eth)^beta (if E>Eth)
sput_params = {
    'N2':  (1e-18, 1e-2, 0.5),
    'N':   (5e-19, 5e-3, 0.5),
    'O':   (5e-19, 5e-3, 0.5),
    'He':  (1e-19, 1e-3, 0.4),
    'Ar':  (2e-18, 2e-2, 0.5),
    'H':   (1e-20, 1e-4, 0.4)
}


def air_mass_density(n_i, m_atom):
    """
    Convert number densities (1/m^3) of each species into
    mass density rho (kg/m^3).
    """
    # n_i and m_atom must be same length
    return np.sum(n_i * m_atom)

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
    
    r_obj = (3*m/(4*np.pi*obj_density))**(1/3)
    A_cross = np.pi * r_obj**2  # m^2, define once

    # Prevent invalid geometry / division by zero
    if r <= R_earth:
        # On impact — return zeros; an event will stop integration
        return [0.0, 0.0, 0.0, 0.0]

    # Local number densities for each species (m^-3)
    alt = r - R_earth
    Temp = 0.000032343*(float(alt)/1000)**4-0.0069351*(float(alt)/1000)**3+0.46678*(float(alt)/1000)**2-10.709*float((alt)/1000)+293.876
    H = k_B * Temp / (m_atom * 9.86)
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

    # mass density of air
    rho_air = air_mass_density(n_i, m_atom)  # kg/m^3

    # Sputtering mass loss
    if v_rel > 0:
        dmdt_sputter = -2.0 * np.pi * r_obj**2 * v_rel * M_t * sum_nY
    else:
        dmdt_sputter = 0.0

    # Thermal ablation mass loss
    if v_rel > 0:
        dmdt_thermal = -(C_h * A_cross * rho_air * (v_rel**3)) / (2.0 * Q_ablation)
    else:
        dmdt_thermal = 0.0

    # Total mass loss
    dmdt = dmdt_sputter + dmdt_thermal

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


# --- (use your existing constants from earlier) ---
# G, M_earth, R_earth, R_obj, m0, M_t, C_d, A_cross, species, n0, H, m_atom, sput_params, etc.
# Also must have system(), rho_from_numberdens(), sputtering_yield(), impact_event defined.


# Use Arrhenius: D(T) = D0 * exp(-E_A / (R * T))
def D_of_T(T):
    if use_effective_D:
        return D_effective
    else:
        return D0 * np.exp(-E_A / (R_gas * T))

# --- Series kernel (truncated) ---
def diffusion_kernel(delta_time, R_ring=R_earth, terms=200):
    """
    Returns scalar f(delta_time, T) value prefactor (sum) as defined by user,
    using D(T_surface). This is the *normalized* series value as function of time.
    This returns the value of the series (same for all n-dependent angles),
    but we will construct an angular kernel by shifting angular coordinate later.
    """
    D = D_of_T(T_surface)
    # compute scalar factor in exponent: D * n^2 * pi^2 * delta / R^2
    # We'll compute f(delta) as per user
    n = np.arange(1, terms + 1)
    expo = np.exp(-D * (n**2) * (np.pi**2) * (delta_time) / (R_ring**2))
    series = np.sum((1.0 / n**2) * expo)
    return (6.0 / np.pi**2) * series

def angular_diffusion_profile(delta_time, angle_grid, R_ring=R_earth, terms=200):
    """
    Build a normalized angular distribution on angle_grid (radians around Earth)
    centered at angle 0 using the eigenfunction method for diffusion on a circle.
    The series you gave is the *coefficients*, but to create a spatial kernel K(phi),
    we use the cosine Fourier series:
      K(phi) = (6/pi^2) * sum_{n=1}^\infty (1/n^2) * exp(-lambda_n * delta) * cos(n*phi)
    where lambda_n = D * n^2 * pi^2 / R^2.
    This yields a real angular kernel with max at phi=0.
    """
    D = D_of_T(T_surface)
    terms = terms
    phi = angle_grid
    K = np.zeros_like(phi, dtype=float)
    n_arr = np.arange(1, terms+1)
    lambdas = D * (n_arr**2) * (np.pi**2) / (R_ring**2)
    for ni, lam in zip(n_arr, lambdas):
        K += (1.0 / (ni**2)) * np.exp(-lam * delta_time) * np.cos(ni * phi)
    K *= (6.0 / np.pi**2)
    # If small negative numerical values appear, clip
    K = np.clip(K, 0.0, None)
    # Normalize so integral over 0..2pi equals 1 (so it's a probability density over angle)
    integral = np.trapz(K, phi)
    if integral > 0:
        K /= integral
    return K

# ---------------------------
# Hook fragmentation into the main solve
# ---------------------------
def simulate_with_fragmentation(t_span, initial_conditions, t_eval,
                                fragment_mass=fragment_mass, max_fragments=max_fragments):
    """
    Runs solve_ivp once, but detects fragmentation events during integration.
    Returns:
      sol_main: solve_ivp result for remaining primary object
      fragments: list of {'t_release', 'state'} dicts for fragment initial states
    """
    fragments = []
    cum_loss = 0.0   # cumulative loss since last fragment
    last_mass = initial_conditions[3]

    def wrapped_system(t, y):
        nonlocal cum_loss, last_mass, fragments

        dydt = system(t, y)
        m_current = y[3]

        # Mass loss during this step relative to previous value
        loss_step = max(0.0, last_mass - m_current)
        cum_loss += loss_step
        last_mass = m_current

        # emit fragments if needed
        while cum_loss >= fragment_mass and len(fragments) < max_fragments:
            # snapshot fragment at this moment
            frag_state = y.copy()
            frag_state[3] = fragment_mass   # assign mass of fragment
            fragments.append({
                't_release': t,
                'state': frag_state.copy()
            })

            # reduce mass of primary object
            y[3] -= fragment_mass
            cum_loss -= fragment_mass

        return dydt

    # Main integration (now smooth, no step-by-step)
    sol_main = solve_ivp(
        wrapped_system,
        t_span,
        initial_conditions,
        t_eval=t_eval,
        events=[impact_event, mass_depleted_event],
        rtol=1e-6, atol=1e-9
    )

    return sol_main, fragments

# ---------------------------
# Simulate main + fragments
# ---------------------------
sol_main, fragments = simulate_with_fragmentation(t_span, initial_conditions, t_eval,
                                                  fragment_mass=fragment_mass,
                                                  max_fragments=max_fragments)

print(f"Created {len(fragments)} fragments during flight.")


# For each fragment, simulate to impact and record landing angle
landing_angles = []
landing_times = []
for idx, frag in enumerate(fragments):
    y_frag0 = frag['state']
    t0_frag = frag['t_release']
    # integrate from t0_frag to some t_final large enough (re-use t_span[1])
    try:
        print(y_frag0)
        sol_f = solve_ivp(system, (t0_frag, t_span[1]), y_frag0,
                          events=[impact_event, mass_depleted_event],
                          rtol=1e-6, atol=1e-9)
    except Exception as e:
        print("Fragment integration failed:", e)
        continue
    # If impact occurred:
    if len(sol_f.t_events[0]) > 0:
        t_imp = sol_f.t_events[0][0]
        y_imp = sol_f.y_events[0][0]  # [r, v, w, m] at impact
        # reconstruct theta by integrating w over the fragment trajectory
        t_array = sol_f.t
        w_arr = sol_f.y[2]
        dt_arr = np.diff(t_array, prepend=t_array[0])
        theta_arr = np.cumsum(w_arr * dt_arr)
        # pick index closest to impact time
        idx_imp = np.argmin(np.abs(t_array - t_imp))
        landing_angles.append(theta_arr[idx_imp] % (2*np.pi))
        landing_times.append(t_imp)
        print("Fragment landed!")
    else:
        # fragment didn't impact in time window; skip or extrapolate
        # we skip it here
        print("No Impact!")
        continue

print(f"Recorded {len(landing_angles)} fragment landings.")

# ---------------------------
# Build surface density from landing_angles + diffusion
# ---------------------------
# Define angular grid around Earth (0..2pi)
n_angles = 720
angle_grid = np.linspace(-np.pi, np.pi, n_angles)  # centered grid
surface_density = np.zeros_like(angle_grid)

# For each landed fragment, add a diffused contribution centered at its angle
for ang0, t_imp in zip(landing_angles, landing_times):
    # time since impact until observation (we choose observation time = t_span[1])
    delta_time = t_span[1] - t_imp
    if delta_time < 0:
        delta_time = 0.0
    # get angular kernel centered at zero
    K = angular_diffusion_profile(delta_time, angle_grid - ang0, R_ring=R_earth, terms=200)
    # assume each fragment contributes equally (or weight by fragment mass if you prefer)
    surface_density += K

# Normalize density to number of fragments or total mass
surface_density /= np.trapz(surface_density, angle_grid)  # normalized to 1
surface_density *= len(landing_angles)  # scale to number of fragments

# ---------------------------
# Plot fragment landing histogram + diffused density on circle
# ---------------------------
fig, axs = plt.subplots(2, 1, figsize=(10, 8))

# simple histogram of raw landing angles
axs[0].hist(landing_angles, bins=36, range=(0, 2*np.pi))
axs[0].set_title("Histogram of landing angles (radians)")
axs[0].set_xlabel("Angle (rad)")
axs[0].set_ylabel("Counts")

# plot diffused density vs angle (convert to degrees for labeling)
axs[1].plot(np.degrees(angle_grid), surface_density)
axs[1].set_title("Diffused fragment surface density vs angle (degrees)")
axs[1].set_xlabel("Angle (degrees)")
axs[1].set_ylabel("Density (fragments per radian normalized)")

# Optionally: create a polar plot showing density around Earth
fig2 = plt.figure(figsize=(6,6))
axp = fig2.add_subplot(111, projection='polar')
axp.plot(angle_grid, surface_density)
axp.set_title("Fragment surface density on Earth (polar view)")
plt.tight_layout()
plt.show()
