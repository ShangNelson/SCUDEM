import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---------------------------
# CONSTANTS (edit these)
# ---------------------------
G   = 6.67430e-11      # m^3 kg^-1 s^-2
M_earth = 5.972e24     # kg
R_earth = 6371000.0    # m
altitude = 150000

spread_sigma = 1e-2

sputtering_scaler = 1

# Object properties
R_obj = 0.001            # object radius (m) -- cross-sectional area = pi*R_obj^2
M_t = 28.0 * 1.660539e-27  # average atomic mass in kg (example: ~28 u -> N2). Edit as required.


# ---- Thermal ablation parameters ----
C_h = 0.1        # heat transfer coefficient (tune 0.05-0.3)
Q_ablation = 1e7 # J/kg (tune 1e6 - 1e8 depending on material)
A_cross = np.pi * R_obj**2  # m^2, define once


# Aerodynamics / drag
C_d = 0.4

use_effective_D = True
D_effective = 1e6


# --- Fragmentation parameters (tweak these) ---
fragment_mass = 0.01   # kg per fragment created (lower = more fragments)
max_fragments = 1000   # safety cap
min_fragment_mass = 1e-3

# ---------------------------
# Initial conditions & time span
# ---------------------------
r0 = R_earth+altitude      # initial radius (m)
v0 = -1600        # initial radial velocity (m/s)
w0 = 0.003      # initial angular velocity (rad/s)
m0 = 5.07e-7             # initial mass, kg
initial_conditions = [r0, v0, w0, m0]


# --- Diffusion parameters (placeholders) ---
D0 = 1.48e-5           # m^2/s (user gave this; units must be checked)
E_A = 5e4              # J/mol (placeholder activation energy)
R_gas = 8.314462618    # J/(mol*K) universal gas constant
T_surface = 300.0      # K (temperature for diffusion)

# Atmosphere reference number densities (surface values) and scale heights (m)
# Species: N2, N, O, He, Ar, H
# Values are illustrative; replace with accurate data if needed.
species = ['N2', 'N', 'O', 'He', 'Ar', 'H']
n0 = np.array([2.68e25, 5.0e23, 1.0e23, 5.0e19, 2.5e21, 1.0e18])  # m^-3 (example)
H =  np.array([8500.0, 8500.0, 8500.0, 11000.0, 8400.0, 20000.0])  # scale heights (m)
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
m_min = 1e-20  # kg


# Helper to compute mass density from number densities if needed (for drag)
def rho_from_numberdens(n_i_array, species_list, m_atom_array):
    """
    Convert number densities (m^-3) to mass density (kg/m^3) by summing n_i * m_atom_i.
    """
    return np.sum(n_i_array * m_atom_array)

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
    return alpha * sputtering_scaler * (E_J - Eth)**beta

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

    # mass density of air
    rho_air = air_mass_density(n_i, m_atom)  # kg/m^3

    # Sputtering mass loss
    if v_rel > 0:
        dmdt_sputter = -2.0 * np.pi * R_obj**2 * v_rel * M_t * sum_nY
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


t_span = (0.0, 20000.0)                 # seconds
t_eval = np.linspace(t_span[0], t_span[1], 8000)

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
rTraj = r - R_earth

# Compute theta(t) by integrating angular velocity
# (cumulative trapezoidal integration is good here)
theta = np.cumsum(w * np.diff(sol.t, prepend=sol.t[0]))

# Remove 2π jumps so polar plotting looks smooth
theta = np.unwrap(theta)

# Create the list of (radius, theta) tuples
trajectory_polar = list(zip(rTraj, theta))

# ---------------------------
# Plotting (r, v, w, m, trajectory) together
# ---------------------------
fig, axs = plt.subplots(5, 1, figsize=(9, 14))

axs[0].plot(sol.t, rTraj)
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


fig = plt.figure(figsize=(6,6))
ax = fig.add_subplot(111, projection='polar')

# Unzip back into arrays for plotting
r_vals, theta_vals = zip(*trajectory_polar)

ax.plot(theta_vals, r_vals, linewidth=1.4)

ax.set_rmin(0)
ax.set_title("Trajectory in Polar Coordinates")


# ---------------------------
# Report events (if any)
# ---------------------------
if sol.t_events[0].size > 0:
    print(f"Impact event at t = {sol.t_events[0][0]:.2f} s")
if sol.t_events[1].size > 0:
    print(f"Mass depleted event at t = {sol.t_events[1][0]:.2f} s")
    
    
    
# Once the solver finishes (and hit_earth event has fired):
if len(sol.t_events) >= 1 and len(sol.t_events[0]) >= 1:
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
        integral = np.trapezoid(K, phi)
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

    # Precompute main angular position vs time
    dt_main = np.diff(sol_main.t, prepend=sol_main.t[0])
    theta_main = np.cumsum(sol_main.y[2] * dt_main)

    # Get main impact time index
    impact_idx_main = np.argmin(np.abs(sol_main.t - sol_main.t_events[0][0]))
    theta_impact_main = theta_main[impact_idx_main]

    landing_angles = []
    landing_times = []

    for frag in fragments:
        # landing time of fragment = time of release? No:
        # Fragments fall essentially along the same trajectory timing is small difference.
        t_release = frag['t_release']
        idx_release = np.argmin(np.abs(sol_main.t - t_release))

        # Compute fragment angle (identical dynamics assumption)
        theta_frag = theta_main[idx_release] + (theta_impact_main - theta_main[idx_release])
        theta_frag += np.random.normal(0, spread_sigma)
        theta_frag = theta_frag % (2*np.pi)

        landing_angles.append(theta_frag)
        landing_times.append(sol_main.t_events[0][0])  # same as main impact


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
    surface_density /= np.trapezoid(surface_density, angle_grid)  # normalized to 1
    surface_density *= len(landing_angles)  # scale to number of fragments
    '''
    # ---------------------------
    # DEBUG + SAFE TESTS (paste right after simulate_with_fragmentation call)
    # ---------------------------

    # Basic diagnostics
    print("===== DEBUG: fragmentation + diffusion check =====")
    print("Initial mass m0:", m0)
    # main mass after integration (sol_main may be either sol or sol_main depending on your run)
    try:
        final_main_mass = sol_main.y[3, -1]
    except Exception:
        # fallback if shapes differ / single point
        final_main_mass = np.asarray(sol_main.y)[3]
    print("Final main mass:", final_main_mass)
    print("Total mass lost from main:", max(0.0, m0 - final_main_mass))

    print("Fragments created (from simulate_with_fragmentation):", len(fragments))
    if len(fragments) > 0:
        # show first few fragment release times and masses
        for i, frag in enumerate(fragments[:10]):
            print(f" frag[{i}]: t_release={frag['t_release']:.4e}, mass={frag['state'][3]:.4e}")

    # If no fragments were created, do two small tests:
    #  A) quick test: lower fragment_mass threshold to see if fragmentation logic works
    #  B) quick forced-fragment run: manually create N_dummy fragments at mid-flight state to test landing+diffusion logic

    if len(fragments) == 0:
        print("\nNo fragments created. Running quick diagnostics / forced-tests...")

        # A) test lowering threshold (no re-run of full sim; just show how many fragments would have been created
        # compute total mass lost and estimate fragments if using smaller threshold:
        total_mass_lost = max(0.0, m0 - final_main_mass)
        for test_thresh in [1e-4, 1e-5, 1e-6]:
            est_count = int(np.floor(total_mass_lost / test_thresh))
            print(f" If fragment_mass = {test_thresh:.0e} kg -> estimated fragments = {est_count}")

        # B) forced fragment test: create N_dummy fragments from main flight state near mid-point to test landing/diffusion pipeline
        # pick a time near half of trajectory if available
        tvals = np.asarray(sol_main.t)
        if tvals.size > 1:
            mid_idx = len(tvals)//2
            y_mid = np.asarray(sol_main.y)[:, mid_idx].copy()
        else:
            # fallback: use initial state if main trajectory degenerate
            y_mid = np.array(initial_conditions, dtype=float).copy()

        N_dummy = 20
        forced_fragments = []
        for i in range(N_dummy):
            # spread small angular perturbation into initial angular velocity w to create slightly different landing angles
            frag_state = y_mid.copy()
            frag_state[3] = 1e-3  # small fragment mass
            # tiny random perturbation to angular velocity so they separate
            frag_state[2] = frag_state[2] + (i - N_dummy/2) * 1e-4
            forced_fragments.append({'t_release': tvals[mid_idx] if tvals.size>1 else 0.0, 'state': frag_state})

        print(f" Created {len(forced_fragments)} forced fragments at t={tvals[mid_idx] if tvals.size>1 else 0.0:.2f} for testing.")

        # Quick run: integrate forced fragments to impact and collect landing angles (same as your real loop)
        landing_angles_test = []
        landing_times_test = []
        for frag in forced_fragments:
            try:
                sol_f = solve_ivp(system, (frag['t_release'], t_span[1]), frag['state'],
                                events=[impact_event, mass_depleted_event], rtol=1e-6, atol=1e-9)
                print("Integration successful")
            except Exception as e:
                print("  forced fragment integration failed:", e)
                continue
            if sol_f.t_events[0].size > 0:
                t_imp = sol_f.t_events[0][0]
                t_array = sol_f.t
                w_arr = sol_f.y[2]
                dt_arr = np.diff(t_array, prepend=t_array[0])
                theta_arr = np.cumsum(w_arr * dt_arr)
                idx_imp = np.argmin(np.abs(t_array - t_imp))
                landing_angles_test.append(theta_arr[idx_imp] % (2*np.pi))
                landing_times_test.append(t_imp)

        print(f" forced fragments that landed: {len(landing_angles_test)}/{len(forced_fragments)}")
        # If forced fragments landed, run diffusion kernel diagnostic on them
        if len(landing_angles_test) > 0:
            # angular grid quick check
            n_angles = 360
            angle_grid_test = np.linspace(-np.pi, np.pi, n_angles)
            surface_density_test = np.zeros_like(angle_grid_test)
            for ang0, t_imp in zip(landing_angles_test, landing_times_test):
                delta_time = t_span[1] - t_imp
                if delta_time < 0:
                    delta_time = 0.0
                K = angular_diffusion_profile(delta_time, angle_grid_test - ang0, R_ring=R_earth, terms=200)
                print("  kernel sum check:", np.trapz(K, angle_grid_test), "min,max:", K.min(), K.max())
                surface_density_test += K
            surface_density_test /= np.trapz(surface_density_test, angle_grid_test)
            surface_density_test *= len(landing_angles_test)
            print(" surface_density_test min/max:", surface_density_test.min(), surface_density_test.max())

        # Finally give suggestions
        print("\nSuggested immediate fixes (pick one or more):")
        print(" 1) Lower fragment_mass to e.g. 1e-4 or 1e-5 to see fragments (temporary test).")
        print(" 2) Temporarily scale sputtering yields (alpha values) by a large factor to force erosion for testing, e.g.:")
        print("      for k in sput_params: sput_params[k] = (sput_params[k][0], sput_params[k][1]*1e6, sput_params[k][2])")
        print(" 3) If fragments get created but few land, increase t_span end time to allow more flight time.")
        print(" 4) Ensure use_effective_D = True and D_effective is large (e.g., 1e6) for visible diffusion.")
        print("====================================================\n")

    # If we DID get real fragments, also sanity-check kernel and convolution:
    if len(fragments) > 0 and len(landing_angles) > 0:
        # kernel diagnostic for first landing
        test_phi = angle_grid
        K_test = angular_diffusion_profile( (t_span[1] - landing_times[0]), test_phi - landing_angles[0], R_ring=R_earth, terms=200 )
        print("Kernel sum (first landing):", np.trapz(K_test, test_phi))
        print("Kernel min/max:", K_test.min(), K_test.max())
        # convolution safety
        deposit_profile = np.zeros_like(angle_grid)
        deposit_profile[np.argmin(np.abs(angle_grid - (landing_angles[0]-np.pi)))] = 1.0  # tiny check delta
        diffed = np.convolve(deposit_profile, K_test, mode='same')
        print("Convolution min/max:", diffed.min(), diffed.max())
    '''
    # ---------------------------
    # Plot fragment landing histogram + diffused density on circle
    # ---------------------------
    fig, axs = plt.subplots(2, 1, figsize=(10, 8))

    # simple histogram of raw landing angles
    axs[0].hist(landing_angles, bins=360, range=(0, 2*np.pi))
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
