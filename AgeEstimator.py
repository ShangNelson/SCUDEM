import numpy as np


def decompact_thickness(depth_m, phi0=0.6, c=0.4):
    T0 = depth_m + (phi0 / (1 - phi0)) * (1 - np.exp(-c * depth_m)) / c
    return T0

def estimate_age(depth_m,
                 rate_dist=("uniform", 1e-4, 1e-2),
                 n_samples=20000,
                 use_compaction=False,
                 phi0=0.6,
                 c=0.4):

    rng = np.random.default_rng()

    model_depth = (
        decompact_thickness(depth_m, phi0=phi0, c=c)
        if use_compaction else depth_m
    )

    if rate_dist[0] == "uniform":
        _, low, high = rate_dist
        rates = rng.uniform(low, high, size=n_samples)

    elif rate_dist[0] == "lognormal":
        _, mu, sigma = rate_dist
        rates = np.exp(rng.normal(mu, sigma, size=n_samples))

    else:
        raise ValueError("rate_dist must be 'uniform' or 'lognormal'")

    ages = model_depth / rates

    return {
        "median_yr": float(np.median(ages)),
        "ci95": (float(np.percentile(ages, 2.5)),
                 float(np.percentile(ages, 97.5))),
        "samples": ages
    }

def EstimateCompacted(depth, min_rate, max_rate, surface_porosity, compaction_rate, samples = 30000, distrubution = "uniform"):
    
    rate = (distrubution, min_rate, max_rate)  # 0.5–5 mm/yr uniform or lognormal

    result = estimate_age(
        depth_m=depth,
        rate_dist=rate,
        n_samples=samples,
        use_compaction=True,   # turn compaction on/off
        phi0=surface_porosity, # Surface Porosity
        c=compaction_rate # Compaction rate
    )
    return (depth, result['median_yr'], result['ci95'][0], result['ci95'][1])


def EstimateSimplistic(depth, min_rate, max_rate, samples = 30000, distrubution = "uniform"):
    
    rate = (distrubution, min_rate, max_rate)  # 0.5–5 mm/yr uniform or lognormal

    result = estimate_age(
        depth_m=depth,
        rate_dist=rate,
        n_samples=samples,
        use_compaction=False,   # turn compaction on/off
    )
    return (depth, result['median_yr'], result['ci95'][0], result['ci95'][1])

#print(f"\nEstimated age for depth={depth} m")
#print(f"Median age: {result['median_yr']:.0f} years")
#print(f"95% range: {result['ci95'][0]:.0f} – {result['ci95'][1]:.0f} years")
