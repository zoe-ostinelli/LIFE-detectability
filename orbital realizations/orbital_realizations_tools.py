import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os

R_SUN_AU = 0.004650467260962157
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)

""" Help function """
# Draw a parameter uniformly inside its quoted uncertainty interval.
# If uncertainties are unavailable, the value is kept fixed.

def draw_uniform(value, err1, err2, n, rng, lower=None, upper=None):

    if value is None:
        return None

    if (err1 is None or err2 is None
        or not np.isfinite(err1)
        or not np.isfinite(err2)):
        x = np.full(n, float(value))

    else:
        lo = value - np.abs(err2)
        hi = value + err1

        if lower is not None:
            lo = max(lo, lower)

        if upper is not None:
            hi = min(hi, upper)

        x = rng.uniform(lo, hi, n)

    return x

""" Orbital realizations """

def orbital_realizations(

    a=None,                 # AU
    a_err1=None,
    a_err2=None,

    e=None,
    e_err1=None,
    e_err2=None,

    inc=None,               # deg
    inc_err1=None,
    inc_err2=None,

    omega=None,             # deg
    omega_err1=None,
    omega_err2=None,

    # Only needed if a is unavailable
    period=None,            # days
    period_err1=None,
    period_err2=None,
    mstar=None,             # Msun
    mstar_err1=None,
    mstar_err2=None,

    rstar=None,             # Rsun
    rstar_err1=None,
    rstar_err2=None,

    tstar=None,             # K
    tstar_err1=None,
    tstar_err2=None,

    distance=None,          # pc
    distance_err1=None,
    distance_err2=None,

    # Assumptions   
    A_B=0.45,
    heat_redistribution=1.0,

    omega_is_stellar=True,

    n_realizations=1000,
    n_orbit_points=360,
    seed=None,
):
    
    """
    Input
    ------------------------------------------------------

    a:                   orbital semi-major axis of the planet
    e:                   orbital eccentricity
    inc:                 orbital inclination
    omega:               argument of periastron of the star

    period:              orbital period
    mstar:               stellar mass
    rstar:               stellar radius
    tstar:               stellar effective temperature
    distance:            distance to the star

    A_B:                 Bond albedo of the planet
    heat_redistribution: heat redistribution (f)

    omega_is_stellar:    if True, converts reported stellar argument of periastron to planetary argument (+180°)
    
    n_realizations:      number of orbital realizations
    n_orbit_points:      number of orbit points
    seed:                for reproducibility

    """
    
    t0 = time.perf_counter()
    
    rng = np.random.default_rng(seed)

    # ----- ----- ----- ----- ----- ----- -----
    # 1. Sample stellar/system parameters
    # ----- ----- ----- ----- ----- ----- -----

    if rstar is None or pd.isna(rstar) or tstar is None or pd.isna(tstar) or distance is None or pd.isna(distance):
        raise ValueError(
            "rstar, tstar and distance are required."
        )

    rstar_s = draw_uniform(
        rstar, rstar_err1, rstar_err2,
        n_realizations, rng,
        lower=0.0
    )

    tstar_s = draw_uniform(
        tstar, tstar_err1, tstar_err2,
        n_realizations, rng,
        lower=0.0
    )

    distance_s = draw_uniform(
        distance, distance_err1, distance_err2,
        n_realizations, rng,
        lower=0.0
    )

    # ----- ----- ----- ----- ----- ----- -----
    # 2. Semi-major axis
    # ----- ----- ----- ----- ----- ----- -----

    if a is not None and not pd.isna(a):

        a_s = draw_uniform(
            a, a_err1, a_err2,
            n_realizations, rng,
            lower=0.0
        )

    else:

        # Carrion-Gonzalez+2021:
        # if a is unavailable, derive it from P and Mstar
        if period is None or pd.isna(period) or mstar is None or pd.isna(mstar):
            raise ValueError(
                "If a is unavailable, period and mstar are required."
            )

        P_s = draw_uniform(
            period, period_err1, period_err2,
            n_realizations, rng,
            lower=0.0
        )

        M_s = draw_uniform(
            mstar, mstar_err1, mstar_err2,
            n_realizations, rng,
            lower=0.0
        )

        # Kepler's 3rd law:
        #
        # a^3 = Mstar * P^2
        #
        # for:
        # a     in AU
        # Mstar in Msun
        # P     in years
        #
        # Planet mass neglected here.
        P_year = P_s / 365.25

        a_s = (M_s * P_year**2) ** (1.0 / 3.0)

    # ----- ----- ----- ----- ----- ----- -----
    # 3. Eccentricity
    # ----- ----- ----- ----- ----- ----- -----

    if e is None or pd.isna(e):

        # Paper assumption for unknown e
        e_s = rng.uniform(
            0.0,
            1.0,
            n_realizations
        )

    else:

        e_s = draw_uniform(
            e, e_err1, e_err2,
            n_realizations, rng,
            lower=0.0,
            upper=np.nextafter(1.0, 0.0)
        )

    # ----- ----- ----- ----- ----- ----- -----
    # 4. Inclination
    # ----- ----- ----- ----- ----- ----- -----

    if inc is None or pd.isna(inc):

        # Isotropic orbital orientation:
        # cos(i) uniform in [-1, 1]
        cos_i = rng.uniform(
            -1.0,
            1.0,
            n_realizations
        )

        inc_s = np.arccos(cos_i)       # radians

    else:

        inc_deg = draw_uniform(
            inc, inc_err1, inc_err2,
            n_realizations, rng,
            lower=0.0,
            upper=180.0
        )

        inc_s = np.deg2rad(inc_deg)

    # ----- ----- ----- ----- ----- ----- -----
    # 5. Argument of periastron
    # ----- ----- ----- ----- ----- ----- -----

    if omega is None or pd.isna(omega):

        # Unknown planetary argument of periastron
        omega_p = rng.uniform(
            0.0,
            2.0 * np.pi,
            n_realizations
        )

    else:

        omega_deg = draw_uniform(
            omega, omega_err1, omega_err2,
            n_realizations, rng
        )

        # Carrion-Gonzalez+ assume NASA Archive omega generally
        # corresponds to the STAR.
        #
        # omega_planet = omega_star + 180 deg
        if omega_is_stellar:
            omega_deg = omega_deg + 180.0

        omega_deg %= 360.0

        omega_p = np.deg2rad(omega_deg)

    # ----- ----- ----- ----- ----- ----- -----
    # 6. Orbital positions
    # ----- ----- ----- ----- ----- ----- -----

    # Paper: 360 points, Delta nu = 1 degree
    nu = np.linspace(
        0.0,
        2.0 * np.pi,
        n_orbit_points,
        endpoint=False
    )

    # Make everything 2-D:
    #
    # realization x orbital position

    a2 = a_s[:, None]
    e2 = e_s[:, None]
    i2 = inc_s[:, None]
    omega2 = omega_p[:, None]
    nu2 = nu[None, :]

    # ----- ----- ----- ----- ----- ----- -----
    # 7. True planet-star distance r
    # ----- ----- ----- ----- ----- ----- -----

    r = (
        a2 * (1.0 - e2**2)
        /
        (1.0 + e2 * np.cos(nu2))
    )

    # r: AU
    # shape = (N_realizations, N_orbit_points)

    # ----- ----- ----- ----- ----- ----- -----
    # 8. Sky-projected planet-star separation
    # ----- ----- ----- ----- ----- ----- -----

    argument = omega2 + nu2

    projected_sep_au = (
        r
        * np.sqrt( 
            1.0
            - (
                np.sin(argument)**2
                * np.sin(i2)**2
            )
        )
    )

    # ----- ----- ----- ----- ----- ----- -----
    # 9. Angular separation
    # ----- ----- ----- ----- ----- ----- -----

    # 1 AU at 1 pc = 1 arcsec
    sep_arcsec = (
        projected_sep_au
        / distance_s[:, None]
    )

    sep_mas = 1000.0 * sep_arcsec

    sep_rad = (
        sep_arcsec
        * ARCSEC_TO_RAD
    )

    # ----- ----- ----- ----- ----- ----- -----
    # 10. Equilibrium temperature
    # ----- ----- ----- ----- ----- ----- -----

    rstar_au = (
        rstar_s[:, None]
        * R_SUN_AU
    )

    Teq = (
        tstar_s[:, None]
        * (
            (1.0 - A_B)
            / (4.0 * heat_redistribution)
        )**0.25
        * np.sqrt(
            rstar_au / r
        )
    )
    
    # ----- ----- ----- ----- ----- ----- -----
    # 11. Median values and errors
    # ----- ----- ----- ----- ----- ----- -----

    r_med = np.median(r)
    s_med = np.median(projected_sep_au)
    Teq_med = np.median(Teq)

    r_p16, r_p84 = np.percentile(r, [16, 84])
    r_err_minus = r_med - r_p16
    r_err_plus = r_p84 - r_med

    s_p16, s_p84 = np.percentile(projected_sep_au, [16, 84])
    s_err_minus = s_med - s_p16
    s_err_plus = s_p84 - s_med

    Teq_p16, Teq_p84 = np.percentile(Teq, [16, 84])
    Teq_err_minus = Teq_med - Teq_p16
    Teq_err_plus = Teq_p84 - Teq_med


    # ----- ----- ----- ----- ----- ----- -----
    # 13. time computation
    # ----- ----- ----- ----- ----- ----- -----
    elapsed_time = time.perf_counter() - t0
    
    return {
        "execution_time_sec": elapsed_time,

        # sampled parameters, one per realization
        "a_au": a_s,
        "e": e_s,
        "inc_rad": inc_s,
        "inc_deg": np.rad2deg(inc_s),
        "omega_p_rad": omega_p,
        "omega_p_deg": np.rad2deg(omega_p),

        "rstar_rsun": rstar_s,
        "tstar_K": tstar_s,
        "distance_pc": distance_s,

        # orbital grid
        "true_anomaly_rad": nu,
        "true_anomaly_deg": np.rad2deg(nu),

        # quantities at every orbital position
        "r_au": r,
        "projected_sep_au": projected_sep_au,

        "sep_arcsec": sep_arcsec,
        "sep_mas": sep_mas,
        "sep_rad": sep_rad,

        "Teq_K": Teq,

        # median values and errors        
        "r_med_au": r_med,
        "s_med_au": s_med,
        "Teq_med_K": Teq_med,
        
        "r_p16": r_p16, 
        "r_p84": r_p84,
        "s_p16": s_p16, 
        "s_p84": s_p84,
        "Teq_p16": Teq_p16, 
        "Teq_p84": Teq_p84,

        "r_err_minus": r_err_minus,
        "r_err_plus": r_err_plus,
        "s_err_minus": s_err_minus,
        "s_err_plus": s_err_plus,
        "Teq_err_minus": Teq_err_minus,
        "Teq_err_plus": Teq_err_plus
    }
