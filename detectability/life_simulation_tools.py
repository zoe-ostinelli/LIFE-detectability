import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import lifesim
import astropy

from lifesim.util.radiation import black_body
from lifesim.util.habitable import single_habitable_zone

""" Simulation Parameters """

scenario = "baseline"
spectral_resolution = 50
minimum_wavelength = 4.0   # micron
maximum_wavelength = 18.5  # micron

""" Set Up the LIFEsim Pipeline """

bus = lifesim.Bus()
bus.data.options.set_scenario(scenario)
bus.data.options.set_manual(spec_res=spectral_resolution)
bus.data.options.set_manual(wl_min=minimum_wavelength)
bus.data.options.set_manual(wl_max=maximum_wavelength)

instrument = lifesim.Instrument(name="inst")
transm = lifesim.TransmissionMap(name="transm")
exo = lifesim.PhotonNoiseExozodi(name="exo")
local = lifesim.PhotonNoiseLocalzodi(name="local")
star = lifesim.PhotonNoiseStar(name="star")

bus.add_module(instrument)
bus.add_module(transm)
bus.add_module(exo)
bus.add_module(local)
bus.add_module(star)

bus.connect(("inst", "transm"))
bus.connect(("inst", "exo"))
bus.connect(("inst", "local"))
bus.connect(("inst", "star"))
bus.connect(("star", "transm"))

instrument.apply_options()

wl_bins = instrument.data.inst["wl_bins"]
wl_bin_widths = instrument.data.inst["wl_bin_widths"]

""" Detectability function """

def lifesim_blackbody_detectability(
    planet_name="Exoplanet Target",
    
    planet_radius = 1.0,            # Earth radii
    planet_temperature = 276.0,     # K
    separation = 1.0,               # AU
    
    star_distance = 10.0,           # pc
    star_temperature = 5778.0,      # K
    star_radius = 1.0,              # Solar radii
    star_ecliptic_latitude = 0.78,  # rad
    
    exozodi_level=3.0,             # zodis
    
    target_snr=7.0,
    reference_integration_time=3600.0, # s
    maximum_integration_time=100.0     # h
):
    """
    Input
    ----------------------------------------------------------------------------------

    planet_name:                        target name

    planet_radius:                      planet radius
    planet_temperature:                 planet equilibrium temperature
    separation:                         sky-projected planet-star separation (=a for circular orbits)
    
    star_distance:                      distance to the star
    star_temperature:                   stellar effective temperature
    star_radius:                        stellar radius
    star_ecliptic_latitude:             ecliptic latitude (flat plane of Earth's orbit around the Sun as reference line)
    
    exozodi_level:                      exozodi level (Solar System dust level as reference)
    
    target_snr:                         signal-to-noise ratio target
    reference_integration_time:         time to compute the initial snr
    maximum_integration_time:           maximum time to reach the target snr
    
    """
    
    planet_angular_separation = separation / star_distance

    # Set the Target

    _, _, stellar_luminosity, _, _, _ = single_habitable_zone(
        model=bus.data.options.models["habitable"],
        temp_s=star_temperature,
        radius_s=star_radius
    )

    bus.data.single["temp_s"] = star_temperature
    bus.data.single["radius_s"] = star_radius
    bus.data.single["distance_s"] = star_distance
    bus.data.single["lat"] = star_ecliptic_latitude
    bus.data.single["z"] = exozodi_level
    bus.data.single["angsep"] = planet_angular_separation
    bus.data.single["l_sun"] = stellar_luminosity

    # Generate the Planet Flux with LIFEsim black_body
    
    flux_planet_bb = black_body(
        mode="planet",
        bins=wl_bins,
        width=wl_bin_widths,
        temp=planet_temperature,
        radius=planet_radius,
        distance=star_distance
    )

    # Calculate S/N for a given Baseline
    
    def calculate_snr_for_baseline(
        baseline,
        flux_planet_bb,
        integration_time=reference_integration_time
    ):
        instrument.apply_baseline(baseline=baseline)

        _, _, t_map, _, _ = transm.transmission_map(map_selection=["tm3"])
        instrument.data.inst["t_map"] = t_map

        transm_eff, transm_noise = transm.transmission_efficiency(index=None)

        planet_signal = (
            flux_planet_bb
            * transm_eff
            * integration_time
            * instrument.data.inst["eff_tot"]
            * instrument.data.inst["telescope_area"]
        )

        planet_noise = (
            flux_planet_bb
            * transm_noise
            * integration_time
            * instrument.data.inst["eff_tot"]
            * instrument.data.inst["telescope_area"]
            * 2
        )
        
        stellar_leakage = star.noise(index=None)
        local_zodi_noise = local.noise(index=None)
        exozodi_noise = exo.noise(index=None)

        background_noise = (
            stellar_leakage
            + local_zodi_noise
            + exozodi_noise
        ) * integration_time * instrument.data.inst["eff_tot"] * 2

        total_noise = background_noise + planet_noise

        snr_per_bin = np.sqrt(planet_signal**2 / total_noise)
        snr_integrated = np.sqrt(np.sum(snr_per_bin**2))

        return {
            "snr_integrated": snr_integrated,
            "snr_per_bin": snr_per_bin,
            "planet_signal": planet_signal,
            "planet_noise": planet_noise,
            "background_noise": background_noise,
            "total_noise": total_noise
        }

    # Optimize the Baseline
    
    baseline_min = bus.data.options.array["bl_min"]
    baseline_max = bus.data.options.array["bl_max"]

    baseline_coarse = np.linspace(baseline_min, baseline_max, 20)
    snr_coarse = np.array([
        calculate_snr_for_baseline(baseline=baseline,
            flux_planet_bb=flux_planet_bb
        )["snr_integrated"]
        for baseline in baseline_coarse
    ])

    i_best = np.argmax(snr_coarse)
    i_left = max(i_best - 1, 0)
    i_right = min(i_best + 1, len(baseline_coarse) - 1)

    baseline_fine = np.linspace(baseline_coarse[i_left], baseline_coarse[i_right], 20)
    snr_fine = np.array([
        calculate_snr_for_baseline(
            baseline=baseline,
            flux_planet_bb=flux_planet_bb
        )["snr_integrated"]
        for baseline in baseline_fine
    ])

    optimal_baseline = baseline_fine[np.argmax(snr_fine)]
    
    opt_result = calculate_snr_for_baseline(
        baseline=optimal_baseline,
        flux_planet_bb=flux_planet_bb)

    # Calculate the required integration time

    snr_reference = opt_result["snr_integrated"]
    required_time_hours = (
        reference_integration_time * (target_snr / snr_reference)**2 / 3600.0)
    
    # Apply the detection criterion
    
    detectable = required_time_hours < maximum_integration_time

    # Outputs

    return {
        "planet_name": planet_name,
        "planet_radius": planet_radius,
        "planet_temperature": planet_temperature,
        
        "stellar_luminosity": stellar_luminosity,
        
        "angular_separation_arcsec": planet_angular_separation,
        
        "optimal_baseline": optimal_baseline,
        "snr_reference": snr_reference,
        
        "required_time_hours": required_time_hours,
        
        "detectable": detectable,
        
        "target_snr": target_snr,
        "maximum_integration_time": maximum_integration_time,
        "wl_bins": wl_bins,
        "wl_bin_widths": wl_bin_widths,
        "flux_planet_bb": flux_planet_bb,
        "baseline_coarse": baseline_coarse,
        "snr_coarse": snr_coarse,
        "baseline_fine": baseline_fine,
        "snr_fine": snr_fine,
        "opt_result": opt_result
    }

""" Plots """

def plot_lifesim_results(res, save_dir=None, show_plot=False):

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    fig.suptitle(f"{res['planet_name']}", fontsize=14, fontweight="bold")

    # Plot 1: Blackbody Planet Flux
    axes[0].plot(
        res["wl_bins"] * 1e6,
        res["flux_planet_bb"] / res["wl_bin_widths"],
        color="black"
    )
    axes[0].set_xlabel(r"Wavelength [$\mu$m]")
    axes[0].set_ylabel(r"Photon flux density [ph s$^{-1}$ m$^{-2}$ m$^{-1}$]")
    axes[0].set_title( 
        f"R_p={res['planet_radius']:.3f}$\,R_\oplus$, " 
        f"$T_p={res['planet_temperature']:.3f}$ K"
    )

    # Plot 2: S/N vs Baseline
    axes[1].plot(res["baseline_coarse"], res["snr_coarse"], marker="o", color="black", label="Coarse Search")
    axes[1].plot(res["baseline_fine"], res["snr_fine"], marker=".", color="orange", ms=4.0, label="Fine Search")
    axes[1].axvline(res["optimal_baseline"], color="red", linestyle="--")
    axes[1].set_xlabel("Nulling baseline [m]")
    axes[1].set_ylabel("Integrated S/N (1 h)")
    axes[1].set_title(f"Baseline Optimization (Opt S/N = {res['snr_reference']:.3f})")
    axes[1].legend()

    # Plot 3: S/N per Wavelength Bin
    axes[2].step(
        res["wl_bins"] * 1e6,
        res["opt_result"]["snr_per_bin"],
        where="mid",
        color="black",
    )
    axes[2].set_xlabel(r"Wavelength [$\mu$m]")
    axes[2].set_ylabel("S/N per wavelength bin (1 h)")
    axes[2].set_title("LIFE S/N")

    plt.tight_layout()
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, f"{res["planet_name"]}_lifesim_plots.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
    
    if show_plot:
        plt.show()
        print(f" TARGET: {res['planet_name']}")
        print(f"=" * 50)
        print(f"Angular Separation       : {res['angular_separation_arcsec']:.4f} arcsec")
        print(f"Stellar Luminosity       : {res['stellar_luminosity']:.3f} L_sun")
        print(f"Optimal Baseline         : {res['optimal_baseline']:.2f} m")
        print(f"Integrated S/N in 1 h    : {res['snr_reference']:.3f}")
        print(f"Integration time for S/N={res['target_snr']:.1f}:"
            f"{res['required_time_hours']:.2f} h")
        print(f"Detectable with LIFE (< {res['maximum_integration_time']} h):"
            f"{res['detectable']}")
    else:
        plt.close(fig)
    
