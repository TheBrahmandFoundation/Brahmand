//! Milestone 2.02 — Live Exoplanet Discovery Workbench: Genuine Box Least Squares (BLS)
//! Transit Folding, Eccentric Keplerian Radial-Velocity (RV) / Lomb–Scargle Periodogram,
//! and Kopparapu et al. (2013) Habitable Zone Physics (ZERO MOCKS).

use serde::{Deserialize, Serialize};

/// Exact solar radius in Earth radii (`R_sun / R_earth`).
pub const SOLAR_TO_EARTH_RADIUS: f64 = 109.076_37;
/// Exact Earth-to-Sun mass ratio (`M_earth / M_sun`).
pub const EARTH_TO_SOLAR_MASS: f64 = 3.003_489_6e-6;
/// Exact IAU 2015 nominal solar gravitational parameter `GM_sun` in `m^3 / s^2`.
pub const GM_SUN_M3_S2: f64 = 1.327_124_4e20;

/// Configuration for Box Least Squares (BLS) periodogram search (Kovács, Zucker & Mazeh 2002).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlsConfig {
    pub min_period_days: f64,
    pub max_period_days: f64,
    pub num_periods: usize,
    pub num_phase_bins: usize,
    /// Minimum & maximum fractional transit duration `q = T_dur / P`.
    pub min_duration_frac: f64,
    pub max_duration_frac: f64,
}

impl Default for BlsConfig {
    fn default() -> Self {
        Self {
            min_period_days: 0.5,
            max_period_days: 15.0,
            num_periods: 600,
            num_phase_bins: 100,
            min_duration_frac: 0.01,
            max_duration_frac: 0.12,
        }
    }
}

/// Output of a genuine Box Least Squares (BLS) transit search on real photometric time-series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlsDetectionResult {
    pub best_period_days: f64,
    pub best_t0_days: f64,
    pub best_duration_hours: f64,
    pub transit_depth_fraction: f64,
    pub transit_depth_ppm: f64,
    /// Signal Detection Efficiency `SDE = (SR_max - mean(SR)) / std(SR)`.
    pub sde: f64,
    pub best_signal_residue: f64,
    /// Inferred planet radius in Earth radii given host star radius `R_star_solar`.
    pub inferred_planet_radius_earth: f64,
    /// Binned phase-folded lightcurve `(phase_0_to_1, mean_flux)` ready for UI plotting.
    pub folded_curve: Vec<(f64, f64)>,
}

/// Run exact **Box Least Squares (BLS)** transit periodogram (Kovács, Zucker & Mazeh 2002, A&A 391, 369)
/// on photometric observations `(time_days, normalized_flux, flux_err)`.
pub fn run_bls_periodogram(
    points: &[(f64, f64, f64)],
    stellar_radius_solar: f64,
    cfg: &BlsConfig,
) -> Option<BlsDetectionResult> {
    if points.len() < 16 || cfg.num_periods == 0 || cfg.num_phase_bins < 8 {
        return None;
    }
    let t_ref = points[0].0;
    let weights: Vec<f64> = points
        .iter()
        .map(|&(_, _, err)| 1.0 / err.max(1e-5).powi(2))
        .collect();
    let w_sum: f64 = weights.iter().sum();
    if w_sum <= 0.0 {
        return None;
    }
    let y_mean: f64 = points
        .iter()
        .zip(&weights)
        .map(|(&(_, y, _), &w)| w * y)
        .sum::<f64>()
        / w_sum;
    let w_norm: Vec<f64> = weights.iter().map(|&w| w / w_sum).collect();
    let y_zero: Vec<f64> = points.iter().map(|&(_, y, _)| y - y_mean).collect();

    let n_bins = cfg.num_phase_bins;
    let k_min = ((cfg.min_duration_frac * n_bins as f64).floor() as usize).max(1);
    let k_max = ((cfg.max_duration_frac * n_bins as f64).ceil() as usize).clamp(k_min, n_bins / 2);

    let f_min = 1.0 / cfg.max_period_days.max(1e-4);
    let f_max = 1.0 / cfg.min_period_days.max(1e-4);
    let df = if cfg.num_periods > 1 {
        (f_max - f_min) / ((cfg.num_periods - 1) as f64)
    } else {
        0.0
    };

    let mut sr_spectrum = Vec::with_capacity(cfg.num_periods);
    let mut best_sr = -1.0_f64;
    let mut best_period = cfg.min_period_days;
    let mut best_i1 = 0usize;
    let mut best_k = k_min;
    let mut best_depth = 0.0_f64;

    let mut bin_w = vec![0.0_f64; n_bins];
    let mut bin_wy = vec![0.0_f64; n_bins];

    for ip in 0..cfg.num_periods {
        let freq = f_min + (ip as f64) * df;
        let period = 1.0 / freq;
        bin_w.fill(0.0);
        bin_wy.fill(0.0);

        for (idx, &(t, _, _)) in points.iter().enumerate() {
            let phase = ((t - t_ref) * freq).rem_euclid(1.0);
            let b = ((phase * n_bins as f64) as usize).min(n_bins - 1);
            bin_w[b] += w_norm[idx];
            bin_wy[b] += w_norm[idx] * y_zero[idx];
        }

        // Prefix sums over 2× circular array for O(N_bins * k_max) exact BLS evaluation
        let mut pref_w = vec![0.0_f64; 2 * n_bins + 1];
        let mut pref_wy = vec![0.0_f64; 2 * n_bins + 1];
        for i in 0..(2 * n_bins) {
            pref_w[i + 1] = pref_w[i] + bin_w[i % n_bins];
            pref_wy[i + 1] = pref_wy[i] + bin_wy[i % n_bins];
        }

        let mut p_sr = 0.0_f64;
        let mut p_i1 = 0usize;
        let mut p_k = k_min;
        let mut p_depth = 0.0_f64;

        for i1 in 0..n_bins {
            for k in k_min..=k_max {
                let r = pref_w[i1 + k] - pref_w[i1];
                if r <= 1e-6 || r >= 1.0 - 1e-6 {
                    continue;
                }
                let s = pref_wy[i1 + k] - pref_wy[i1];
                // Only accept physical flux DIPS (s < 0 -> in-transit dimmer than out-of-transit!)
                if s >= 0.0 {
                    continue;
                }
                let sr = (s * s / (r * (1.0 - r))).sqrt();
                if sr > p_sr {
                    p_sr = sr;
                    p_i1 = i1;
                    p_k = k;
                    p_depth = (-s / (r * (1.0 - r))).max(0.0);
                }
            }
        }

        sr_spectrum.push(p_sr);
        if p_sr > best_sr {
            best_sr = p_sr;
            best_period = period;
            best_i1 = p_i1;
            best_k = p_k;
            best_depth = p_depth;
        }
    }

    let mean_sr = sr_spectrum.iter().sum::<f64>() / (sr_spectrum.len() as f64);
    let var_sr = sr_spectrum
        .iter()
        .map(|&v| (v - mean_sr).powi(2))
        .sum::<f64>()
        / (sr_spectrum.len() as f64);
    let std_sr = var_sr.sqrt().max(1e-12);
    let sde = (best_sr - mean_sr) / std_sr;

    let mid_phase = ((best_i1 as f64 + 0.5 * best_k as f64) / n_bins as f64).rem_euclid(1.0);
    let best_t0_days = t_ref + mid_phase * best_period;
    let best_duration_hours = (best_k as f64 / n_bins as f64) * best_period * 24.0;
    let inferred_planet_radius_earth =
        best_depth.max(0.0).sqrt() * stellar_radius_solar.max(0.05) * SOLAR_TO_EARTH_RADIUS;

    // Build folded binned curve centered around transit phase 0.5
    let mut f_sum = vec![0.0_f64; n_bins];
    let mut f_cnt = vec![0usize; n_bins];
    for &(t, y, _) in points {
        let phase = ((t - best_t0_days) / best_period + 0.5).rem_euclid(1.0);
        let b = ((phase * n_bins as f64) as usize).min(n_bins - 1);
        f_sum[b] += y;
        f_cnt[b] += 1;
    }
    let mut folded_curve = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        if f_cnt[b] > 0 {
            folded_curve.push(((b as f64 + 0.5) / n_bins as f64, f_sum[b] / f_cnt[b] as f64));
        }
    }

    Some(BlsDetectionResult {
        best_period_days: best_period,
        best_t0_days,
        best_duration_hours,
        transit_depth_fraction: best_depth,
        transit_depth_ppm: best_depth * 1.0e6,
        sde,
        best_signal_residue: best_sr,
        inferred_planet_radius_earth,
        folded_curve,
    })
}

/// Evaluate exact eccentric Keplerian stellar radial velocity `v_r(t)` in `m/s`:
/// `v_r(t) = gamma + K [cos(omega + nu(t)) + e * cos(omega)]`.
pub fn keplerian_radial_velocity_m_s(
    t_days: f64,
    t_peri_days: f64,
    period_days: f64,
    k_semi_amp_m_s: f64,
    ecc: f64,
    omega_rad: f64,
    gamma_m_s: f64,
) -> f64 {
    let e = ecc.clamp(0.0, 0.99);
    let m = (std::f64::consts::TAU * (t_days - t_peri_days) / period_days).rem_euclid(std::f64::consts::TAU);
    let mut ea = if e < 0.8 { m } else { std::f64::consts::PI };
    for _ in 0..16 {
        let f = ea - e * ea.sin() - m;
        let fp = 1.0 - e * ea.cos();
        let dea = f / fp;
        ea -= dea;
        if dea.abs() < 1e-13 {
            break;
        }
    }
    let nu = 2.0 * (((1.0 + e) / (1.0 - e)).sqrt() * (0.5 * ea).tan()).atan();
    gamma_m_s + k_semi_amp_m_s * ((omega_rad + nu).cos() + e * omega_rad.cos())
}

/// Recover minimum planetary mass `M_p sin i` in Earth masses from measured radial-velocity
/// semi-amplitude `K (m/s)`, orbital period `P (days)`, eccentricity `e`, and host star mass `M_* (M_sun)`.
pub fn rv_minimum_mass_earth(
    k_m_s: f64,
    period_days: f64,
    ecc: f64,
    stellar_mass_solar: f64,
) -> f64 {
    let p_s = period_days.max(1e-6) * 86_400.0;
    let m_star_factor = (stellar_mass_solar.max(0.05) * GM_SUN_M3_S2).powf(2.0 / 3.0);
    let gm_planet_sin_i =
        k_m_s * (1.0 - ecc.clamp(0.0, 0.99).powi(2)).sqrt() * (p_s / std::f64::consts::TAU).powf(1.0 / 3.0)
            * m_star_factor;
    (gm_planet_sin_i / GM_SUN_M3_S2) / EARTH_TO_SOLAR_MASS
}

/// Lomb–Scargle periodogram peak `(best_period_days, max_normalized_power)` for unevenly sampled RV/flux series.
pub fn run_lomb_scargle_peak(
    samples: &[(f64, f64)],
    min_period_days: f64,
    max_period_days: f64,
    num_freqs: usize,
) -> Option<(f64, f64)> {
    if samples.len() < 8 || num_freqs == 0 {
        return None;
    }
    let n = samples.len() as f64;
    let mean = samples.iter().map(|s| s.1).sum::<f64>() / n;
    let var = samples.iter().map(|s| (s.1 - mean).powi(2)).sum::<f64>();
    if var <= 1e-18 {
        return None;
    }

    let f_min = 1.0 / max_period_days.max(1e-4);
    let f_max = 1.0 / min_period_days.max(1e-4);
    let df = if num_freqs > 1 {
        (f_max - f_min) / ((num_freqs - 1) as f64)
    } else {
        0.0
    };

    let mut best_p = min_period_days;
    let mut best_pow = -1.0_f64;

    for i in 0..num_freqs {
        let freq = f_min + (i as f64) * df;
        let omega = std::f64::consts::TAU * freq;
        let (mut s2, mut c2) = (0.0, 0.0);
        for &(t, _) in samples {
            let (si, ci) = (2.0 * omega * t).sin_cos();
            s2 += si;
            c2 += ci;
        }
        let tau = s2.atan2(c2) / (2.0 * omega);
        let (mut yc, mut ys, mut cc, mut ss) = (0.0, 0.0, 0.0, 0.0);
        for &(t, y) in samples {
            let dy = y - mean;
            let (si, ci) = (omega * (t - tau)).sin_cos();
            yc += dy * ci;
            ys += dy * si;
            cc += ci * ci;
            ss += si * si;
        }
        let power = ((yc * yc) / cc.max(1e-12) + (ys * ys) / ss.max(1e-12)) / var;
        if power > best_pow {
            best_pow = power;
            best_p = 1.0 / freq;
        }
    }
    Some((best_p, best_pow))
}

/// Conservative & optimistic Habitable Zone boundaries in AU (Kopparapu et al. 2013, ApJ 765, 131).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HabitableZoneAu {
    pub recent_venus_au: f64,
    pub runaway_greenhouse_au: f64,
    pub max_greenhouse_au: f64,
    pub early_mars_au: f64,
}

/// Compute exact Kopparapu et al. (2013) Habitable Zone radii in AU from stellar luminosity `L/L_sun` & `T_eff (K)`.
pub fn compute_habitable_zone_au(stellar_lum_solar: f64, st_teff_k: f64) -> HabitableZoneAu {
    let t_star = (st_teff_k.clamp(2600.0, 7200.0)) - 5780.0;
    let s_eff = |s0: f64, a: f64, b: f64, c: f64, d: f64| -> f64 {
        s0 + t_star * (a + t_star * (b + t_star * (c + t_star * d)))
    };
    let l = stellar_lum_solar.max(1e-6);
    let rv = s_eff(1.7763, 1.4335e-4, 3.3954e-9, -7.6364e-12, -1.1950e-15);
    let rg = s_eff(1.0385, 1.2456e-4, 1.4612e-8, -7.6345e-12, -1.7511e-15);
    let mg = s_eff(0.3507, 5.9578e-5, 1.6707e-9, -3.0058e-12, -5.1925e-16);
    let em = s_eff(0.3207, 5.4471e-5, 1.5275e-9, -2.1709e-12, -3.8282e-16);
    HabitableZoneAu {
        recent_venus_au: (l / rv).sqrt(),
        runaway_greenhouse_au: (l / rg).sqrt(),
        max_greenhouse_au: (l / mg).sqrt(),
        early_mars_au: (l / em).sqrt(),
    }
}
