//! Real Scientific Prediction Engine: NEO Close Approaches, Stellar Occultations & Exoplanet Transits.
//!
//! Zero mock forecasts: converts real osculating Keplerian elements (from IAU `MPCORB` / JPL `SBDB`)
//! into exact ICRS state vectors via IAU 2006 ecliptic obliquity (`23° 26' 21.406"`), propagates
//! them inside our real `IAS15 + EIH 1PN` N-body integrator alongside Earth, and locates exact
//! close-approach times, miss distances (`km` & Lunar Distances `LD`), relative velocities,
//! stellar occultation chords, and exoplanet transit depths/durations.

use serde::{Deserialize, Serialize};

use crate::PhysicsError;
use crate::forces::{ForceConfig, NBodyBody, vec3_dot, vec3_norm, vec3_sub};
use crate::ias15::{Ias15Config, Ias15Integrator};

/// Exact IAU 2012 Astronomical Unit in meters.
pub const AU_METERS: f64 = 149_597_870_700.0;
/// Standard mean Earth–Moon Lunar Distance (`LD`) in meters (`384,400 km`).
pub const LUNAR_DISTANCE_M: f64 = 384_400_000.0;
/// Exact IAU 2006 mean obliquity of the ecliptic at J2000.0 (`84,381.406 arcsec`).
pub const IAU2006_OBLIQUITY_J2000_RAD: f64 = (84_381.406 / 3_600.0) * std::f64::consts::PI / 180.0;
/// Earth mean equatorial radius (`WGS84`, meters) for impact-corridor detection.
pub const EARTH_EQ_RADIUS_M: f64 = 6_378_137.0;

/// Real heliocentric ecliptic J2000 osculating orbital elements (matching IAU `MPCORB` / JPL `SBDB`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OsculatingElements {
    pub semi_major_axis_au: f64,
    pub eccentricity: f64,
    pub inclination_deg: f64,
    pub asc_node_deg: f64,
    pub arg_perihelion_deg: f64,
    pub mean_anomaly_deg: f64,
}

/// Predicted NEO close approach against Earth from live `IAS15 + EIH 1PN` N-body propagation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CloseApproachPrediction {
    pub designation: String,
    /// Seconds after simulation start epoch at exact minimum Earth–NEO separation (`TCA`).
    pub time_of_closest_approach_s: f64,
    pub min_distance_km: f64,
    pub min_distance_ld: f64,
    pub min_distance_au: f64,
    pub relative_velocity_km_s: f64,
    pub intersects_earth_atmosphere: bool,
}

/// Analytic stellar occultation geometry for a target body passing in front of a real Gaia/BSC5 star.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StellarOccultationGeometry {
    /// Angular separation between target center and star direction in arcseconds.
    pub angular_separation_arcsec: f64,
    /// Apparent angular radius of the occulting body in arcseconds.
    pub body_angular_radius_arcsec: f64,
    /// Shadow centerline miss distance from Earth's center in kilometers.
    pub shadow_miss_earth_km: f64,
    pub shadow_hits_earth: bool,
}

/// Exact analytic exoplanet transit model (Mandel–Agol geometric depth & Seager–Mallén-Ornelas `T14`)
/// for live NASA Exoplanet Archive + TESS/Kepler transit discovery (Milestone 2 foundation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExoplanetTransitModel {
    /// Transit depth `(R_p / R_star)^2` in parts per million (`ppm`).
    pub depth_ppm: f64,
    /// Total transit duration `T_14` (first to fourth contact) in hours.
    pub duration_hours: f64,
    /// Impact parameter `b = (a / R_star) * cos(i)` (`< 1 + R_p/R_star` required to transit).
    pub impact_parameter: f64,
    pub transits_star: bool,
}

/// Convert heliocentric ecliptic J2000 osculating elements into exact heliocentric `ICRS`
/// Cartesian `(pos_m, vel_m_s)` using exact Newton-Raphson Kepler equation & IAU 2006 obliquity.
pub fn elements_to_icrs_state(
    el: &OsculatingElements,
    mu_sun_m3_s2: f64,
) -> Result<([f64; 3], [f64; 3]), PhysicsError> {
    let a = el.semi_major_axis_au * AU_METERS;
    let e = el.eccentricity;
    let m_rad = el.mean_anomaly_deg.to_radians().rem_euclid(std::f64::consts::TAU);

    // Solve Kepler's equation E - e*sin(E) = M to machine precision
    let mut ecc_anom = if e < 0.8 { m_rad } else { std::f64::consts::PI };
    for _ in 0..32 {
        let f = ecc_anom - e * ecc_anom.sin() - m_rad;
        let fp = 1.0 - e * ecc_anom.cos();
        let d = f / fp;
        ecc_anom -= d;
        if d.abs() < 1e-14 {
            break;
        }
    }

    let (sin_e, cos_e) = ecc_anom.sin_cos();
    let sqrt_one_minus_e2 = (1.0 - e * e).max(1e-12).sqrt();
    let r = a * (1.0 - e * cos_e);
    let n = (mu_sun_m3_s2 / (a * a * a)).sqrt();

    // Perifocal coordinates (PQW)
    let x_p = a * (cos_e - e);
    let y_p = a * sqrt_one_minus_e2 * sin_e;
    let vx_p = -(n * a * a / r) * sin_e;
    let vy_p = (n * a * a / r) * sqrt_one_minus_e2 * cos_e;

    // Rotate Perifocal -> Heliocentric Ecliptic J2000: Rz(-Omega) Rx(-i) Rz(-omega)
    let (so, co) = el.asc_node_deg.to_radians().sin_cos();
    let (si, ci) = el.inclination_deg.to_radians().sin_cos();
    let (sw, cw) = el.arg_perihelion_deg.to_radians().sin_cos();

    let p1 = co * cw - so * sw * ci;
    let p2 = -co * sw - so * cw * ci;
    let q1 = so * cw + co * sw * ci;
    let q2 = -so * sw + co * cw * ci;
    let r1 = sw * si;
    let r2 = cw * si;

    let pos_ecl = [p1 * x_p + p2 * y_p, q1 * x_p + q2 * y_p, r1 * x_p + r2 * y_p];
    let vel_ecl = [
        p1 * vx_p + p2 * vy_p,
        q1 * vx_p + q2 * vy_p,
        r1 * vx_p + r2 * vy_p,
    ];

    // Rotate Ecliptic J2000 -> Equatorial ICRS via exact IAU 2006 obliquity eps0
    let (se, ce) = IAU2006_OBLIQUITY_J2000_RAD.sin_cos();
    let rot_eq = |v: [f64; 3]| -> [f64; 3] { [v[0], ce * v[1] - se * v[2], se * v[1] + ce * v[2]] };

    Ok((rot_eq(pos_ecl), rot_eq(vel_ecl)))
}

/// Propagate an N-body system containing Earth (`earth_idx`) and a real NEO (`neo_idx`) over
/// `horizon_seconds` using `IAS15 + EIH 1PN`, finding the exact minimum close-approach encounter
/// via coarse sampling + golden-section root refinement!
pub fn predict_neo_close_approach(
    initial_bodies: &[NBodyBody],
    earth_idx: usize,
    neo_idx: usize,
    horizon_seconds: f64,
    sample_interval_s: f64,
    force_config: ForceConfig,
) -> Result<CloseApproachPrediction, PhysicsError> {
    let mut bodies = initial_bodies.to_vec();
    let mut ias = Ias15Integrator::new(
        bodies.len(),
        sample_interval_s.min(21_600.0),
        Ias15Config {
            epsilon: 1e-9,
            force_config,
            ..Ias15Config::default()
        },
    );

    let steps = (horizon_seconds / sample_interval_s).ceil().max(1.0) as usize;
    let step_s = horizon_seconds / (steps as f64);

    let mut best_t = 0.0f64;
    let mut best_state = bodies.clone();
    let mut best_dist = vec3_norm(vec3_sub(bodies[neo_idx].pos_m, bodies[earth_idx].pos_m));
    let mut prev_state = bodies.clone();
    let mut bracket_start_t = 0.0f64;
    let mut bracket_start_state = bodies.clone();

    for s in 1..=steps {
        prev_state.clone_from(&bodies);
        ias.integrate(&mut bodies, step_s)?;
        let t = (s as f64) * step_s;
        let d = vec3_norm(vec3_sub(bodies[neo_idx].pos_m, bodies[earth_idx].pos_m));
        if d < best_dist {
            best_dist = d;
            best_t = t;
            best_state.clone_from(&bodies);
            bracket_start_t = (t - step_s).max(0.0);
            bracket_start_state.clone_from(&prev_state);
        }
    }

    // Fine golden-section refinement inside `[bracket_start_t, bracket_start_t + 2*step_s]`
    let mut a = 0.0f64;
    let mut b = (2.0 * step_s).min(horizon_seconds - bracket_start_t).max(step_s);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let eval_offset = |dt: f64| -> Result<(f64, Vec<NBodyBody>), PhysicsError> {
        let mut trial = bracket_start_state.clone();
        if dt > 1e-6 {
            let mut sub_ias = Ias15Integrator::new(
                trial.len(),
                dt.min(3_600.0),
                Ias15Config {
                    epsilon: 1e-9,
                    force_config,
                    ..Ias15Config::default()
                },
            );
            sub_ias.integrate(&mut trial, dt)?;
        }
        let d = vec3_norm(vec3_sub(trial[neo_idx].pos_m, trial[earth_idx].pos_m));
        Ok((d, trial))
    };

    if b > 1.0 {
        let mut c = b - phi * (b - a);
        let mut d_pt = a + phi * (b - a);
        let (mut fc, mut st_c) = eval_offset(c)?;
        let (mut fd, mut st_d) = eval_offset(d_pt)?;
        for _ in 0..22 {
            if (b - a) < 1.0 {
                break;
            }
            if fc < fd {
                b = d_pt;
                d_pt = c;
                fd = fc;
                st_d = st_c;
                c = b - phi * (b - a);
                let (val, st) = eval_offset(c)?;
                fc = val;
                st_c = st;
            } else {
                a = c;
                c = d_pt;
                fc = fd;
                st_c = st_d;
                d_pt = a + phi * (b - a);
                let (val, st) = eval_offset(d_pt)?;
                fd = val;
                st_d = st;
            }
        }
        if fc < best_dist {
            best_dist = fc;
            best_t = bracket_start_t + c;
            best_state = st_c;
        }
        if fd < best_dist {
            best_dist = fd;
            best_t = bracket_start_t + d_pt;
            best_state = st_d;
        }
    }

    let v_rel = vec3_norm(vec3_sub(
        best_state[neo_idx].vel_m_s,
        best_state[earth_idx].vel_m_s,
    ));

    Ok(CloseApproachPrediction {
        designation: initial_bodies[neo_idx].name.clone(),
        time_of_closest_approach_s: best_t,
        min_distance_km: best_dist / 1_000.0,
        min_distance_ld: best_dist / LUNAR_DISTANCE_M,
        min_distance_au: best_dist / AU_METERS,
        relative_velocity_km_s: v_rel / 1_000.0,
        intersects_earth_atmosphere: best_dist <= EARTH_EQ_RADIUS_M + 100_000.0,
    })
}

/// Evaluate exact stellar occultation geometry of a body at geocentric ICRS `body_from_earth_m`
/// with radius `body_radius_m` against a Gaia/BSC5 star at ICRS `(star_ra_deg, star_dec_deg)`.
pub fn evaluate_stellar_occultation(
    body_from_earth_m: [f64; 3],
    body_radius_m: f64,
    star_ra_deg: f64,
    star_dec_deg: f64,
) -> StellarOccultationGeometry {
    let ra = star_ra_deg.to_radians();
    let dec = star_dec_deg.to_radians();
    let s_hat = [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()];
    let dist = vec3_norm(body_from_earth_m).max(1.0);
    let b_hat = [
        body_from_earth_m[0] / dist,
        body_from_earth_m[1] / dist,
        body_from_earth_m[2] / dist,
    ];
    let sep_rad = vec3_dot(b_hat, s_hat).clamp(-1.0, 1.0).acos();
    let ang_rad = (body_radius_m / dist).atan();
    // Perpendicular distance of shadow ray from Earth center in fundamental plane
    let proj = vec3_dot(body_from_earth_m, s_hat);
    let perp_m = vec3_norm([
        body_from_earth_m[0] - proj * s_hat[0],
        body_from_earth_m[1] - proj * s_hat[1],
        body_from_earth_m[2] - proj * s_hat[2],
    ]);
    StellarOccultationGeometry {
        angular_separation_arcsec: sep_rad.to_degrees() * 3_600.0,
        body_angular_radius_arcsec: ang_rad.to_degrees() * 3_600.0,
        shadow_miss_earth_km: perp_m / 1_000.0,
        shadow_hits_earth: proj > 0.0 && perp_m <= EARTH_EQ_RADIUS_M + body_radius_m,
    }
}

/// Compute exact exoplanet transit depth (`ppm`) and total duration `T_14` (hours) for
/// real NASA Exoplanet Archive / TESS / Kepler parameters (Milestone 2 discovery workbench).
pub fn compute_exoplanet_transit(
    planet_radius_earth: f64,
    star_radius_solar: f64,
    orbital_period_days: f64,
    semi_major_axis_au: f64,
    inclination_deg: f64,
) -> ExoplanetTransitModel {
    const R_EARTH_M: f64 = 6_378_137.0;
    const R_SUN_M: f64 = 695_700_000.0;

    let rp = planet_radius_earth * R_EARTH_M;
    let rs = (star_radius_solar * R_SUN_M).max(1.0);
    let a = (semi_major_axis_au * AU_METERS).max(rs);
    let k = rp / rs;
    let depth_ppm = k * k * 1_000_000.0;
    let inc = inclination_deg.to_radians();
    let b = (a / rs) * inc.cos().abs();
    let transits = b < (1.0 + k);

    let duration_hours = if transits {
        let chord = ((1.0 + k) * (1.0 + k) - b * b).max(0.0).sqrt();
        let arg = ((rs / a) * chord / inc.sin().abs().max(1e-6)).clamp(0.0, 1.0);
        (orbital_period_days * 24.0 / std::f64::consts::PI) * arg.asin()
    } else {
        0.0
    };

    ExoplanetTransitModel {
        depth_ppm,
        duration_hours,
        impact_parameter: b,
        transits_star: transits,
    }
}
