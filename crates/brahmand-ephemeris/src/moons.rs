//! Authoritative Planetary Satellite Ephemeris Evaluator (`35` Moons of Mars, Jupiter, Saturn,
//! Uranus, Neptune, and Pluto + Binary Pluto–Charon Barycenter Split).
//!
//! Evaluates exact ICRF J2000 osculating orbital elements from NASA/JPL Horizons
//! (`data/catalogs/jpl-planetary-moons.json`) with Newton-Raphson Keplerian propagation,
//! in-plane apsidal precession (`d_w_deg_yr`), and parent-spin-pole Rodrigues nodal precession
//! (`d_om_deg_yr`) so every regular moon remains locked to its parent planet's true equatorial
//! plane across centuries while preserving exact retrograde inclinations for Triton & Phoebe.

use std::f64::consts::TAU;

use brahmand_data::PlanetaryMoonRecord;

use crate::{
    NAIF_EARTH, NAIF_JUPITER_BARYCENTER, NAIF_MARS_BARYCENTER, NAIF_MOON, NAIF_NEPTUNE_BARYCENTER,
    NAIF_PLUTO_BARYCENTER, NAIF_SATURN_BARYCENTER, NAIF_URANUS_BARYCENTER,
};

/// Exact New Horizons (Stern et al. 2015 / Brozović et al. 2015) Charon-to-system mass ratio:
/// `GM_Charon / (GM_Pluto + GM_Charon) = 105.88 / (869.61 + 105.88) = 0.10854`.
/// Pluto orbits at `-0.10854 * r_charon` and Charon orbits at `+0.89146 * r_charon` around their
/// external Pluto–Charon barycenter (`NAIF_PLUTO_BARYCENTER = 9`).
pub const PLUTO_CHARON_MASS_RATIO: f64 = 0.108_54;

/// NAIF ID for Charon (primary binary companion of Pluto).
pub const NAIF_CHARON: i32 = 901;
/// NAIF ID for Titan (Saturn's hazy atmosphere-bearing giant moon).
pub const NAIF_TITAN: i32 = 606;
/// NAIF ID for Triton (Neptune's retrograde captured Kuiper Belt moon).
pub const NAIF_TRITON: i32 = 801;

/// Returns `true` if `naif_id` is any natural planetary satellite (Earth's Moon `301` or any
/// moon `401..=998` excluding planet centers `*99`).
#[inline]
pub fn is_planetary_moon(naif_id: i32) -> bool {
    naif_id == NAIF_MOON || ((401..=998).contains(&naif_id) && naif_id % 100 != 99)
}

/// Resolve the parent body NAIF ID used inside `RenderFrameSnapshot` for any planetary satellite.
pub fn moon_parent_barycenter_id(naif_id: i32) -> Option<i32> {
    match naif_id {
        NAIF_MOON => Some(NAIF_EARTH),
        401..=498 => Some(NAIF_MARS_BARYCENTER),
        501..=598 => Some(NAIF_JUPITER_BARYCENTER),
        601..=698 => Some(NAIF_SATURN_BARYCENTER),
        701..=798 => Some(NAIF_URANUS_BARYCENTER),
        801..=898 => Some(NAIF_NEPTUNE_BARYCENTER),
        901..=998 => Some(NAIF_PLUTO_BARYCENTER),
        _ => None,
    }
}

/// Human-readable parent planet name for any planetary moon NAIF ID.
pub fn moon_parent_name(naif_id: i32) -> Option<&'static str> {
    match naif_id {
        NAIF_MOON => Some("Earth"),
        401..=498 => Some("Mars"),
        501..=598 => Some("Jupiter"),
        601..=698 => Some("Saturn"),
        701..=798 => Some("Uranus"),
        801..=898 => Some("Neptune"),
        901..=998 => Some("Pluto"),
        _ => None,
    }
}

/// Solve Kepler's equation `M = E - e * sin(E)` via Newton-Raphson (`< 1e-13 rad` tolerance).
#[inline]
fn solve_kepler_eccentric_anomaly(mean_anom_rad: f64, e: f64) -> f64 {
    let m = mean_anom_rad.rem_euclid(TAU);
    let mut ea = if e < 0.8 { m } else { std::f64::consts::PI };
    for _ in 0..16 {
        let f = ea - e * ea.sin() - m;
        let fp = 1.0 - e * ea.cos();
        let delta = f / fp.max(1e-12);
        ea -= delta;
        if delta.abs() < 1e-13 {
            break;
        }
    }
    ea
}

/// Rotate vector `v` around unit axis `k` by `angle_rad` using exact Rodrigues' formula.
#[inline]
fn rotate_around_axis(v: [f64; 3], axis: [f64; 3], angle_rad: f64) -> [f64; 3] {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if norm < 1e-12 || angle_rad.abs() < 1e-12 {
        return v;
    }
    let k = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let (s, c) = angle_rad.sin_cos();
    let k_dot_v = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    let k_cross_v = [
        k[1] * v[2] - k[2] * v[1],
        k[2] * v[0] - k[0] * v[2],
        k[0] * v[1] - k[1] * v[0],
    ];
    let one_m_c = 1.0 - c;
    [
        v[0] * c + k_cross_v[0] * s + k[0] * k_dot_v * one_m_c,
        v[1] * c + k_cross_v[1] * s + k[1] * k_dot_v * one_m_c,
        v[2] * c + k_cross_v[2] * s + k[2] * k_dot_v * one_m_c,
    ]
}

/// Evaluate exact ICRF J2000 relative `(position_m, velocity_m_s)` of a planetary moon around its
/// JPL Horizons center (`parent_center` or `Pluto barycenter`) at `jd_tdb`.
///
/// When `parent_pole_icrs` is provided, secular nodal precession (`d_om_deg_yr`) is applied as an
/// exact Rodrigues rotation around the parent planet's spin pole, preserving true equatorial
/// inclination over centuries while matching JPL Horizons osculating elements to `< 1 mm` at `epoch_jd`.
pub fn evaluate_moon_relative_icrs_m(
    moon: &PlanetaryMoonRecord,
    jd_tdb: f64,
    parent_pole_icrs: Option<[f64; 3]>,
) -> ([f64; 3], [f64; 3]) {
    let dt_days = jd_tdb - moon.epoch_jd;
    let dt_yr = dt_days / 365.25;

    let a_m = moon.a_km * 1_000.0;
    let e = moon.e.clamp(0.0, 0.999);
    let inc = moon.i_deg.to_radians();
    let om = moon.om_deg.to_radians();
    let w = (moon.w_deg + moon.d_w_deg_yr * dt_yr).to_radians();
    let m_rad = (moon.ma_deg + moon.n_deg_day * dt_days).to_radians();
    let n_rad_s = moon.n_deg_day.to_radians() / 86_400.0;

    let ea = solve_kepler_eccentric_anomaly(m_rad, e);
    let (sin_e, cos_e) = ea.sin_cos();
    let sqrt_1me2 = (1.0 - e * e).max(1e-12).sqrt();

    // Perifocal position & velocity (m, m/s)
    let x_p = a_m * (cos_e - e);
    let y_p = a_m * sqrt_1me2 * sin_e;
    let edot = n_rad_s / (1.0 - e * cos_e).max(1e-12);
    let vx_p = -a_m * sin_e * edot;
    let vy_p = a_m * sqrt_1me2 * cos_e * edot;

    let (so, co) = om.sin_cos();
    let (si, ci) = inc.sin_cos();
    let (sw, cw) = w.sin_cos();

    // Standard 3-1-3 perifocal -> ICRF J2000 equatorial basis vectors P and Q
    let px = co * cw - so * sw * ci;
    let py = so * cw + co * sw * ci;
    let pz = sw * si;

    let qx = -co * sw - so * cw * ci;
    let qy = -so * sw + co * cw * ci;
    let qz = cw * si;

    let mut pos = [px * x_p + qx * y_p, py * x_p + qy * y_p, pz * x_p + qz * y_p];
    let mut vel = [
        px * vx_p + qx * vy_p,
        py * vx_p + qy * vy_p,
        pz * vx_p + qz * vy_p,
    ];

    if moon.d_om_deg_yr.abs() > 1e-9
        && dt_yr.abs() > 1e-9
        && let Some(pole) = parent_pole_icrs
    {
        let d_om_rad = (moon.d_om_deg_yr * dt_yr).to_radians();
        pos = rotate_around_axis(pos, pole, d_om_rad);
        vel = rotate_around_axis(vel, pole, d_om_rad);
    }

    (pos, vel)
}

/// Sample one complete closed Keplerian orbital ellipse (`segments + 1` points) in ICRF relative meters
/// for rendering crisp parent-scoped 3D moon orbit rings.
pub fn sample_moon_orbit_points_icrs_m(
    moon: &PlanetaryMoonRecord,
    jd_tdb: f64,
    parent_pole_icrs: Option<[f64; 3]>,
    segments: usize,
) -> Vec<[f64; 3]> {
    let n = segments.clamp(24, 256);
    let dt_days = jd_tdb - moon.epoch_jd;
    let dt_yr = dt_days / 365.25;
    let a_m = moon.a_km * 1_000.0;
    let e = moon.e.clamp(0.0, 0.999);
    let inc = moon.i_deg.to_radians();
    let om = moon.om_deg.to_radians();
    let w = (moon.w_deg + moon.d_w_deg_yr * dt_yr).to_radians();
    let sqrt_1me2 = (1.0 - e * e).max(1e-12).sqrt();

    let (so, co) = om.sin_cos();
    let (si, ci) = inc.sin_cos();
    let (sw, cw) = w.sin_cos();

    let px = co * cw - so * sw * ci;
    let py = so * cw + co * sw * ci;
    let pz = sw * si;
    let qx = -co * sw - so * cw * ci;
    let qy = -so * sw + co * cw * ci;
    let qz = cw * si;

    let d_om_rad = if moon.d_om_deg_yr.abs() > 1e-9 && dt_yr.abs() > 1e-9 {
        (moon.d_om_deg_yr * dt_yr).to_radians()
    } else {
        0.0
    };

    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let ea = TAU * (i as f64) / (n as f64);
        let (sin_e, cos_e) = ea.sin_cos();
        let x_p = a_m * (cos_e - e);
        let y_p = a_m * sqrt_1me2 * sin_e;
        let mut pos = [px * x_p + qx * y_p, py * x_p + qy * y_p, pz * x_p + qz * y_p];
        if d_om_rad.abs() > 1e-9
            && let Some(pole) = parent_pole_icrs
        {
            pos = rotate_around_axis(pos, pole, d_om_rad);
        }
        pts.push(pos);
    }
    pts
}

/// Build an orthonormal synchronous body-fixed rotation matrix `R_{ICRF -> BodyFixed}` for small
/// irregular moons absent from `pck00011.tpc` (`902..905`), aligning `+X` toward the parent body
/// and `+Z` along the orbital angular momentum vector `r x v`.
pub fn synchronous_moon_icrf_to_body_fixed(rel_pos_m: [f64; 3], rel_vel_m_s: [f64; 3]) -> [[f64; 3]; 3] {
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let r_n = norm(rel_pos_m);
    if r_n < 1e-6 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    // +X faces parent (sub-primary prime meridian)
    let x_hat = [-rel_pos_m[0] / r_n, -rel_pos_m[1] / r_n, -rel_pos_m[2] / r_n];
    let h = cross(rel_pos_m, rel_vel_m_s);
    let h_n = norm(h);
    let z_hat = if h_n > 1e-6 {
        [h[0] / h_n, h[1] / h_n, h[2] / h_n]
    } else {
        [0.0, 0.0, 1.0]
    };
    let y_raw = cross(z_hat, x_hat);
    let y_n = norm(y_raw).max(1e-12);
    let y_hat = [y_raw[0] / y_n, y_raw[1] / y_n, y_raw[2] / y_n];
    [x_hat, y_hat, z_hat]
}
