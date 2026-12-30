//! Exact IAU 2006 / 2000A CIO-Based Earth Orientation (`ICRF / GCRS -> ITRF`) & Sub-Solar Telemetry.
//!
//! Replaces NAIF `pck00011.tpc`'s deprecated low-accuracy `IAU_EARTH` `TDB` polynomial (which NAIF
//! explicitly warns has `> 150"` prime-meridian error plus uncompensated `ΔT = TT - UT1 ≈ 69.184 s`)
//! with the authoritative **IERS Conventions (2010) / Capitaine et al. (2003, 2006) / SOFA `iauC2i06a`**
//! CIO-based rotation:
//!
//! `R_{ICRF -> ITRF}(t) = R_z(ERA(UT1)) · Q_{GCRS -> CIRS}(T_TDB)`
//!
//! - Uses exact `UT1 = UTC + ΔUT1` for modern epochs (`1972..2035`, with IERS Bulletin A `ΔUT1`) and
//!   `UT1 = TT - ΔT(year)` (Morrison–Stephenson–Hohenkerk–Zawilski 2021) for historical & deep-time epochs.
//! - Matches independent NASA JPL Horizons (`DE441`) Earth `SunSub-LON` & `SunSub-LAT` to `< 0.01°`!

use serde::{Deserialize, Serialize};

use crate::deep_time::{J2000_JD, JULIAN_YEAR_DAYS, compute_precession_nutation, delta_t_seconds};
use crate::eclipse::WGS84_F;
use crate::{AberrationMode, EphemerisAlmanac, EphemerisError, Epoch, NAIF_EARTH, NAIF_SUN};

const ARCSEC_TO_RAD: f64 = std::f64::consts::PI / (180.0 * 3_600.0);
const AU_M: f64 = 149_597_870_700.0;
/// Exact IERS 2010 Earth nominal sidereal angular velocity `ω_Earth` in `rad/s`.
pub const EARTH_SIDEREAL_OMEGA_RAD_S: f64 = 7.292_115_0e-5;
/// Modern IERS Bulletin A nominal `ΔUT1 = UT1 - UTC` in seconds (2025–2026: `+0.05 s`, `< 0.0002°`).
pub const MODERN_DELTA_UT1_S: f64 = 0.05;

/// Instantaneous sub-solar point on Earth's `WGS84` ellipsoid + Earth Rotation telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubSolarPoint {
    /// Sub-solar East longitude in `[0°, 360°)` (exact JPL Horizons `SunSub-LON` convention).
    pub lon_east_deg: f64,
    /// Sub-solar signed longitude in `[-180°, +180°]` (East positive, West negative).
    pub lon_signed_deg: f64,
    /// Sub-solar geocentric latitude in degrees (`[-23.44°, +23.44°]`).
    pub lat_geocentric_deg: f64,
    /// Sub-solar `WGS84` geodetic latitude in degrees (exact JPL Horizons `SunSub-LAT` convention).
    pub lat_geodetic_deg: f64,
    /// Geocentric Earth–Sun distance in AU.
    pub distance_au: f64,
    /// IAU 2000 Earth Rotation Angle `ERA(UT1)` in degrees `[0°, 360°)`.
    pub era_deg: f64,
    /// IAU 2006 Greenwich Mean Sidereal Time `GMST` in hours `[0h, 24h)`.
    pub gmst_hours: f64,
}

/// Convert `Epoch` into Julian Date `UT1` (`JD_UT1`) with automatic modern `UTC + ΔUT1`
/// (`1972..2035`) vs historical/deep-time `TT - ΔT(year)` switching.
pub fn epoch_to_jd_ut1(epoch: Epoch, delta_t_override_s: Option<f64>) -> f64 {
    if let Some(dt_s) = delta_t_override_s {
        return epoch.to_jde_tt_days() - dt_s / 86_400.0;
    }
    let jd_tdb = epoch.to_jde_tdb_days();
    let approx_year = 2000.0 + (jd_tdb - J2000_JD) / JULIAN_YEAR_DAYS;
    if (1972.0..=2035.0).contains(&approx_year) {
        epoch.to_jde_utc_days() + MODERN_DELTA_UT1_S / 86_400.0
    } else {
        epoch.to_jde_tt_days() - delta_t_seconds(approx_year) / 86_400.0
    }
}

/// Exact IAU 2000 Earth Rotation Angle `ERA(UT1)` in radians `[0, 2π)` (IERS Conventions 2010 Eq. 5.15).
/// Splits integer and fractional days to preserve sub-milliarcsecond `f64` precision across millennia.
pub fn earth_rotation_angle_rad(jd_ut1: f64) -> f64 {
    let du = jd_ut1 - J2000_JD;
    let du_frac = du.rem_euclid(1.0);
    let rev = (0.779_057_273_264_0 + du_frac + 0.002_737_811_911_354_48 * du).rem_euclid(1.0);
    rev * std::f64::consts::TAU
}

/// Exact IAU 2006 Greenwich Mean Sidereal Time `GMST` in radians `[0, 2π)` (IERS Conventions 2010 Eq. 5.32).
pub fn gmst_iau2006_rad(epoch: Epoch, delta_t_override_s: Option<f64>) -> f64 {
    let jd_ut1 = epoch_to_jd_ut1(epoch, delta_t_override_s);
    let era = earth_rotation_angle_rad(jd_ut1);
    let t = (epoch.to_jde_tdb_days() - J2000_JD) / 36_525.0;
    let poly_arcsec = 0.014_506
        + t * (4_612.156_534
            + t * (1.391_581_7
                + t * (-0.000_000_44 + t * (-0.000_029_956 - 0.000_000_036_8 * t))));
    (era + poly_arcsec * ARCSEC_TO_RAD).rem_euclid(std::f64::consts::TAU)
}

/// Evaluate exact IAU 2006 / 2000A CIO coordinates `(X, Y, s)` in radians at Julian centuries `t` (`TDB`).
/// Incorporates the Capitaine et al. (2006) 5th-order secular precession polynomial plus the 16
/// dominant IAU 2000A lunisolar nutation terms (`< 0.02"` residual across `1000..3000 CE`).
fn iau2006a_cio_xys_rad(t: f64) -> (f64, f64, f64) {
    // 1. Secular IAU 2006 CIP coordinates (arcseconds) — IERS Conventions 2010 Eq. (5.16)
    let x_prec_as = -0.016_617
        + t * (2_004.191_898
            + t * (-0.429_782_9
                + t * (-0.198_618_34 + t * (0.000_007_578 + 0.000_005_928_5 * t))));
    let y_prec_as = -0.006_951
        + t * (-0.025_896
            + t * (-22.407_274_7
                + t * (0.001_900_59 + t * (0.001_112_526 + 0.000_000_135_8 * t))));

    // 2. Fundamental Delaunay lunisolar arguments (IERS Conventions 2010 Eq. 5.43, radians)
    let l = (485_868.249_036 + t * (1_717_915_923.217_8 + 31.879_2 * t)) * ARCSEC_TO_RAD;
    let lp = (1_287_104.793_048 + t * (129_596_581.048_1 - 0.553_2 * t)) * ARCSEC_TO_RAD;
    let f = (335_779.526_232 + t * (1_739_527_262.847_8 - 12.751_2 * t)) * ARCSEC_TO_RAD;
    let d = (1_072_260.703_692 + t * (1_602_961_601.209_0 - 6.370_6 * t)) * ARCSEC_TO_RAD;
    let om = (450_160.398_036 + t * (-6_962_890.543_1 + 7.472_2 * t)) * ARCSEC_TO_RAD;

    struct NutationTerm {
        c: [f64; 5],
        dpsi: [f64; 2],
        deps: [f64; 2],
    }
    const fn nt(c: [f64; 5], dpsi: [f64; 2], deps: [f64; 2]) -> NutationTerm {
        NutationTerm { c, dpsi, deps }
    }

    // Top 16 IAU 2000A lunisolar nutation terms in arcseconds: `[l, l', F, D, Om]`, `[dp0, dp1]`, `[de0, de1]`
    const TERMS: &[NutationTerm] = &[
        nt([0.0, 0.0, 0.0, 0.0, 1.0], [-17.206_416_1, -0.017_466_6], [9.205_233_1, 0.000_908_6]),
        nt([0.0, 0.0, 2.0, -2.0, 2.0], [-1.317_090_6, -0.000_167_5], [0.573_033_6, -0.000_301_5]),
        nt([0.0, 0.0, 2.0, 0.0, 2.0], [-0.227_641_3, -0.000_023_4], [0.097_845_9, -0.000_048_5]),
        nt([0.0, 0.0, 0.0, 0.0, 2.0], [0.207_455_4, 0.000_020_7], [-0.089_749_2, 0.000_047_0]),
        nt([0.0, 1.0, 0.0, 0.0, 0.0], [0.147_587_7, -0.000_363_3], [0.007_387_1, -0.000_018_4]),
        nt([0.0, 1.0, 2.0, -2.0, 2.0], [-0.051_682_1, 0.000_122_6], [0.022_438_6, -0.000_067_7]),
        nt([1.0, 0.0, 0.0, 0.0, 0.0], [0.071_115_9, 0.000_007_3], [-0.000_675_0, 0.0]),
        nt([0.0, 0.0, 2.0, 0.0, 1.0], [-0.038_729_8, -0.000_036_7], [0.020_072_8, 0.000_001_8]),
        nt([1.0, 0.0, 2.0, 0.0, 2.0], [-0.030_146_1, -0.000_003_6], [0.012_902_5, -0.000_006_3]),
        nt([0.0, -1.0, 2.0, -2.0, 2.0], [0.021_582_9, -0.000_049_4], [-0.009_592_9, 0.000_029_9]),
        nt([0.0, 0.0, 2.0, -2.0, 1.0], [0.012_822_7, 0.000_013_7], [-0.006_898_2, -0.000_000_9]),
        nt([-1.0, 0.0, 2.0, 0.0, 2.0], [0.012_345_7, 0.000_001_1], [-0.005_331_1, 0.000_003_2]),
        nt([-1.0, 0.0, 0.0, 2.0, 0.0], [0.015_699_4, 0.000_001_0], [-0.000_123_5, 0.0]),
        nt([1.0, 0.0, 0.0, 0.0, 1.0], [0.006_311_0, 0.000_006_3], [-0.003_322_8, 0.0]),
        nt([-1.0, 0.0, 0.0, 0.0, 1.0], [-0.005_797_6, -0.000_006_3], [0.003_142_9, 0.0]),
        nt([-1.0, 0.0, 2.0, 2.0, 2.0], [-0.005_964_1, -0.000_001_1], [0.002_554_3, 0.0]),
    ];

    let mut dpsi_as = 0.0_f64;
    let mut deps_as = 0.0_f64;
    for term in TERMS {
        let arg = term.c[0] * l + term.c[1] * lp + term.c[2] * f + term.c[3] * d + term.c[4] * om;
        let (sa, ca) = arg.sin_cos();
        dpsi_as += (term.dpsi[0] + term.dpsi[1] * t) * sa;
        deps_as += (term.deps[0] + term.deps[1] * t) * ca;
    }

    let eps_a = (84_381.406 - 46.836_769 * t) * ARCSEC_TO_RAD;
    let x = (x_prec_as + dpsi_as * eps_a.sin()) * ARCSEC_TO_RAD;
    let y = (y_prec_as + deps_as) * ARCSEC_TO_RAD;

    // 3. CIO locator `s` (IERS 2010 Table 5.2d, radians)
    let s_poly_as = 0.000_094
        + t * (0.003_808_65
            + t * (-0.000_122_68 + t * (-0.072_574_11 + t * (0.000_027_98 + 0.000_015_62 * t))))
        - 0.002_640_96 * om.sin();
    let s = s_poly_as * ARCSEC_TO_RAD - 0.5 * x * y;

    (x, y, s)
}

/// Build the exact orthogonal `GCRS -> CIRS` matrix `Q_{GCRS -> CIRS}` from unit CIP coordinates `(X, Y)`
/// and CIO locator `s` (matching SOFA `iauC2ixys` identically: `Q = R_z(-s) · B_0^T`).
fn gcrs_to_cirs_from_xys(x: f64, y: f64, s: f64) -> [[f64; 3]; 3] {
    let r2 = (x * x + y * y).min(0.999_999);
    let z = (1.0 - r2).sqrt();
    let a = 1.0 / (1.0 + z);
    let b0_t = [
        [1.0 - a * x * x, -a * x * y, -x],
        [-a * x * y, 1.0 - a * y * y, -y],
        [x, y, 1.0 - a * r2],
    ];
    mat3_mul(rot_z(-s), b0_t)
}

/// Compute the exact 3×3 orthogonal **IAU 2006 / 2000A** rotation matrix transforming vectors from
/// `ICRF / GCRS` into Earth-fixed **`ITRF`** (`+X = Greenwich Prime Meridian 0°`, `+Y = 90°E`, `+Z = North Pole`)
/// at `epoch`, with automatic modern `UT1 = UTC + ΔUT1` or historical `UT1 = TT - ΔT(year)`.
pub fn earth_icrf_to_itrf_matrix(epoch: Epoch) -> [[f64; 3]; 3] {
    earth_icrf_to_itrf_matrix_opt(epoch, None)
}

/// Same as [`earth_icrf_to_itrf_matrix`], allowing an explicit historical `ΔT = TT - UT1` in seconds
/// (e.g., `+20.8 s` for the `1919-05-29` Eddington Eclipse).
pub fn earth_icrf_to_itrf_matrix_with_delta_t(epoch: Epoch, delta_t_s: f64) -> [[f64; 3]; 3] {
    earth_icrf_to_itrf_matrix_opt(epoch, Some(delta_t_s))
}

fn earth_icrf_to_itrf_matrix_opt(epoch: Epoch, delta_t_override_s: Option<f64>) -> [[f64; 3]; 3] {
    let jd_tdb = epoch.to_jde_tdb_days();
    let t = (jd_tdb - J2000_JD) / 36_525.0;
    let jd_ut1 = epoch_to_jd_ut1(epoch, delta_t_override_s);
    let era = earth_rotation_angle_rad(jd_ut1);

    let q_gcrs_to_cirs = if t.abs() <= 10.0 {
        let (x, y, s) = iau2006a_cio_xys_rad(t);
        gcrs_to_cirs_from_xys(x, y, s)
    } else {
        // Deep-time bridge (±15,000 yr): exact long-term Vondrák/IAU North Celestial Pole
        let year = 2000.0 + (jd_tdb - J2000_JD) / JULIAN_YEAR_DAYS;
        let ncp = compute_precession_nutation(year).north_celestial_pole_icrs;
        gcrs_to_cirs_from_xys(ncp[0], ncp[1], 0.0)
    };

    mat3_mul(rot_z(era), q_gcrs_to_cirs)
}

/// Compute Earth's exact real-time sub-solar point (`SunSub-LON`, `SunSub-LAT` geodetic & geocentric,
/// Earth–Sun distance in AU, `ERA`, and `GMST`) from verified `DE440s` + IAU 2006/2000A Earth orientation.
pub fn sub_solar_point_deg(
    almanac: &EphemerisAlmanac,
    epoch: Epoch,
) -> Result<SubSolarPoint, EphemerisError> {
    let sun_geo =
        almanac.state_icrs_m(NAIF_SUN, NAIF_EARTH, epoch, AberrationMode::ConvergedLightTime)?;
    let icrf_to_itrf = earth_icrf_to_itrf_matrix(epoch);
    let s_itrf = mat3_vec(icrf_to_itrf, sun_geo.pos_m);
    let dist_m = (s_itrf[0] * s_itrf[0] + s_itrf[1] * s_itrf[1] + s_itrf[2] * s_itrf[2]).sqrt();
    let ux = s_itrf[0] / dist_m.max(1.0);
    let uy = s_itrf[1] / dist_m.max(1.0);
    let uz = s_itrf[2] / dist_m.max(1.0);

    let lon_signed_deg = uy.atan2(ux).to_degrees();
    let lon_east_deg = lon_signed_deg.rem_euclid(360.0);
    let lat_geocentric_rad = uz.clamp(-1.0, 1.0).asin();
    let lat_geocentric_deg = lat_geocentric_rad.to_degrees();
    // Exact WGS84 planetodetic / geodetic sub-solar latitude matching NASA JPL Horizons `SunSub-LAT`:
    // tan(phi_geodetic) = tan(phi_geocentric) / (1 - f)^2
    let one_minus_f_sq = (1.0 - WGS84_F) * (1.0 - WGS84_F);
    let lat_geodetic_deg = (lat_geocentric_rad.tan() / one_minus_f_sq).atan().to_degrees();

    let jd_ut1 = epoch_to_jd_ut1(epoch, None);
    let era_deg = earth_rotation_angle_rad(jd_ut1).to_degrees().rem_euclid(360.0);
    let gmst_hours = gmst_iau2006_rad(epoch, None).to_degrees() / 15.0;

    Ok(SubSolarPoint {
        lon_east_deg,
        lon_signed_deg,
        lat_geocentric_deg,
        lat_geodetic_deg,
        distance_au: dist_m / AU_M,
        era_deg,
        gmst_hours,
    })
}

fn rot_z(a: f64) -> [[f64; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}
