//! 1:1 Live Earth Sky & Topocentric Apparent Astronomy (`brahmand-ephemeris::sky`).
//!
//! Computes exact topocentric Azimuth/Altitude from ANY geodetic observer `(lat_deg, lon_deg, alt_m)`
//! on Earth's oblate `WGS84` ellipsoid, with IAU 2006 Earth Rotation Angle (`GMST`/`LST`),
//! Bennett (1982) atmospheric refraction, Mallama & Hilton (2018) apparent visual magnitudes,
//! and real solar twilight classification so the live sky matches looking outside 1:1.

use serde::{Deserialize, Serialize};

use crate::earth_orientation::gmst_iau2006_rad;
use crate::eclipse::{WGS84_A_M, WGS84_F};
use crate::{AberrationMode, EphemerisAlmanac, EphemerisError, Epoch, NAIF_EARTH, NAIF_SUN};

const AU_M: f64 = 149_597_870_700.0;

/// Geodetic observer location on Earth (`WGS84`), supporting live OS GPS/CoreLocation,
/// offline OS IANA timezone geolocation, and custom manual coordinates across all platforms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObserverLocation {
    pub name: String,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub elevation_m: f64,
    /// Atmospheric pressure in hPa (`1013.25` standard sea-level).
    pub pressure_hpa: f64,
    /// Ambient temperature in °C (`27.0` default tropical/temperate).
    pub temperature_c: f64,
}

impl ObserverLocation {
    /// Construct any geodetic observer on Earth's `WGS84` ellipsoid with standard atmospheric profile.
    pub fn new(name: impl Into<String>, lat_deg: f64, lon_deg: f64, elevation_m: f64) -> Self {
        Self {
            name: name.into(),
            lat_deg: lat_deg.clamp(-90.0, 90.0),
            lon_deg: ((lon_deg + 180.0).rem_euclid(360.0)) - 180.0,
            elevation_m,
            pressure_hpa: 1013.25,
            temperature_c: 22.0,
        }
    }

    /// Reference Kerala observer (Kochi, India: `9.9312° N, 76.2673° E`).
    pub fn kochi_kerala() -> Self {
        Self {
            name: "Kochi, Kerala, India".to_string(),
            lat_deg: 9.9312,
            lon_deg: 76.2673,
            elevation_m: 12.0,
            pressure_hpa: 1012.0,
            temperature_c: 28.0,
        }
    }

    /// Observer `WGS84` Earth-fixed Cartesian coordinates `(x, y, z)` in meters.
    pub fn ecef_m(&self) -> [f64; 3] {
        let lat = self.lat_deg.to_radians();
        let lon = self.lon_deg.to_radians();
        let (sl, cl) = lat.sin_cos();
        let (so, co) = lon.sin_cos();
        let e2 = WGS84_F * (2.0 - WGS84_F);
        let n = WGS84_A_M / (1.0 - e2 * sl * sl).sqrt();
        [
            (n + self.elevation_m) * cl * co,
            (n + self.elevation_m) * cl * so,
            (n * (1.0 - e2) + self.elevation_m) * sl,
        ]
    }
}

/// Physical twilight state derived from true topocentric solar altitude.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TwilightPhase {
    Daylight,
    CivilTwilight,
    NauticalTwilight,
    AstronomicalTwilight,
    TrueNight,
}

/// Topocentric sky coordinates & visual photometry of a celestial body as seen from `ObserverLocation`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopocentricSkyObject {
    pub naif_id: i32,
    pub name: String,
    /// Compass azimuth in degrees (`0° = North`, `90° = East`, `180° = South`, `270° = West`).
    pub azimuth_deg: f64,
    /// Geometric (vacuum) altitude above mathematical horizon in degrees (`-90°..+90°`).
    pub geometric_altitude_deg: f64,
    /// Apparent altitude including Bennett atmospheric refraction in degrees.
    pub apparent_altitude_deg: f64,
    /// True topocentric range in kilometers.
    pub range_km: f64,
    /// Apparent angular diameter in arcseconds (`2 * atan(R / range)`).
    pub angular_diameter_arcsec: f64,
    /// Apparent visual magnitude `V` (Mallama & Hilton 2018 phase-angle photometry).
    pub apparent_magnitude: f64,
    /// Unit direction vector in observer Local ENU `(East, North, Up)` after refraction.
    pub enu_direction: [f64; 3],
    pub above_horizon: bool,
}

/// Complete live sky snapshot from an Earth observer location at an exact epoch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSkySnapshot {
    pub observer_name: String,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub epoch_utc: String,
    pub local_sidereal_hours: f64,
    pub twilight: TwilightPhase,
    pub sun_apparent_altitude_deg: f64,
    pub objects: Vec<TopocentricSkyObject>,
}

/// Saemundsson (1986) / Meeus Eq. 16.4 atmospheric refraction correction in degrees from true
/// geometric altitude (exact inverse of Bennett 1982; accurate to `< 0.07'` down to horizon).
/// Yields `~0.573°` (`34.4'`) at true sunset (`h_geom = -0.57°` -> apparent horizon `0°`) and
/// `~0.485°` (`29.1'`) at the mathematical horizon (`h_geom = 0°`).
pub fn bennett_refraction_deg(geometric_alt_deg: f64, pressure_hpa: f64, temp_c: f64) -> f64 {
    if geometric_alt_deg < -2.0 {
        return 0.0;
    }
    let h = geometric_alt_deg.max(-1.0);
    let arg_deg = h + 10.3 / (h + 5.11);
    let r_arcmin = 1.02 / arg_deg.to_radians().tan();
    let pt_factor = (pressure_hpa / 1010.0) * (283.0 / (273.0 + temp_c));
    (r_arcmin * pt_factor / 60.0).max(0.0)
}

/// Exact IAU 2006 Local Mean Sidereal Time (LST) in hours `[0, 24)`.
pub fn local_sidereal_time_hours(epoch: Epoch, lon_deg: f64) -> f64 {
    let gmst_deg = gmst_iau2006_rad(epoch, None).to_degrees();
    let lst_deg = (gmst_deg + lon_deg).rem_euclid(360.0);
    lst_deg / 15.0
}

/// Compute real apparent visual magnitude `V` from true heliocentric distance `r_au`,
/// observer distance `delta_au`, and solar phase angle `alpha_deg` (Mallama & Hilton 2018).
pub fn apparent_visual_magnitude(
    naif_id: i32,
    r_au: f64,
    delta_au: f64,
    phase_deg: f64,
) -> f64 {
    if naif_id == NAIF_SUN {
        // Exact IAU 2015 apparent bolometric/visual solar magnitude at 1 AU = -26.74
        return -26.74 + 5.0 * delta_au.max(1e-6).log10();
    }
    let a = phase_deg.clamp(0.0, 179.0);
    let dist_term = 5.0 * (r_au.max(1e-6) * delta_au.max(1e-6)).log10();
    match naif_id {
        // Mercury (Mallama & Hilton 2018)
        1 | 199 => -0.613 + dist_term + 0.06328 * a - 1.6336e-3 * a * a + 3.3644e-5 * a.powi(3),
        // Venus (Mallama & Hilton 2018 Table 1, exact 4th-order phase curve up to 163.7 deg)
        2 | 299 => {
            -4.384
                + dist_term
                - 1.044e-3 * a
                + 3.687e-4 * a * a
                - 2.814e-6 * a.powi(3)
                + 8.938e-9 * a.powi(4)
        }
        // Earth (seen from space!)
        3 | 399 => -3.99 + dist_term + 0.025 * a,
        // Moon (H_V = +0.28 + opposition surge)
        301 => 0.28 + dist_term + 0.026 * a + 4.0e-9 * a.powi(4),
        // Mars
        4 | 499 => -1.601 + dist_term + 0.02267 * a - 1.302e-4 * a * a,
        // Jupiter
        5 | 599 => -9.395 + dist_term + 0.005 * a,
        // Saturn (globe + nominal ring tilt contribution)
        6 | 699 => -8.914 + dist_term + 0.026 * a,
        // Uranus
        7 | 799 => -7.110 + dist_term + 0.002 * a,
        // Neptune
        8 | 899 => -7.00 + dist_term + 0.002 * a,
        // Pluto
        9 | 999 => -0.45 + dist_term + 0.041 * a,
        _ => 10.0 + dist_term,
    }
}

/// Convert an Earth-centered ICRS position vector (`m`) into observer Local ENU `(East, North, Up)`
/// meters using Earth's `ICRF -> IAU_EARTH` matrix and `ObserverLocation`.
pub fn icrs_to_topocentric_enu_m(
    target_from_earth_icrs_m: [f64; 3],
    icrf_to_earth_fixed: [[f64; 3]; 3],
    observer: &ObserverLocation,
) -> [f64; 3] {
    let t_ecef = mat3_vec(icrf_to_earth_fixed, target_from_earth_icrs_m);
    let o_ecef = observer.ecef_m();
    let dx = t_ecef[0] - o_ecef[0];
    let dy = t_ecef[1] - o_ecef[1];
    let dz = t_ecef[2] - o_ecef[2];

    let lat = observer.lat_deg.to_radians();
    let lon = observer.lon_deg.to_radians();
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();

    let east = -so * dx + co * dy;
    let north = -sl * co * dx - sl * so * dy + cl * dz;
    let up = cl * co * dx + cl * so * dy + sl * dz;
    [east, north, up]
}

/// Evaluate the full 1:1 Live Earth Sky at `observer` and `epoch` for all requested Solar System bodies.
pub fn compute_live_sky(
    almanac: &EphemerisAlmanac,
    observer: &ObserverLocation,
    epoch: Epoch,
    bodies: &[(i32, &str)],
) -> Result<LiveSkySnapshot, EphemerisError> {
    // Uses exact IAU 2006 / 2000A Earth ICRF -> ITRF matrix (exact UT1 + precession + nutation)
    let icrf_to_earth = almanac.icrf_to_body_fixed_matrix(NAIF_EARTH, epoch)?;
    let sun_geo = almanac.state_icrs_m(NAIF_SUN, NAIF_EARTH, epoch, AberrationMode::ConvergedLightTime)?;

    let mut objects = Vec::with_capacity(bodies.len());
    let mut sun_alt_app = -90.0;

    for &(naif_id, name) in bodies {
        if naif_id == NAIF_EARTH {
            continue;
        }
        let target_geo =
            almanac.state_icrs_m(naif_id, NAIF_EARTH, epoch, AberrationMode::ConvergedLightTime)?;
        let enu = icrs_to_topocentric_enu_m(target_geo.pos_m, icrf_to_earth, observer);
        let range_m = norm(enu).max(1.0);
        let horiz = (enu[0] * enu[0] + enu[1] * enu[1]).sqrt();
        let geom_alt_deg = enu[2].atan2(horiz).to_degrees();
        let refr_deg =
            bennett_refraction_deg(geom_alt_deg, observer.pressure_hpa, observer.temperature_c);
        let app_alt_deg = (geom_alt_deg + refr_deg).clamp(-90.0, 90.0);
        let az_deg = enu[0].atan2(enu[1]).to_degrees().rem_euclid(360.0);

        let (sa, ca) = app_alt_deg.to_radians().sin_cos();
        let (saz, caz) = az_deg.to_radians().sin_cos();
        let enu_dir = [ca * saz, ca * caz, sa];

        // Solar phase angle & true apparent magnitude
        let r_sun_to_target = sub(target_geo.pos_m, sun_geo.pos_m);
        let r_au = norm(r_sun_to_target) / AU_M;
        let delta_au = range_m / AU_M;
        let phase_deg = if naif_id == NAIF_SUN {
            0.0
        } else {
            let to_sun = scale(r_sun_to_target, -1.0);
            let to_obs = scale(target_geo.pos_m, -1.0);
            let cos_a = (dot(to_sun, to_obs) / (norm(to_sun) * norm(to_obs)).max(1.0)).clamp(-1.0, 1.0);
            cos_a.acos().to_degrees()
        };
        let v_mag = apparent_visual_magnitude(naif_id, r_au, delta_au, phase_deg);

        let phys_id = if naif_id < 10 { naif_id * 100 + 99 } else { naif_id };
        let radius_m = almanac
            .pck()
            .body(phys_id)
            .map(|b| b.equatorial_radius_m())
            .unwrap_or(0.0);
        let ang_diam_arcsec = 2.0 * (radius_m / range_m).atan().to_degrees() * 3_600.0;

        if naif_id == NAIF_SUN {
            sun_alt_app = app_alt_deg;
        }

        objects.push(TopocentricSkyObject {
            naif_id,
            name: name.to_string(),
            azimuth_deg: az_deg,
            geometric_altitude_deg: geom_alt_deg,
            apparent_altitude_deg: app_alt_deg,
            range_km: range_m / 1_000.0,
            angular_diameter_arcsec: ang_diam_arcsec,
            apparent_magnitude: v_mag,
            enu_direction: enu_dir,
            above_horizon: app_alt_deg > -0.5,
        });
    }

    let twilight = if sun_alt_app >= -0.833 {
        TwilightPhase::Daylight
    } else if sun_alt_app >= -6.0 {
        TwilightPhase::CivilTwilight
    } else if sun_alt_app >= -12.0 {
        TwilightPhase::NauticalTwilight
    } else if sun_alt_app >= -18.0 {
        TwilightPhase::AstronomicalTwilight
    } else {
        TwilightPhase::TrueNight
    };

    Ok(LiveSkySnapshot {
        observer_name: observer.name.clone(),
        lat_deg: observer.lat_deg,
        lon_deg: observer.lon_deg,
        epoch_utc: epoch.to_string(),
        local_sidereal_hours: local_sidereal_time_hours(epoch, observer.lon_deg),
        twilight,
        sun_apparent_altitude_deg: sun_alt_app,
        objects,
    })
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}
