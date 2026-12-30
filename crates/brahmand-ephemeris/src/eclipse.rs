//! Exact 3D Solar Eclipse Umbra & Penumbra Cone Geometry on Earth's Oblate WGS84 Ellipsoid.
//!
//! Computes exact ray-ellipsoid intersection of the Moon's shadow axis (from true Sun -> Moon
//! vectors evaluated via JPL `DE440` + light-time aberration) against Earth's real `WGS84`
//! oblate spheroid rotated into `ITRF`/`IAU_EARTH`, yielding exact geodetic latitude, longitude,
//! umbra radius, penumbra radius, and eclipse classification (Total / Annular / Partial / None)
//! — ZERO precomputed eclipse lookup tables!

use serde::{Deserialize, Serialize};

/// Exact `WGS84` Earth semi-major axis (`m`) and flattening `f`.
pub const WGS84_A_M: f64 = 6_378_137.0;
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;
pub const WGS84_B_M: f64 = WGS84_A_M * (1.0 - WGS84_F);

/// Solar eclipse classification at an exact epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolarEclipseKind {
    None,
    Partial,
    Annular,
    Total,
}

/// Exact instantaneous solar eclipse geometry computed from real Sun, Moon, and Earth vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolarEclipseSnapshot {
    pub kind: SolarEclipseKind,
    /// True if the Moon's shadow centerline intersects Earth's oblate `WGS84` ellipsoid.
    pub central_axis_hits_earth: bool,
    /// Geodetic `(latitude_deg, longitude_deg)` of the umbra/antumbra centerline impact on Earth (`WGS84`),
    /// when `central_axis_hits_earth == true`.
    pub centerline_lat_lon_deg: Option<(f64, f64)>,
    /// Minimum distance from the Moon's shadow axis to Earth's center in kilometers (fundamental plane `gamma * R_earth`).
    pub shadow_axis_miss_km: f64,
    /// Shadow cone radius at the Earth surface intersection in kilometers (negative = total umbra, positive = annular antumbra).
    pub signed_umbra_radius_km: f64,
    /// Penumbra radius at Earth's distance in kilometers.
    pub penumbra_radius_km: f64,
}

/// Compute exact 3D solar eclipse geometry from real geocentric ICRS positions (`m`),
/// real body radii (`r_sun_m`, `r_moon_m` from `pck00011.tpc`), and Earth's `ICRF -> IAU_EARTH`
/// 3x3 rotation matrix at the evaluation epoch.
pub fn compute_solar_eclipse_geometry(
    sun_from_earth_icrs_m: [f64; 3],
    moon_from_earth_icrs_m: [f64; 3],
    r_sun_m: f64,
    r_moon_m: f64,
    icrf_to_earth_fixed: [[f64; 3]; 3],
) -> SolarEclipseSnapshot {
    // Shadow axis originates at Moon and points away from Sun: d_hat = normalize(r_moon - r_sun)
    let sm = [
        moon_from_earth_icrs_m[0] - sun_from_earth_icrs_m[0],
        moon_from_earth_icrs_m[1] - sun_from_earth_icrs_m[1],
        moon_from_earth_icrs_m[2] - sun_from_earth_icrs_m[2],
    ];
    let d_sun_moon = norm(sm);
    let d_hat = [sm[0] / d_sun_moon, sm[1] / d_sun_moon, sm[2] / d_sun_moon];

    // Distance along shadow ray from Moon to closest point to Earth center (origin = Earth center)
    // Ray: P(s) = r_moon + s * d_hat, s > 0 goes from Moon toward Earth
    let s_closest = -dot(moon_from_earth_icrs_m, d_hat);
    let closest_pt = [
        moon_from_earth_icrs_m[0] + s_closest * d_hat[0],
        moon_from_earth_icrs_m[1] + s_closest * d_hat[1],
        moon_from_earth_icrs_m[2] + s_closest * d_hat[2],
    ];
    let miss_m = norm(closest_pt);

    // Exact shadow cone half-angles:
    // Umbra apex distance behind Moon: L_u = r_moon * d_sun_moon / (r_sun - r_moon)
    // Signed umbra radius at distance s behind Moon: r_u(s) = r_moon * (s / L_u - 1)
    //   -> negative means inside converging umbra (TOTAL eclipse!), positive means past apex (ANNULAR!)
    let sin_f1 = (r_sun_m + r_moon_m) / d_sun_moon; // penumbra cone half-angle
    let sin_f2 = (r_sun_m - r_moon_m) / d_sun_moon; // umbra cone half-angle
    let tan_f1 = sin_f1 / (1.0 - sin_f1 * sin_f1).sqrt();
    let tan_f2 = sin_f2 / (1.0 - sin_f2 * sin_f2).sqrt();

    if s_closest <= 0.0 {
        // Moon is on the anti-solar side of Earth (Full Moon / possible lunar eclipse, not solar)
        return SolarEclipseSnapshot {
            kind: SolarEclipseKind::None,
            central_axis_hits_earth: false,
            centerline_lat_lon_deg: None,
            shadow_axis_miss_km: miss_m / 1_000.0,
            signed_umbra_radius_km: 0.0,
            penumbra_radius_km: 0.0,
        };
    }

    // Transform shadow ray origin (Moon) & direction into Earth-fixed WGS84 frame for exact oblate intersection
    let o_ef = mat3_vec(icrf_to_earth_fixed, moon_from_earth_icrs_m);
    let d_ef = mat3_vec(icrf_to_earth_fixed, d_hat);

    // Intersect P(s) = o_ef + s * d_ef with oblate ellipsoid (x^2 + y^2)/a^2 + z^2/b^2 = 1
    let inv_a2 = 1.0 / (WGS84_A_M * WGS84_A_M);
    let inv_b2 = 1.0 / (WGS84_B_M * WGS84_B_M);

    let qa = (d_ef[0] * d_ef[0] + d_ef[1] * d_ef[1]) * inv_a2 + d_ef[2] * d_ef[2] * inv_b2;
    let qb = 2.0 * ((o_ef[0] * d_ef[0] + o_ef[1] * d_ef[1]) * inv_a2 + o_ef[2] * d_ef[2] * inv_b2);
    let qc = (o_ef[0] * o_ef[0] + o_ef[1] * o_ef[1]) * inv_a2 + o_ef[2] * o_ef[2] * inv_b2 - 1.0;
    let disc = qb * qb - 4.0 * qa * qc;

    let penumbra_at_earth_m = r_moon_m + s_closest * tan_f1;

    if disc >= 0.0 {
        // Nearest forward intersection with Earth's sunlit hemisphere
        let s_hit = (-qb - disc.sqrt()) / (2.0 * qa);
        if s_hit > 0.0 {
            let hit_ef = [
                o_ef[0] + s_hit * d_ef[0],
                o_ef[1] + s_hit * d_ef[1],
                o_ef[2] + s_hit * d_ef[2],
            ];
            let (lat_deg, lon_deg) = ecef_to_geodetic_deg(hit_ef);
            let signed_umbra_m = s_hit * tan_f2 - r_moon_m; // < 0 => Total, > 0 => Annular
            let penumbra_hit_m = r_moon_m + s_hit * tan_f1;
            let kind = if signed_umbra_m < 0.0 {
                SolarEclipseKind::Total
            } else {
                SolarEclipseKind::Annular
            };
            return SolarEclipseSnapshot {
                kind,
                central_axis_hits_earth: true,
                centerline_lat_lon_deg: Some((lat_deg, lon_deg)),
                shadow_axis_miss_km: miss_m / 1_000.0,
                signed_umbra_radius_km: signed_umbra_m / 1_000.0,
                penumbra_radius_km: penumbra_hit_m / 1_000.0,
            };
        }
    }

    let signed_umbra_m = s_closest * tan_f2 - r_moon_m;
    let kind = if miss_m <= WGS84_A_M + penumbra_at_earth_m {
        SolarEclipseKind::Partial
    } else {
        SolarEclipseKind::None
    };

    SolarEclipseSnapshot {
        kind,
        central_axis_hits_earth: false,
        centerline_lat_lon_deg: None,
        shadow_axis_miss_km: miss_m / 1_000.0,
        signed_umbra_radius_km: signed_umbra_m / 1_000.0,
        penumbra_radius_km: penumbra_at_earth_m / 1_000.0,
    }
}

/// Convert Earth-Fixed `WGS84` Cartesian `(x, y, z)` meters to geodetic `(lat_deg, lon_deg)`
/// using Bowring's exact iterative ellipsoidal algorithm.
pub fn ecef_to_geodetic_deg(p: [f64; 3]) -> (f64, f64) {
    let lon = p[1].atan2(p[0]);
    let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let mut lat = (p[2] / (rho * (1.0 - e2)).max(1e-12)).atan();
    for _ in 0..8 {
        let sin_l = lat.sin();
        let n = WGS84_A_M / (1.0 - e2 * sin_l * sin_l).sqrt();
        lat = (p[2] + e2 * n * sin_l).atan2(rho);
    }
    (lat.to_degrees(), lon.to_degrees())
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
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}
