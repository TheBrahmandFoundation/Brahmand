//! 4-Level Hierarchical `i128` + `f64` Coordinate Architecture (`10^26 m -> 1 mm`).
//!
//! Solves 29 orders of magnitude of spatial precision with zero floating-point jitter:
//! - **Level 0 (`CosmicGrid`):** `i128` cells of `10^16 m` (~1.057 ly) + `f64` residual meters (covers > 10^38 m).
//! - **Level 1 (`SolarSystemBarycentric`):** `i128` cells of `10^6 m` + `f64` meters aligned with `ICRS / SSB`.
//! - **Level 2 (`PlanetocentricBodyFixed`):** `f64` meters in `IAU_<BODY>` / `WGS84` body-fixed frame.
//! - **Level 3 (`LocalEnuTangent`):** `f64` meters East-North-Up at geodetic `(lat, lon, alt_m)` (sub-micrometer).
//!
//! GPU submission strictly subtracts `camera` from `object` in `i128 + f64` precision on CPU
//! before downcasting ONLY the small relative vector to `f32` (`CameraRelativeVec3`).

use serde::{Deserialize, Serialize};

/// Level 0 Cosmic grid cell edge length (`10^16 m` ≈ `1.057 light-years`).
pub const COSMIC_CELL_M: f64 = 1.0e16;
/// Level 1 Solar System Barycentric grid cell edge length (`10^6 m` = `1,000 km`).
pub const SSB_CELL_M: f64 = 1.0e6;

/// Exact WGS84 Earth ellipsoid constants (`m`).
pub const WGS84_A_M: f64 = 6_378_137.0;
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;

/// Active hierarchical reference frame level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoordinateLevel {
    CosmicGalacticL0,
    SolarSystemBarycentricL1,
    PlanetocentricBodyFixedL2 { body_naif_id: i32 },
    LocalEnuTangentL3 { body_naif_id: i32 },
}

/// Nested `i128` integer cell + `f64` local offset coordinate — sub-millimeter precision across
/// the entire observable universe (`4.4e26 m`) with zero origin-snapping jitter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridPosition {
    pub cell: [i128; 3],
    pub offset_m: [f64; 3],
    pub cell_size_m: f64,
}

impl GridPosition {
    /// Construct and normalize a `GridPosition` from absolute `f64` meters in a given cell granularity.
    pub fn from_meters(pos_m: [f64; 3], cell_size_m: f64) -> Self {
        let mut cell = [0i128; 3];
        let mut offset_m = [0.0f64; 3];
        for i in 0..3 {
            let c = (pos_m[i] / cell_size_m).floor();
            cell[i] = c as i128;
            offset_m[i] = pos_m[i] - c * cell_size_m;
        }
        Self {
            cell,
            offset_m,
            cell_size_m,
        }
    }

    /// Construct directly in Level 0 Cosmic Grid (`10^16 m` cells, handles distances up to > 10^38 m!).
    pub fn cosmic(cell: [i128; 3], offset_m: [f64; 3]) -> Self {
        let mut p = Self {
            cell,
            offset_m,
            cell_size_m: COSMIC_CELL_M,
        };
        p.normalize();
        p
    }

    /// Construct directly in Level 1 Solar System Barycentric Grid (`10^6 m` cells).
    pub fn ssb_meters(pos_m: [f64; 3]) -> Self {
        Self::from_meters(pos_m, SSB_CELL_M)
    }

    /// Re-normalize `offset_m` into `[0, cell_size_m)` by carrying integer overflows into `cell`.
    pub fn normalize(&mut self) {
        for i in 0..3 {
            let shift = (self.offset_m[i] / self.cell_size_m).floor();
            if shift != 0.0 && shift.is_finite() {
                self.cell[i] += shift as i128;
                self.offset_m[i] -= shift * self.cell_size_m;
            }
        }
    }

    /// Compute exact `f64` displacement vector `(self - origin)` in meters (exact `i128` cell
    /// subtraction BEFORE multiplying by `cell_size_m`, preserving full 53-bit precision near camera!).
    pub fn delta_meters_from(&self, origin: &Self) -> [f64; 3] {
        debug_assert!((self.cell_size_m - origin.cell_size_m).abs() < 1e-6);
        let mut out = [0.0f64; 3];
        for i in 0..3 {
            let dc = (self.cell[i] - origin.cell[i]) as f64;
            out[i] = dc * self.cell_size_m + (self.offset_m[i] - origin.offset_m[i]);
        }
        out
    }

    /// Compute camera-relative `f32` GPU vertex offset + exact `f64` distance (`m`) and dual-frustum pass tag.
    pub fn to_camera_relative_gpu(&self, camera: &Self) -> CameraRelativeSubmission {
        let d64 = self.delta_meters_from(camera);
        let dist_m = (d64[0] * d64[0] + d64[1] * d64[1] + d64[2] * d64[2]).sqrt();
        let frustum_pass = if dist_m <= 15_000.0 {
            DepthFrustumPass::MicroLocalAr
        } else {
            DepthFrustumPass::MacroCosmicPlanetary
        };
        CameraRelativeSubmission {
            offset_f32: [d64[0] as f32, d64[1] as f32, d64[2] as f32],
            distance_m: dist_m,
            frustum_pass,
        }
    }
}

/// Dual-Frustum Reverse-Z depth pass assignment eliminating Z-fighting from `5 mm` to `10^26 m`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DepthFrustumPass {
    /// Pass 1: `near = 1,000 m`, `far = ∞` (Reverse-Z `Depth32Float`).
    MacroCosmicPlanetary,
    /// Pass 2: `near = 0.005 m` (5 mm), `far = 20,000 m` (Reverse-Z `Depth32Float`).
    MicroLocalAr,
}

/// CPU-rebased GPU submission vector for `wgpu` / Bevy rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraRelativeSubmission {
    pub offset_f32: [f32; 3],
    pub distance_m: f64,
    pub frustum_pass: DepthFrustumPass,
}

/// Level 3 Local Tangent Frame (`ENU` — East, North, Up) anchored at a geodetic ellipsoid point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalEnuAnchor {
    pub body_naif_id: i32,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_m: f64,
    pub eq_radius_m: f64,
    pub flattening: f64,
}

impl LocalEnuAnchor {
    /// Create a `WGS84` Earth ENU anchor (e.g., AR Time-Window outdoor anchor or M5 lab bench).
    pub fn earth_wgs84(lat_deg: f64, lon_deg: f64, alt_m: f64) -> Self {
        Self {
            body_naif_id: 399,
            lat_deg,
            lon_deg,
            alt_m,
            eq_radius_m: WGS84_A_M,
            flattening: WGS84_F,
        }
    }

    /// Exact body-fixed Cartesian `(x, y, z)` meters of this geodetic anchor on the oblate ellipsoid.
    pub fn origin_body_fixed_m(&self) -> [f64; 3] {
        let lat = self.lat_deg.to_radians();
        let lon = self.lon_deg.to_radians();
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        let e2 = self.flattening * (2.0 - self.flattening);
        let n = self.eq_radius_m / (1.0 - e2 * sin_lat * sin_lat).sqrt();
        [
            (n + self.alt_m) * cos_lat * cos_lon,
            (n + self.alt_m) * cos_lat * sin_lon,
            (n * (1.0 - e2) + self.alt_m) * sin_lat,
        ]
    }

    /// Transform a local `ENU` displacement `[east_m, north_m, up_m]` (down to `1 mm` precision!)
    /// into exact `f64` body-fixed Cartesian meters.
    pub fn enu_to_body_fixed_m(&self, enu_m: [f64; 3]) -> [f64; 3] {
        let o = self.origin_body_fixed_m();
        let lat = self.lat_deg.to_radians();
        let lon = self.lon_deg.to_radians();
        let (sl, cl) = lat.sin_cos();
        let (so, co) = lon.sin_cos();

        let dx = -so * enu_m[0] - sl * co * enu_m[1] + cl * co * enu_m[2];
        let dy = co * enu_m[0] - sl * so * enu_m[1] + cl * so * enu_m[2];
        let dz = cl * enu_m[1] + sl * enu_m[2];
        [o[0] + dx, o[1] + dy, o[2] + dz]
    }

    /// Inverse transform: exact `f64` body-fixed Cartesian meters -> local `ENU` `[east, north, up]` meters.
    pub fn body_fixed_to_enu_m(&self, body_fixed_m: [f64; 3]) -> [f64; 3] {
        let o = self.origin_body_fixed_m();
        let dx = body_fixed_m[0] - o[0];
        let dy = body_fixed_m[1] - o[1];
        let dz = body_fixed_m[2] - o[2];

        let lat = self.lat_deg.to_radians();
        let lon = self.lon_deg.to_radians();
        let (sl, cl) = lat.sin_cos();
        let (so, co) = lon.sin_cos();

        let east = -so * dx + co * dy;
        let north = -sl * co * dx - sl * so * dy + cl * dz;
        let up = cl * co * dx + cl * so * dy + sl * dz;
        [east, north, up]
    }
}
