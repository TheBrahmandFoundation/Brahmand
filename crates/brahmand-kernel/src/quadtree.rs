#![forbid(unsafe_code)]

//! Pillar A — Hierarchical Spherical Quadtree / CDLOD Planetary Patch Engine (`10^26 m -> 1 m`).
//!
//! Computes exact `f64` double-precision camera-relative planetary tiles & CDLOD patches for:
//! - **Earth** (`EPSG:3857` WebMercator zoom `0..=18`, sub-meter street detail!):
//!   - Esri World Imagery satellite tiles
//!   - NASA GIBS Blue Marble + Shaded Relief Bathymetry (`z = 0..=8`)
//!   - Mapzen / AWS Open Data Terrarium RGB Elevation DEM (`(R*256 + G + B/256) - 32768 m`)
//! - **Moon** (NASA Trek LRO WAC `303 ppd`, Equirectangular `2:1`, `z = 0..=7`)
//! - **Mars** (NASA Trek Viking Color `232 m/px`, Equirectangular `2:1`, `z = 0..=7`)
//! - **Mercury** (NASA Trek MESSENGER MDIS `665 m/px`, Equirectangular `2:1`, `z = 0..=6`)
//! - **All Gas/Ice Giants & Other Moons** (Venus, Jupiter, Saturn, Uranus, Neptune: procedural
//!   multi-band zonal wind/vortex/ring/icy-crust CDLOD zoom down to `z = 12`).

use serde::{Deserialize, Serialize};

use brahmand_ephemeris::{
    NAIF_EARTH, NAIF_MARS_BARYCENTER, NAIF_MERCURY_BARYCENTER, NAIF_MOON,
};

use crate::efficiency::PerformanceTier;

/// Authoritative open scientific planetary imagery / DEM layer kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TileLayerKind {
    EarthSatelliteEsri,
    EarthBlueMarbleGibs,
    EarthElevationTerrarium,
    MoonLroWac,
    MarsVikingColor,
    MercuryMessengerMdis,
    ProceduralPlanetDetail,
}

impl TileLayerKind {
    /// Native maximum zoom level served by this official scientific endpoint.
    pub fn max_native_zoom(self) -> u8 {
        match self {
            Self::EarthSatelliteEsri => 18,
            Self::EarthBlueMarbleGibs => 8,
            Self::EarthElevationTerrarium => 15,
            Self::MoonLroWac => 7,
            Self::MarsVikingColor => 7,
            Self::MercuryMessengerMdis => 6,
            Self::ProceduralPlanetDetail => 12,
        }
    }

    /// True if tile projection is `EPSG:3857` WebMercator (`2^z × 2^z`), false for Equirectangular `2:1` (`2^(z+1) × 2^z`).
    pub fn is_web_mercator(self) -> bool {
        matches!(
            self,
            Self::EarthSatelliteEsri | Self::EarthBlueMarbleGibs | Self::EarthElevationTerrarium
        )
    }

    /// Select the primary public scientific imagery layer for any Solar System body.
    pub fn primary_for_body(naif_id: i32) -> Self {
        match naif_id {
            NAIF_EARTH => Self::EarthSatelliteEsri,
            NAIF_MOON => Self::MoonLroWac,
            NAIF_MARS_BARYCENTER => Self::MarsVikingColor,
            NAIF_MERCURY_BARYCENTER => Self::MercuryMessengerMdis,
            _ => Self::ProceduralPlanetDetail,
        }
    }

    /// File extension used for local disk cache storage.
    pub fn file_ext(self) -> &'static str {
        match self {
            Self::EarthElevationTerrarium => "png",
            _ => "jpg",
        }
    }
}

/// Unique hierarchical planetary quadtree tile identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TileKey {
    pub body_naif_id: i32,
    pub layer: TileLayerKind,
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

impl TileKey {
    /// Grid dimensions `(cols_x, rows_y)` at zoom `z`.
    #[inline]
    pub fn grid_dims(layer: TileLayerKind, z: u8) -> (u32, u32) {
        let rows = 1u32.checked_shl(z as u32).unwrap_or(u32::MAX);
        let cols = if layer.is_web_mercator() {
            rows
        } else {
            rows.saturating_mul(2)
        };
        (cols, rows)
    }

    /// Parent tile key one zoom level coarser (`z - 1`).
    pub fn parent(self) -> Option<Self> {
        if self.z == 0 {
            return None;
        }
        Some(Self {
            body_naif_id: self.body_naif_id,
            layer: self.layer,
            z: self.z - 1,
            x: self.x >> 1,
            y: self.y >> 1,
        })
    }

    /// Return the 4 quadtree child keys at `z + 1`.
    pub fn children(self) -> [Self; 4] {
        let nz = self.z + 1;
        let bx = self.x << 1;
        let by = self.y << 1;
        [
            Self { z: nz, x: bx, y: by, ..self },
            Self { z: nz, x: bx + 1, y: by, ..self },
            Self { z: nz, x: bx, y: by + 1, ..self },
            Self { z: nz, x: bx + 1, y: by + 1, ..self },
        ]
    }
}

/// Construct the exact verified HTTPS URL for one of the 6 public open scientific tile endpoints.
pub fn tile_url_for_key(key: &TileKey) -> Option<String> {
    if key.z > key.layer.max_native_zoom() {
        return None;
    }
    let (cols, rows) = TileKey::grid_dims(key.layer, key.z);
    if key.x >= cols || key.y >= rows {
        return None;
    }
    let (z, x, y) = (key.z, key.x, key.y);
    match key.layer {
        TileLayerKind::EarthSatelliteEsri => Some(format!(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        )),
        TileLayerKind::EarthBlueMarbleGibs => Some(format!(
            "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_ShadedRelief_Bathymetry/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpeg"
        )),
        TileLayerKind::EarthElevationTerrarium => Some(format!(
            "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
        )),
        TileLayerKind::MoonLroWac => Some(format!(
            "https://trek.nasa.gov/tiles/Moon/EQ/LRO_WAC_Mosaic_Global_303ppd_v02/1.0.0/default/default028mm/{z}/{y}/{x}.jpg"
        )),
        TileLayerKind::MarsVikingColor => Some(format!(
            "https://trek.nasa.gov/tiles/Mars/EQ/Mars_Viking_MDIM21_ClrMosaic_global_232m/1.0.0/default/default028mm/{z}/{y}/{x}.jpg"
        )),
        TileLayerKind::MercuryMessengerMdis => Some(format!(
            "https://trek.nasa.gov/tiles/Mercury/EQ/Mercury_MESSENGER_MDIS_Basemap_EnhancedColor_Mosaic_Global_665m/1.0.0/default/default028mm/{z}/{y}/{x}.jpg"
        )),
        TileLayerKind::ProceduralPlanetDetail => None,
    }
}

/// Exact **Mapzen / AWS Terrarium RGB DEM** formula: `elevation_m = (R * 256 + G + B / 256) - 32768`.
#[inline]
pub fn decode_terrarium_elevation_m(r: u8, g: u8, b: u8) -> f32 {
    (r as f32) * 256.0 + (g as f32) + (b as f32) / 256.0 - 32_768.0
}

/// Exact inverse encoder for Terrarium RGB DEM elevation in meters (`-32,768..+32,767.99 m`).
#[inline]
pub fn encode_terrarium_rgb(elevation_m: f32) -> [u8; 3] {
    let shifted = (elevation_m + 32_768.0).clamp(0.0, 65_535.996);
    let r = (shifted / 256.0).floor().clamp(0.0, 255.0) as u8;
    let rem = shifted - (r as f32) * 256.0;
    let g = rem.floor().clamp(0.0, 255.0) as u8;
    let b = ((rem - g as f32) * 256.0).round().clamp(0.0, 255.0) as u8;
    [r, g, b]
}

/// Geographic bounding box `(lat_min_deg, lat_max_deg, lon_min_deg, lon_max_deg)` of `key`.
pub fn tile_geographic_bounds_deg(key: &TileKey) -> (f64, f64, f64, f64) {
    let (cols, rows) = TileKey::grid_dims(key.layer, key.z);
    let cols_f = cols as f64;
    let rows_f = rows as f64;
    let lon_min = -180.0 + (key.x as f64 / cols_f) * 360.0;
    let lon_max = -180.0 + ((key.x + 1) as f64 / cols_f) * 360.0;

    if key.layer.is_web_mercator() {
        let merc_lat = |ty: f64| -> f64 {
            let n = std::f64::consts::PI * (1.0 - 2.0 * ty / rows_f);
            n.sinh().atan().to_degrees()
        };
        let lat_max = merc_lat(key.y as f64);
        let lat_min = merc_lat((key.y + 1) as f64);
        (lat_min, lat_max, lon_min, lon_max)
    } else {
        // NASA Trek Equirectangular: y = 0 at +90°N, y = rows at -90°S
        let lat_max = 90.0 - (key.y as f64 / rows_f) * 180.0;
        let lat_min = 90.0 - ((key.y + 1) as f64 / rows_f) * 180.0;
        (lat_min, lat_max, lon_min, lon_max)
    }
}

/// Active visible spherical quadtree patch selected for rendering on this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchSubmission {
    pub key: TileKey,
    pub lat_min_deg: f64,
    pub lat_max_deg: f64,
    pub lon_min_deg: f64,
    pub lon_max_deg: f64,
    /// Unit outward normal of the patch center in body-fixed coordinates (`+Z = North`, `+X = PM`).
    pub center_unit_bf: [f64; 3],
    /// Exact `f64` camera-to-patch-center distance in SI meters.
    pub distance_m: f64,
    /// Cosine of angular offset from the camera view center (`1.0` = dead center of screen).
    pub center_view_cos: f64,
    /// Computed Screen-Space Error in pixels.
    pub sse_px: f64,
    /// Smooth CDLOD morph blend factor `[0.0, 1.0]` preventing seams between adjacent zoom levels.
    pub cdlod_morph: f32,
}

/// Zero-allocation reusable Spherical Quadtree / CDLOD patch selector (`10^26 m -> 1 m`).
#[derive(Debug, Clone, Default)]
pub struct SphericalQuadtreeSelector {
    stack: Vec<TileKey>,
    selected: Vec<PatchSubmission>,
}

impl SphericalQuadtreeSelector {
    pub fn new() -> Self {
        Self {
            stack: Vec::with_capacity(512),
            selected: Vec::with_capacity(256),
        }
    }

    /// Select visible, horizon-culled, frustum-culled, SSE-refined planetary patches for `body_naif_id`
    /// using exact `f64` camera position & forward vector in **body-fixed coordinates** (`meters`).
    #[allow(clippy::too_many_arguments)]
    pub fn select_patches(
        &mut self,
        body_naif_id: i32,
        layer: TileLayerKind,
        body_radius_m: f64,
        cam_pos_bf_m: [f64; 3],
        cam_forward_bf: [f64; 3],
        fov_y_rad: f64,
        viewport_height_px: f64,
        tier: PerformanceTier,
    ) -> &[PatchSubmission] {
        self.stack.clear();
        self.selected.clear();

        let budget = tier.budget();
        let max_zoom = budget.max_quadtree_zoom.min(layer.max_native_zoom());
        let sse_limit = budget.sse_threshold_px.max(2.0);
        let cam_r = norm3_f64(cam_pos_bf_m);
        if cam_r <= body_radius_m * 0.99 || body_radius_m <= 100.0 {
            return &self.selected;
        }
        let cam_unit = [
            cam_pos_bf_m[0] / cam_r,
            cam_pos_bf_m[1] / cam_r,
            cam_pos_bf_m[2] / cam_r,
        ];
        // Exact spherical horizon cutoff cosine: `cos(theta_h) = R / cam_r`
        let cos_horizon = (body_radius_m / cam_r).clamp(0.0, 1.0);
        let proj_scale = viewport_height_px.max(1.0) / (2.0 * (0.5 * fov_y_rad.max(0.05)).tan());
        // Conservative diagonal half-FOV cone for fast frustum rejection
        let half_diag_fov = (0.5 * fov_y_rad * 1.65).min(1.52);
        let cos_frustum = half_diag_fov.cos();

        // Seed root tiles at `z = 1` (`2x2` WebMercator / `4x2` Equirectangular NASA Trek Moon/Mars/Mercury)
        // so root angular half-diagonals stay well-conditioned and never prematurely horizon-cull!
        let seed_z = 1u8;
        let (cols, rows) = TileKey::grid_dims(layer, seed_z);
        for y in 0..rows {
            for x in 0..cols {
                self.stack.push(TileKey {
                    body_naif_id,
                    layer,
                    z: seed_z,
                    x,
                    y,
                });
            }
        }

        while let Some(key) = self.stack.pop() {
            let (lat_min, lat_max, lon_min, lon_max) = tile_geographic_bounds_deg(&key);
            let lat_mid = 0.5 * (lat_min + lat_max);
            let lon_mid = 0.5 * (lon_min + lon_max);
            let center_unit = lat_lon_to_unit_bf(lat_mid, lon_mid);

            // Angular half-diagonal radius of this spherical tile patch (clamped <= pi/2 for sin()!)
            let d_lat = (lat_max - lat_min).abs().to_radians();
            let d_lon = (lon_max - lon_min).abs().to_radians() * lat_mid.to_radians().cos().abs().max(0.15);
            let patch_ang_r = 0.62 * d_lat.hypot(d_lon);
            let patch_arc_m = body_radius_m * (d_lat.max(d_lon));

            // 1. Spherical Horizon Cull (skip on coarse root tiles `z <= 1` or `patch_ang_r >= pi/2`
            //    so close orbital views of Moon/Mars/Mercury NEVER reject root quadrants!)
            if key.z > 1 && patch_ang_r < std::f64::consts::FRAC_PI_2 {
                let dot_cam = dot3_f64(center_unit, cam_unit);
                let horizon_margin = patch_ang_r.sin() * 1.25 + 0.08;
                if dot_cam < cos_horizon - horizon_margin {
                    continue;
                }
            }

            // 2. Exact `f64` camera-to-patch distance & frustum cone check
            let patch_pos_bf = [
                center_unit[0] * body_radius_m,
                center_unit[1] * body_radius_m,
                center_unit[2] * body_radius_m,
            ];
            let rel = [
                patch_pos_bf[0] - cam_pos_bf_m[0],
                patch_pos_bf[1] - cam_pos_bf_m[1],
                patch_pos_bf[2] - cam_pos_bf_m[2],
            ];
            let dist_center = norm3_f64(rel);
            let patch_bound_r = (patch_arc_m * 0.72).min(body_radius_m * 1.5);
            let dist_surface = (dist_center - patch_bound_r).max(1.0);

            let dir_to_patch = if dist_center > 1e-6 {
                [
                    rel[0] / dist_center,
                    rel[1] / dist_center,
                    rel[2] / dist_center,
                ]
            } else {
                cam_forward_bf
            };
            let center_view_cos = dot3_f64(dir_to_patch, cam_forward_bf).clamp(-1.0, 1.0);

            if key.z > 1 && dist_center > patch_bound_r * 1.15 {
                let angular_pad = (patch_bound_r / dist_center).min(1.0).asin();
                let cos_req = (half_diag_fov + angular_pad).min(std::f64::consts::FRAC_PI_2).cos();
                if center_view_cos < cos_req.min(cos_frustum) - 0.05 {
                    continue;
                }
            }

            // 3. Screen-Space Error (SSE): geometric texel/mesh error (`patch_arc_m / 64`) projected in px
            let geometric_error_m = patch_arc_m / 64.0;
            let sse_px = (geometric_error_m / dist_surface) * proj_scale;

            let can_subdivide = key.z < max_zoom
                && sse_px > sse_limit
                && (self.selected.len() + self.stack.len() + 4) <= budget.max_quadtree_patches;

            if can_subdivide {
                let mut children = key.children();
                // Push off-center children FIRST so LIFO stack pops & subdivides the dead-center
                // screen patch FIRST under tight `max_quadtree_patches` budgets!
                children.sort_by(|a, b| {
                    let (a_la0, a_la1, a_lo0, a_lo1) = tile_geographic_bounds_deg(a);
                    let (b_la0, b_la1, b_lo0, b_lo1) = tile_geographic_bounds_deg(b);
                    let ua = lat_lon_to_unit_bf(0.5 * (a_la0 + a_la1), 0.5 * (a_lo0 + a_lo1));
                    let ub = lat_lon_to_unit_bf(0.5 * (b_la0 + b_la1), 0.5 * (b_lo0 + b_lo1));
                    let ra = [
                        ua[0] * body_radius_m - cam_pos_bf_m[0],
                        ua[1] * body_radius_m - cam_pos_bf_m[1],
                        ua[2] * body_radius_m - cam_pos_bf_m[2],
                    ];
                    let rb = [
                        ub[0] * body_radius_m - cam_pos_bf_m[0],
                        ub[1] * body_radius_m - cam_pos_bf_m[1],
                        ub[2] * body_radius_m - cam_pos_bf_m[2],
                    ];
                    let ca = dot3_f64(ra, cam_forward_bf) / norm3_f64(ra).max(1.0);
                    let cb = dot3_f64(rb, cam_forward_bf) / norm3_f64(rb).max(1.0);
                    ca.total_cmp(&cb)
                });
                for ch in children {
                    self.stack.push(ch);
                }
            } else if self.selected.len() < budget.max_quadtree_patches {
                let cdlod_morph = ((sse_px / sse_limit) - 0.65).clamp(0.0, 1.0) as f32;
                self.selected.push(PatchSubmission {
                    key,
                    lat_min_deg: lat_min,
                    lat_max_deg: lat_max,
                    lon_min_deg: lon_min,
                    lon_max_deg: lon_max,
                    center_unit_bf: center_unit,
                    distance_m: dist_surface,
                    center_view_cos,
                    sse_px,
                    cdlod_morph,
                });
            }
        }

        // Center-of-screen first priority: sort by angular distance from view center (then deepest zoom,
        // then closest distance) so the exact city/mountain/crater under the user's cursor ALWAYS
        // wins GPU tile atlas slots and network fetch priority over horizon tiles!
        self.selected.sort_by(|a, b| {
            let score_a = (1.0 - a.center_view_cos) + 0.05 * (a.distance_m / body_radius_m.max(1.0));
            let score_b = (1.0 - b.center_view_cos) + 0.05 * (b.distance_m / body_radius_m.max(1.0));
            score_a
                .total_cmp(&score_b)
                .then_with(|| b.key.z.cmp(&a.key.z))
                .then_with(|| a.distance_m.total_cmp(&b.distance_m))
        });
        &self.selected
    }

    pub fn selected_patches(&self) -> &[PatchSubmission] {
        &self.selected
    }

    pub fn deepest_active_zoom(&self) -> u8 {
        self.selected.iter().map(|p| p.key.z).max().unwrap_or(0)
    }
}

/// Exact inverse Web Mercator (`EPSG:3857`) latitude interpolation inside a tile's `[lat_min, lat_max]`
/// bounds for normalized vertical patch coordinate `v` (`0.0 = North edge lat_max`, `1.0 = South edge lat_min`).
/// Mirrors `patch_vs` in `universe.wgsl` bit-for-bit so every Esri satellite pixel and Terrarium DEM meter
/// maps 1:1 to exact WGS84 GPS coordinates across all zoom levels `z = 0..18`.
pub fn web_mercator_interp_lat_deg(lat_min_deg: f64, lat_max_deg: f64, v: f64) -> f64 {
    let max_rad = 85.051_128_78_f64.to_radians();
    let l_max = lat_max_deg.to_radians().clamp(-max_rad, max_rad);
    let l_min = lat_min_deg.to_radians().clamp(-max_rad, max_rad);
    let merc_max = (std::f64::consts::FRAC_PI_4 + 0.5 * l_max).tan().ln();
    let merc_min = (std::f64::consts::FRAC_PI_4 + 0.5 * l_min).tan().ln();
    let merc_y = merc_max + (merc_min - merc_max) * v.clamp(0.0, 1.0);
    (2.0 * merc_y.exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees()
}

/// Convert geodetic/centric `(lat_deg, lon_deg)` to body-fixed unit vector (`+Z = North`, `+X = Prime Meridian`).
#[inline]
pub fn lat_lon_to_unit_bf(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let (sl, cl) = lat_deg.to_radians().sin_cos();
    let (so, co) = lon_deg.to_radians().sin_cos();
    [cl * co, cl * so, sl]
}

fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3_f64(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
