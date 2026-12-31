//! Continuous Live Scientific Feed Parsers (Offline-First Cached JSON — ZERO MOCKS).
//!
//! Parses live official JSON snapshots cached locally (or periodic live ingestion):
//! - **NASA JPL CNEOS Close-Approach Data (`cad.api`)**
//! - **CelesTrak GP OMM Active Space Stations / Satellites (`gp.php?FORMAT=json`)**
//! - **NASA Exoplanet Archive Confirmed Systems (`TAP/sync?...&format=json`)**
//! - **NOAA SWPC Live Solar Active Regions & Sunspots (`solar_regions.json`)**

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::DataError;
use crate::sha256::sha256_file_hex;

const AU_PER_LD: f64 = 384_400.0 / 149_597_870.7;

/// Real NEO close-approach record from NASA JPL CNEOS `cad.api`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeoCloseApproachRecord {
    pub designation: String,
    pub fullname: String,
    pub close_approach_date: String,
    pub dist_au: f64,
    pub dist_ld: f64,
    pub v_rel_km_s: f64,
    pub abs_mag_h: Option<f64>,
}

/// Real active Earth-orbiting satellite record from CelesTrak GP OMM JSON (`ISS`, `CSS`, etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SatelliteOmmRecord {
    #[serde(rename = "OBJECT_NAME")]
    pub object_name: String,
    #[serde(rename = "OBJECT_ID")]
    pub object_id: String,
    #[serde(rename = "NORAD_CAT_ID")]
    pub norad_cat_id: u64,
    #[serde(rename = "EPOCH")]
    pub epoch: String,
    #[serde(rename = "MEAN_MOTION")]
    pub mean_motion_rev_day: f64,
    #[serde(rename = "ECCENTRICITY")]
    pub eccentricity: f64,
    #[serde(rename = "INCLINATION")]
    pub inclination_deg: f64,
    #[serde(rename = "RA_OF_ASC_NODE")]
    pub ra_of_asc_node_deg: f64,
    #[serde(rename = "ARG_OF_PERICENTER")]
    pub arg_of_pericenter_deg: f64,
    #[serde(rename = "MEAN_ANOMALY")]
    pub mean_anomaly_deg: f64,
}

/// Real confirmed exoplanet record from NASA Exoplanet Archive TAP Sync JSON (Milestone 2 foundation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoplanetRecord {
    pub pl_name: String,
    pub hostname: String,
    pub sy_dist: Option<f64>,
    pub ra: Option<f64>,
    pub dec: Option<f64>,
    pub pl_orbper: Option<f64>,
    pub pl_rade: Option<f64>,
    pub pl_bmasse: Option<f64>,
    pub pl_eqt: Option<f64>,
    pub disc_year: Option<i32>,
    pub discoverymethod: Option<String>,
}

#[derive(Deserialize)]
struct JplCadRaw {
    fields: Vec<String>,
    #[serde(default)]
    data: Vec<Vec<Option<String>>>,
}

/// Parse official NASA JPL CNEOS `cad.api` JSON response into typed `NeoCloseApproachRecord`s.
pub fn parse_jpl_cad_json(raw: &str) -> Result<Vec<NeoCloseApproachRecord>, DataError> {
    let parsed: JplCadRaw = serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: "jpl-cneos-cad.json".into(),
        detail: e.to_string(),
    })?;

    let col = |name: &str| parsed.fields.iter().position(|f| f == name);
    let idx_des = col("des").ok_or_else(|| DataError::ParseError {
        context: "jpl-cneos-cad.json".into(),
        detail: "missing `des` field".into(),
    })?;
    let idx_cd = col("cd").ok_or_else(|| DataError::ParseError {
        context: "jpl-cneos-cad.json".into(),
        detail: "missing `cd` field".into(),
    })?;
    let idx_dist = col("dist").ok_or_else(|| DataError::ParseError {
        context: "jpl-cneos-cad.json".into(),
        detail: "missing `dist` field".into(),
    })?;
    let idx_vrel = col("v_rel").ok_or_else(|| DataError::ParseError {
        context: "jpl-cneos-cad.json".into(),
        detail: "missing `v_rel` field".into(),
    })?;
    let idx_h = col("h");
    let idx_full = col("fullname");

    let mut out = Vec::with_capacity(parsed.data.len());
    for row in parsed.data {
        let get_s = |i: usize| row.get(i).and_then(|o| o.as_deref()).unwrap_or("").trim();
        let des = get_s(idx_des).to_string();
        let cd = get_s(idx_cd).to_string();
        let Ok(dist_au) = get_s(idx_dist).parse::<f64>() else {
            continue;
        };
        let Ok(v_rel_km_s) = get_s(idx_vrel).parse::<f64>() else {
            continue;
        };
        let abs_mag_h = idx_h.and_then(|i| get_s(i).parse::<f64>().ok());
        let fullname = idx_full
            .map(|i| get_s(i).to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| des.clone());

        out.push(NeoCloseApproachRecord {
            designation: des,
            fullname,
            close_approach_date: cd,
            dist_au,
            dist_ld: dist_au / AU_PER_LD,
            v_rel_km_s,
            abs_mag_h,
        });
    }
    Ok(out)
}

/// Parse official CelesTrak GP OMM JSON response (`stations` / `active`).
pub fn parse_celestrak_omm_json(raw: &str) -> Result<Vec<SatelliteOmmRecord>, DataError> {
    serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: "celestrak-omm.json".into(),
        detail: e.to_string(),
    })
}

/// Parse official NASA Exoplanet Archive TAP Sync JSON response.
pub fn parse_exoplanet_tap_json(raw: &str) -> Result<Vec<ExoplanetRecord>, DataError> {
    serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: "nasa-exoplanets.json".into(),
        detail: e.to_string(),
    })
}

/// Helper to load a cached JSON feed from disk if present.
pub fn read_cached_feed_file(path: &Path) -> Result<String, DataError> {
    std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Raw daily solar active-region record from NOAA SWPC (`noaa-swpc-solar-regions.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoaaSolarRegionRecord {
    pub observed_date: String,
    pub region: i32,
    #[serde(default)]
    pub latitude: Option<f64>,
    #[serde(default)]
    pub longitude: Option<f64>,
    #[serde(default)]
    pub location: Option<String>,
    #[serde(default)]
    pub carrington_longitude: Option<f64>,
    #[serde(default)]
    pub area: Option<f64>,
    #[serde(default)]
    pub spot_class: Option<String>,
    #[serde(default)]
    pub extent: Option<f64>,
    #[serde(default)]
    pub number_spots: Option<u32>,
    #[serde(default)]
    pub mag_class: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub c_flare_probability: Option<u32>,
    #[serde(default)]
    pub m_flare_probability: Option<u32>,
    #[serde(default)]
    pub x_flare_probability: Option<u32>,
    #[serde(default)]
    pub proton_probability: Option<u32>,
    #[serde(default)]
    pub first_date: Option<String>,
}

/// Resolved live solar active region / sunspot group ready for GPU photosphere & HUD inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolarActiveRegionSnapshot {
    pub observed_date: String,
    pub region: i32,
    /// Heliographic latitude in degrees (`+N`, `-S`).
    pub latitude_deg: f64,
    /// Central-meridian heliographic longitude in degrees (`+E`, `-W` per NOAA SWPC convention).
    pub longitude_deg: f64,
    /// Carrington heliographic longitude in degrees `[0, 360)`.
    pub carrington_longitude_deg: f64,
    /// Sunspot group area in millionths of the visible solar hemisphere (`MSH`).
    pub area_msh: f64,
    /// Count of individual dark umbrae/spots inside this active group.
    pub number_spots: u32,
    pub spot_class: String,
    pub mag_class: String,
    pub c_flare_pct: u32,
    pub m_flare_pct: u32,
    pub x_flare_pct: u32,
}

impl SolarActiveRegionSnapshot {
    /// Physical angular radius of the sunspot umbra+penumbra complex on the unit solar sphere (radians).
    /// Derived from exact solar-hemisphere solid angle `Ω = 2π · (area_msh × 10^-6)` scaled smoothly
    /// for penumbral magnetic canopy extent.
    pub fn angular_radius_rad(&self) -> f64 {
        let msh = self.area_msh.max(12.0);
        let umbra_r = (2.0 * msh * 1.0e-6).sqrt();
        // Penumbra + bipolar group span is ~2.4x single-umbra radius; clamp to physical active-region range
        (umbra_r * 2.6).clamp(0.014, 0.145)
    }

    /// Magnetic complexity / flare-activity scalar `[0.2, 1.0]` used to scale coronal loop prominence arches.
    pub fn magnetic_activity_intensity(&self) -> f32 {
        let base = match self.mag_class.as_str() {
            "BGD" | "BG" | "BD" | "D" => 1.0_f32,
            "B" => 0.72,
            "A" => 0.45,
            _ => 0.35,
        };
        let flare_boost = (self.c_flare_pct as f32 * 0.004
            + self.m_flare_pct as f32 * 0.015
            + self.x_flare_pct as f32 * 0.04)
            .min(0.4);
        (base + flare_boost).clamp(0.25, 1.0)
    }
}

/// Exact **Snodgrass & Ulrich (1990)** solar photosphere sidereal differential rotation rate in deg/day:
/// `ω(φ) = 14.713° − 2.396° sin²φ − 1.787° sin⁴φ`.
pub fn snodgrass_ulrich_omega_deg_per_day(lat_deg: f64) -> f64 {
    let s = lat_deg.clamp(-90.0, 90.0).to_radians().sin();
    let s2 = s * s;
    14.713 - 2.396 * s2 - 1.787 * s2 * s2
}

/// Parse official NOAA SWPC `solar_regions.json` into typed `NoaaSolarRegionRecord` entries.
pub fn parse_noaa_solar_regions_json(raw: &str) -> Result<Vec<NoaaSolarRegionRecord>, DataError> {
    serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: "noaa-swpc-solar-regions.json".into(),
        detail: e.to_string(),
    })
}

/// Extract the latest observed solar-disk snapshot (`observed_date` max) from NOAA SWPC history,
/// deduplicating by active region ID and carrying forward last-measured area/spot count if a limb
/// region reports `null` area on its final limb-transit day.
pub fn latest_solar_disk_regions(
    records: &[NoaaSolarRegionRecord],
) -> (String, Vec<SolarActiveRegionSnapshot>) {
    let Some(latest_date) = records
        .iter()
        .map(|r| r.observed_date.as_str())
        .max()
        .map(ToString::to_string)
    else {
        return (String::new(), Vec::new());
    };

    // Index most-recent non-null area/spots/classes per region across the multi-day history
    let mut fallback_by_region: BTreeMap<i32, &NoaaSolarRegionRecord> = BTreeMap::new();
    for r in records {
        if r.area.is_some() || r.number_spots.is_some() {
            let replace = fallback_by_region
                .get(&r.region)
                .map(|prev| r.observed_date >= prev.observed_date)
                .unwrap_or(true);
            if replace {
                fallback_by_region.insert(r.region, r);
            }
        }
    }

    let mut dedup: BTreeMap<i32, SolarActiveRegionSnapshot> = BTreeMap::new();
    for r in records.iter().filter(|r| r.observed_date == latest_date) {
        let fb = fallback_by_region.get(&r.region).copied();
        let area_msh = r
            .area
            .or_else(|| fb.and_then(|f| f.area))
            .unwrap_or(20.0)
            .max(10.0);
        let number_spots = r
            .number_spots
            .or_else(|| fb.and_then(|f| f.number_spots))
            .unwrap_or(1)
            .max(1);
        let spot_class = r
            .spot_class
            .clone()
            .or_else(|| fb.and_then(|f| f.spot_class.clone()))
            .unwrap_or_else(|| "Axx".into());
        let mag_class = r
            .mag_class
            .clone()
            .or_else(|| fb.and_then(|f| f.mag_class.clone()))
            .unwrap_or_else(|| "A".into());

        dedup.insert(
            r.region,
            SolarActiveRegionSnapshot {
                observed_date: latest_date.clone(),
                region: r.region,
                latitude_deg: r.latitude.unwrap_or(0.0).clamp(-90.0, 90.0),
                longitude_deg: r.longitude.unwrap_or(0.0).clamp(-180.0, 180.0),
                carrington_longitude_deg: r
                    .carrington_longitude
                    .unwrap_or(0.0)
                    .rem_euclid(360.0),
                area_msh,
                number_spots,
                spot_class,
                mag_class,
                c_flare_pct: r.c_flare_probability.unwrap_or(0),
                m_flare_pct: r.m_flare_probability.unwrap_or(0),
                x_flare_pct: r.x_flare_probability.unwrap_or(0),
            },
        );
    }

    let mut out: Vec<SolarActiveRegionSnapshot> = dedup.into_values().collect();
    // Sort largest magnetic sunspot groups first so GPU & HUD highlight primary active regions
    out.sort_by(|a, b| {
        b.area_msh
            .total_cmp(&a.area_msh)
            .then_with(|| b.number_spots.cmp(&a.number_spots))
            .then_with(|| b.region.cmp(&a.region))
    });
    (latest_date, out)
}

#[derive(Deserialize)]
struct TexturesFeedsManifestEntry {
    sha256: String,
    #[allow(dead_code)]
    bytes: u64,
}

#[derive(Deserialize)]
struct TexturesFeedsManifest {
    textures: BTreeMap<String, TexturesFeedsManifestEntry>,
    feeds: BTreeMap<String, TexturesFeedsManifestEntry>,
}

/// Cryptographically verify every texture & live feed listed in `brahmand-textures-and-feeds-manifest.json`.
pub fn verify_textures_and_feeds_manifest(data_root: &Path) -> Result<(usize, usize), DataError> {
    let manifest_path = data_root.join("brahmand-textures-and-feeds-manifest.json");
    let raw = std::fs::read_to_string(&manifest_path).map_err(|_| {
        DataError::MissingVerifiedDataset {
            id: "brahmand-textures-and-feeds-manifest.json".into(),
            path: manifest_path.display().to_string(),
        }
    })?;
    let manifest: TexturesFeedsManifest =
        serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
            context: "brahmand-textures-and-feeds-manifest.json".into(),
            detail: e.to_string(),
        })?;

    for (fname, entry) in &manifest.textures {
        let p = data_root.join("textures").join(fname);
        if !p.exists() {
            return Err(DataError::MissingVerifiedDataset {
                id: fname.clone(),
                path: p.display().to_string(),
            });
        }
        let actual = sha256_file_hex(&p)?;
        if actual != entry.sha256 {
            return Err(DataError::ChecksumMismatch {
                id: fname.clone(),
                path: p.display().to_string(),
                expected: entry.sha256.clone(),
                actual,
            });
        }
    }
    for (fname, entry) in &manifest.feeds {
        let p = data_root.join("feeds").join(fname);
        if !p.exists() {
            return Err(DataError::MissingVerifiedDataset {
                id: fname.clone(),
                path: p.display().to_string(),
            });
        }
        let actual = sha256_file_hex(&p)?;
        if actual != entry.sha256 {
            return Err(DataError::ChecksumMismatch {
                id: fname.clone(),
                path: p.display().to_string(),
                expected: entry.sha256.clone(),
                actual,
            });
        }
    }
    Ok((manifest.textures.len(), manifest.feeds.len()))
}
