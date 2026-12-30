//! Continuous Live Scientific Feed Parsers (Offline-First Cached JSON — ZERO MOCKS).
//!
//! Parses live official JSON snapshots cached locally via `scripts/fetch-m1-textures-and-render-crates.sh`
//! (or periodic live ingestion in Milestone 1+):
//! - **NASA JPL CNEOS Close-Approach Data (`cad.api`)**
//! - **CelesTrak GP OMM Active Space Stations / Satellites (`gp.php?FORMAT=json`)**
//! - **NASA Exoplanet Archive Confirmed Systems (`TAP/sync?...&format=json`)**

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::DataError;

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
