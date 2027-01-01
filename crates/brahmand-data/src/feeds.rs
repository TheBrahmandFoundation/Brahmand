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

/// Real active Earth-orbiting satellite record from CelesTrak GP OMM JSON (`stations`, `gnss`, `weather`, `active`).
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
    #[serde(rename = "BSTAR", default)]
    pub bstar: f64,
    #[serde(rename = "MEAN_MOTION_DOT", default)]
    pub mean_motion_dot: f64,
    #[serde(rename = "MEAN_MOTION_DDOT", default)]
    pub mean_motion_ddot: f64,
    #[serde(rename = "EPHEMERIS_TYPE", default)]
    pub ephemeris_type: u8,
    #[serde(rename = "CLASSIFICATION_TYPE", default)]
    pub classification_type: String,
    #[serde(rename = "ELEMENT_SET_NO", default)]
    pub element_set_no: u32,
    #[serde(rename = "REV_AT_EPOCH", default)]
    pub rev_at_epoch: u64,
}

/// Free open unauthenticated live ADS-B data source tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdsbProviderKind {
    AdsbFi,
    AdsbLol,
    OpenSky,
}

impl AdsbProviderKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::AdsbFi => "adsb.fi",
            Self::AdsbLol => "adsb.lol",
            Self::OpenSky => "OpenSky",
        }
    }
}

/// Real live ADS-B aircraft state vector normalized strictly into SI units (`deg`, `m`, `m/s`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveAircraftRecord {
    pub icao24: String,
    pub callsign: String,
    pub registration: String,
    pub aircraft_type: String,
    pub description: String,
    pub origin_country: String,
    pub lat_deg: f64,
    pub lon_deg: f64,
    /// Barometric (or geometric fallback) altitude above WGS84 sea level in meters (`m`).
    pub altitude_m: f64,
    /// Ground speed in meters per second (`m/s`).
    pub ground_speed_m_s: f64,
    /// True ground track heading clockwise from North in degrees (`0..360`).
    pub track_deg: f64,
    /// Vertical climb/descent rate in meters per second (`m/s`).
    pub vertical_rate_m_s: f64,
    pub on_ground: bool,
    pub squawk: String,
    /// Age of last position contact in seconds at snapshot time.
    pub seen_pos_s: f64,
    pub provider: AdsbProviderKind,
    /// Unix epoch timestamp (seconds) of this live observation.
    pub snapshot_unix_s: f64,
}

const FEET_TO_METERS: f64 = 0.3048;
const KNOTS_TO_M_S: f64 = 1_852.0 / 3_600.0;
const FPM_TO_M_S: f64 = 0.3048 / 60.0;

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

/// Parse official CelesTrak GP OMM JSON response (`stations` / `gnss` / `weather` / `active`).
pub fn parse_celestrak_omm_json(raw: &str) -> Result<Vec<SatelliteOmmRecord>, DataError> {
    serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: "celestrak-omm.json".into(),
        detail: e.to_string(),
    })
}

/// Parse readsb/tar1090 live ADS-B JSON (`opendata.adsb.fi` v3 & `api.adsb.lol` v2).
pub fn parse_readsb_adsb_json(
    raw: &str,
    provider: AdsbProviderKind,
    now_unix_s: f64,
) -> Result<Vec<LiveAircraftRecord>, DataError> {
    let v: serde_json::Value = serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: format!("adsb-readsb-{}", provider.label()),
        detail: e.to_string(),
    })?;
    let snap_time = v
        .get("now")
        .and_then(|n| n.as_f64())
        .map(|t| if t > 1e12 { t / 1_000.0 } else { t })
        .unwrap_or(now_unix_s);
    let arr = v
        .get("ac")
        .or_else(|| v.get("aircraft"))
        .and_then(|a| a.as_array())
        .ok_or_else(|| DataError::ParseError {
            context: format!("adsb-readsb-{}", provider.label()),
            detail: "missing `ac` / `aircraft` array".into(),
        })?;

    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(lat_deg) = item.get("lat").and_then(|x| x.as_f64()) else {
            continue;
        };
        let Some(lon_deg) = item.get("lon").and_then(|x| x.as_f64()) else {
            continue;
        };
        if !lat_deg.is_finite()
            || !lon_deg.is_finite()
            || !(-90.0..=90.0).contains(&lat_deg)
            || !(-180.0..=180.0).contains(&lon_deg)
        {
            continue;
        }
        let icao24 = item
            .get("hex")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if icao24.is_empty() {
            continue;
        }
        let callsign = item
            .get("flight")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let registration = item
            .get("r")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let aircraft_type = item
            .get("t")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let description = item
            .get("desc")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let squawk = item
            .get("squawk")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        let (on_ground, alt_ft) = match item.get("alt_baro") {
            Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("ground") => (true, 0.0),
            Some(val) if val.as_f64().is_some() => (false, val.as_f64().unwrap_or(0.0)),
            _ => (
                false,
                item.get("alt_geom").and_then(|x| x.as_f64()).unwrap_or(0.0),
            ),
        };
        let altitude_m = (alt_ft * FEET_TO_METERS).clamp(0.0, 28_000.0);
        let gs_kt = item.get("gs").and_then(|x| x.as_f64()).unwrap_or(0.0).max(0.0);
        let ground_speed_m_s = gs_kt * KNOTS_TO_M_S;
        let track_deg = item
            .get("track")
            .or_else(|| item.get("true_heading"))
            .or_else(|| item.get("mag_heading"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0)
            .rem_euclid(360.0);
        let vr_fpm = item
            .get("baro_rate")
            .or_else(|| item.get("geom_rate"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0);
        let vertical_rate_m_s = (vr_fpm * FPM_TO_M_S).clamp(-60.0, 60.0);
        let seen_pos_s = item
            .get("seen_pos")
            .or_else(|| item.get("seen"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0)
            .max(0.0);

        out.push(LiveAircraftRecord {
            icao24,
            callsign,
            registration,
            aircraft_type,
            description,
            origin_country: String::new(),
            lat_deg,
            lon_deg,
            altitude_m,
            ground_speed_m_s,
            track_deg,
            vertical_rate_m_s,
            on_ground,
            squawk,
            seen_pos_s,
            provider,
            snapshot_unix_s: snap_time,
        });
    }
    Ok(out)
}

/// Parse OpenSky Network global `/api/states/all` JSON response (SI meters & m/s natively).
pub fn parse_opensky_states_json(raw: &str) -> Result<(f64, Vec<LiveAircraftRecord>), DataError> {
    let v: serde_json::Value = serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: "opensky-states-all.json".into(),
        detail: e.to_string(),
    })?;
    let snap_time = v.get("time").and_then(|t| t.as_f64()).unwrap_or(0.0);
    let Some(states) = v.get("states").and_then(|s| s.as_array()) else {
        return Ok((snap_time, Vec::new()));
    };

    let mut out = Vec::with_capacity(states.len());
    for row in states {
        let Some(cols) = row.as_array() else { continue };
        if cols.len() < 12 {
            continue;
        }
        let Some(lon_deg) = cols[5].as_f64() else { continue };
        let Some(lat_deg) = cols[6].as_f64() else { continue };
        if !lat_deg.is_finite()
            || !lon_deg.is_finite()
            || !(-90.0..=90.0).contains(&lat_deg)
            || !(-180.0..=180.0).contains(&lon_deg)
        {
            continue;
        }
        let icao24 = cols[0].as_str().unwrap_or("").trim().to_ascii_lowercase();
        if icao24.is_empty() {
            continue;
        }
        let callsign = cols[1].as_str().unwrap_or("").trim().to_string();
        let origin_country = cols[2].as_str().unwrap_or("").trim().to_string();
        let time_pos = cols[3].as_f64().unwrap_or(snap_time);
        let on_ground = cols[8].as_bool().unwrap_or(false);
        let altitude_m = if on_ground {
            0.0
        } else {
            cols[7]
                .as_f64()
                .or_else(|| cols.get(13).and_then(|x| x.as_f64()))
                .unwrap_or(0.0)
                .clamp(0.0, 28_000.0)
        };
        let ground_speed_m_s = cols[9].as_f64().unwrap_or(0.0).max(0.0);
        let track_deg = cols[10].as_f64().unwrap_or(0.0).rem_euclid(360.0);
        let vertical_rate_m_s = cols[11].as_f64().unwrap_or(0.0).clamp(-60.0, 60.0);
        let squawk = cols
            .get(14)
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        out.push(LiveAircraftRecord {
            icao24,
            callsign,
            registration: String::new(),
            aircraft_type: String::new(),
            description: String::new(),
            origin_country,
            lat_deg,
            lon_deg,
            altitude_m,
            ground_speed_m_s,
            track_deg,
            vertical_rate_m_s,
            on_ground,
            squawk,
            seen_pos_s: (snap_time - time_pos).max(0.0),
            provider: AdsbProviderKind::OpenSky,
            snapshot_unix_s: snap_time,
        });
    }
    Ok((snap_time, out))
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

#[derive(Deserialize)]
struct RealismLeapEntry {
    sha256: String,
    #[allow(dead_code)]
    bytes: u64,
    #[serde(default)]
    records: usize,
}

#[derive(Deserialize)]
struct RealismLeapManifest {
    #[serde(default)]
    feeds: BTreeMap<String, RealismLeapEntry>,
    #[serde(default)]
    catalogs: BTreeMap<String, RealismLeapEntry>,
    #[serde(default)]
    textures: BTreeMap<String, RealismLeapEntry>,
}

/// Summary after fail-closed SHA-256 verification of `brahmand-realism-leap-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RealismLeapVerification {
    pub feeds_verified: usize,
    pub catalogs_verified: usize,
    pub textures_verified: usize,
    pub total_records: usize,
}

/// Cryptographically verify every Realism Leap dataset listed in `brahmand-realism-leap-manifest.json`.
pub fn verify_realism_leap_manifest(data_root: &Path) -> Result<RealismLeapVerification, DataError> {
    let manifest_path = data_root.join("brahmand-realism-leap-manifest.json");
    let raw = std::fs::read_to_string(&manifest_path).map_err(|_| {
        DataError::MissingVerifiedDataset {
            id: "brahmand-realism-leap-manifest.json".into(),
            path: manifest_path.display().to_string(),
        }
    })?;
    let manifest: RealismLeapManifest =
        serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
            context: "brahmand-realism-leap-manifest.json".into(),
            detail: e.to_string(),
        })?;

    let mut total_records = 0usize;
    let check_section = |section: &BTreeMap<String, RealismLeapEntry>,
                         total: &mut usize|
     -> Result<usize, DataError> {
        for (rel, entry) in section {
            let p = data_root.join(rel);
            if !p.exists() {
                return Err(DataError::MissingVerifiedDataset {
                    id: rel.clone(),
                    path: p.display().to_string(),
                });
            }
            let actual = sha256_file_hex(&p)?;
            if actual != entry.sha256 {
                return Err(DataError::ChecksumMismatch {
                    id: rel.clone(),
                    path: p.display().to_string(),
                    expected: entry.sha256.clone(),
                    actual,
                });
            }
            *total += entry.records;
        }
        Ok(section.len())
    };

    let feeds_verified = check_section(&manifest.feeds, &mut total_records)?;
    let catalogs_verified = check_section(&manifest.catalogs, &mut total_records)?;
    let textures_verified = check_section(&manifest.textures, &mut total_records)?;

    Ok(RealismLeapVerification {
        feeds_verified,
        catalogs_verified,
        textures_verified,
        total_records,
    })
}
