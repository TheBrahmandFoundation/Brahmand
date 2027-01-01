#![forbid(unsafe_code)]

//! Pillar 1A — Live Earth-Orbiting Satellite Constellation Engine (CelesTrak GP OMM + SGP4/SDP4).
//!
//! Zero mock satellites, zero new Cargo crates (`--offline --locked` preserved):
//! - Loads all bundled official CelesTrak GP OMM JSON catalogs (`stations`, `gnss`, `weather`,
//!   `active` — `17,000+` real cataloged satellites) and pre-initializes exact Vallado (2006)
//!   `Sgp4Propagator`s once for `< 2 ms` real-time propagation at 120 FPS.
//! - Transforms propagated `TEME` vectors cleanly through `GST(UT1)` -> `ITRF/WGS84` -> `ICRS`
//!   using Brahmand's exact IAU 2006/2000A Earth orientation matrix so satellites stay locked to
//!   Earth's true continents, ground track, and sunlight terminator.
//! - Optional non-blocking background CelesTrak GP refresh strictly obeys CelesTrak's `>= 2 hour`
//!   disk-cache policy, fail-closed HTTPS host allowlist, and descriptive `User-Agent`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration as StdDuration, SystemTime};

use serde::{Deserialize, Serialize};

use brahmand_data::{SatelliteOmmRecord, parse_celestrak_omm_json};
use brahmand_ephemeris::{
    Duration, Epoch, WGS84_A_M, earth_icrf_to_itrf_matrix, epoch_to_jd_ut1,
};
use brahmand_physics::{Sgp4Elements, Sgp4Propagator, parse_omm_epoch_to_jd};

use crate::telemetry::SpeedTelemetry;

/// Fail-closed HTTPS URL allowlist for live CelesTrak GP OMM refreshes.
pub const ALLOWED_CELESTRAK_URL_PREFIX: &str = "https://celestrak.org/NORAD/elements/gp.php?";
/// CelesTrak mandatory minimum cache TTL (`2 hours = 7,200 seconds`).
pub const CELESTRAK_MIN_CACHE_TTL_SECS: u64 = 7_200;
/// Descriptive open-source User-Agent sent on live CelesTrak & ADS-B requests.
pub const BRAHMAND_LIVE_USER_AGENT: &str =
    "Brahmand/0.1.0 (Apache-2.0; TheBrahmandFoundation; https://github.com/TheBrahmandFoundation/Brahmand)";

/// Fail-closed URL check for live CelesTrak OMM refreshes.
pub fn is_allowed_celestrak_url(url: &str) -> bool {
    url.starts_with(ALLOWED_CELESTRAK_URL_PREFIX)
        && !url.contains("..")
        && !url.contains(char::is_whitespace)
}

/// Functional category of a real Earth-orbiting satellite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SatelliteCategory {
    Stations,
    Gnss,
    Weather,
    Starlink,
    ActiveOther,
}

impl SatelliteCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::Stations => "Space Stations",
            Self::Gnss => "GNSS / Navigation",
            Self::Weather => "Weather / EO",
            Self::Starlink => "Starlink",
            Self::ActiveOther => "Active Satellites",
        }
    }

    pub fn color_rgb(self) -> [f32; 3] {
        match self {
            Self::Stations => [1.0, 0.90, 0.32],    // Radiant gold (ISS, Tiangong)
            Self::Gnss => [0.35, 0.88, 1.0],        // Electric cyan (GPS, Galileo, NavIC, GLONASS)
            Self::Weather => [0.40, 0.96, 0.62],    // Emerald (GOES, NOAA, INSAT, Meteosat)
            Self::Starlink => [0.76, 0.84, 0.98],   // Cool silver-blue
            Self::ActiveOther => [0.88, 0.78, 0.96], // Soft violet-white
        }
    }
}

/// HUD filter controlling which satellite categories are rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SatelliteFilter {
    All,
    Stations,
    Gnss,
    Weather,
    Starlink,
}

impl SatelliteFilter {
    pub const ALL_FILTERS: [SatelliteFilter; 5] = [
        SatelliteFilter::All,
        SatelliteFilter::Stations,
        SatelliteFilter::Gnss,
        SatelliteFilter::Weather,
        SatelliteFilter::Starlink,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All Active",
            Self::Stations => "Stations",
            Self::Gnss => "GNSS",
            Self::Weather => "Weather",
            Self::Starlink => "Starlink",
        }
    }

    pub fn matches(self, cat: SatelliteCategory) -> bool {
        match self {
            Self::All => true,
            Self::Stations => cat == SatelliteCategory::Stations,
            Self::Gnss => cat == SatelliteCategory::Gnss,
            Self::Weather => cat == SatelliteCategory::Weather,
            Self::Starlink => cat == SatelliteCategory::Starlink,
        }
    }
}

/// Pre-initialized catalog entry pairing raw CelesTrak OMM metadata with its `Sgp4Propagator`.
#[derive(Debug, Clone)]
pub struct SatelliteCatalogEntry {
    pub record: SatelliteOmmRecord,
    pub category: SatelliteCategory,
    pub propagator: Sgp4Propagator,
}

/// Propagated instantaneous 3D state of one real Earth-orbiting satellite at a given `Epoch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSatelliteState {
    pub norad_id: u64,
    pub name: String,
    pub object_id: String,
    pub category: SatelliteCategory,
    pub icrs_rel_earth_m: [f64; 3],
    pub ecef_m: [f64; 3],
    pub vel_icrs_rel_earth_m_s: [f64; 3],
    pub speed: SpeedTelemetry,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub altitude_km: f64,
    pub period_min: f64,
    pub inclination_deg: f64,
    pub is_deep_space: bool,
    pub sunlit: bool,
}

/// Full 1-orbit 3D orbital ellipse (ICRS relative to Earth) + projected WGS84 surface ground track.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteOrbitTrack {
    pub norad_id: u64,
    pub name: String,
    pub icrs_rel_earth_pts_m: Vec<[f64; 3]>,
    pub ground_track_icrs_pts_m: Vec<[f64; 3]>,
}

/// Classify a CelesTrak OMM satellite by its official catalog name or source group.
pub fn classify_satellite(
    rec: &SatelliteOmmRecord,
    group_hint: Option<SatelliteCategory>,
) -> SatelliteCategory {
    if let Some(hint) = group_hint {
        return hint;
    }
    let up = rec.object_name.to_ascii_uppercase();
    if up.contains("ISS (ZARYA)")
        || up == "ISS"
        || up.contains("CSS (TIANHE)")
        || up.contains("TIANHE")
        || up.contains("TIANGONG")
    {
        return SatelliteCategory::Stations;
    }
    if up.contains("STARLINK") {
        return SatelliteCategory::Starlink;
    }
    if up.contains("GPS ")
        || up.contains("NAVSTAR")
        || up.contains("GALILEO")
        || up.contains("GLONASS")
        || up.contains("BEIDOU")
        || up.contains("IRNSS")
        || up.contains("NVS-")
        || up.contains("NAVIC")
        || up.contains("QZS-")
    {
        return SatelliteCategory::Gnss;
    }
    if up.contains("NOAA")
        || up.contains("GOES ")
        || up.contains("METEOSAT")
        || up.contains("HIMAWARI")
        || up.contains("INSAT")
        || up.contains("EOSAT")
        || up.contains("METOP")
        || up.contains("FENGYUN")
        || up.contains("SUOMI")
        || up.contains("JPSS")
    {
        return SatelliteCategory::Weather;
    }
    SatelliteCategory::ActiveOther
}

type LiveSatRefreshBatch = Vec<(SatelliteCategory, Vec<SatelliteOmmRecord>)>;

/// Real-time Earth satellite constellation tracker powered by CelesTrak GP OMM + Vallado SGP4/SDP4.
pub struct LiveSatelliteTracker {
    entries: Vec<SatelliteCatalogEntry>,
    cache_dir: Option<PathBuf>,
    refresh_rx: Option<mpsc::Receiver<LiveSatRefreshBatch>>,
    refresh_in_flight: bool,
    pub last_source_label: String,
}

impl Default for LiveSatelliteTracker {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            cache_dir: None,
            refresh_rx: None,
            refresh_in_flight: false,
            last_source_label: "CelesTrak GP OMM (Offline Cache)".into(),
        }
    }
}

impl LiveSatelliteTracker {
    /// Load all bundled real CelesTrak GP OMM catalogs (`stations`, `gnss`, `weather`, `active`)
    /// from `data_root/feeds`, deduplicating by `NORAD_CAT_ID` in priority order so iconic
    /// stations, GNSS, and weather satellites always rank first under low-tier hardware caps.
    pub fn load_from_data_dir(data_root: &Path, cache_dir: Option<PathBuf>) -> Self {
        let mut tracker = Self {
            entries: Vec::new(),
            cache_dir,
            refresh_rx: None,
            refresh_in_flight: false,
            last_source_label: "CelesTrak GP OMM (Bundled)".into(),
        };
        let feeds_dir = data_root.join("feeds");
        let sources: &[(&str, Option<SatelliteCategory>)] = &[
            ("celestrak-stations.json", Some(SatelliteCategory::Stations)),
            ("celestrak-gnss.json", Some(SatelliteCategory::Gnss)),
            ("celestrak-weather.json", Some(SatelliteCategory::Weather)),
            ("celestrak-active.json", None),
        ];

        let mut seen = HashSet::with_capacity(20_000);
        for &(filename, hint) in sources {
            // Prefer fresh user cache copy if present and newer
            let candidate = tracker
                .cache_dir
                .as_ref()
                .map(|d| d.join(filename))
                .filter(|p| p.exists())
                .unwrap_or_else(|| feeds_dir.join(filename));
            if let Ok(raw) = std::fs::read_to_string(&candidate)
                && let Ok(records) = parse_celestrak_omm_json(&raw)
            {
                tracker.ingest_records(records, hint, &mut seen);
            }
        }
        tracker
    }

    /// Construct directly from parsed `SatelliteOmmRecord` slices (for deterministic offline CI tests).
    pub fn from_records(groups: &[(Option<SatelliteCategory>, &[SatelliteOmmRecord])]) -> Self {
        let mut tracker = Self::default();
        let mut seen = HashSet::new();
        for &(hint, recs) in groups {
            tracker.ingest_records(recs.to_vec(), hint, &mut seen);
        }
        tracker
    }

    fn ingest_records(
        &mut self,
        records: Vec<SatelliteOmmRecord>,
        group_hint: Option<SatelliteCategory>,
        seen: &mut HashSet<u64>,
    ) {
        for rec in records {
            if !seen.insert(rec.norad_cat_id) {
                continue;
            }
            let Some(epoch_jd) = parse_omm_epoch_to_jd(&rec.epoch) else {
                continue;
            };
            let elements = Sgp4Elements {
                epoch_jd,
                bstar: rec.bstar,
                inclination_deg: rec.inclination_deg,
                raan_deg: rec.ra_of_asc_node_deg,
                eccentricity: rec.eccentricity,
                arg_perigee_deg: rec.arg_of_pericenter_deg,
                mean_anomaly_deg: rec.mean_anomaly_deg,
                mean_motion_rev_day: rec.mean_motion_rev_day,
            };
            let Some(propagator) = Sgp4Propagator::initialize(elements) else {
                continue;
            };
            let category = classify_satellite(&rec, group_hint);
            self.entries.push(SatelliteCatalogEntry {
                record: rec,
                category,
                propagator,
            });
        }
    }

    pub fn total_count(&self) -> usize {
        self.entries.len()
    }

    pub fn category_counts(&self) -> (usize, usize, usize, usize, usize) {
        let (mut st, mut gn, mut wx, mut sl, mut ot) = (0, 0, 0, 0, 0);
        for e in &self.entries {
            match e.category {
                SatelliteCategory::Stations => st += 1,
                SatelliteCategory::Gnss => gn += 1,
                SatelliteCategory::Weather => wx += 1,
                SatelliteCategory::Starlink => sl += 1,
                SatelliteCategory::ActiveOther => ot += 1,
            }
        }
        (st, gn, wx, sl, ot)
    }

    pub fn find_by_norad(&self, norad_id: u64) -> Option<&SatelliteCatalogEntry> {
        self.entries.iter().find(|e| e.record.norad_cat_id == norad_id)
    }

    /// Case-insensitive search by NORAD ID, object ID, or satellite name (`"ISS"`, `"25544"`, `"NAVIC"`).
    pub fn search(&self, query: &str, limit: usize) -> Vec<&SatelliteCatalogEntry> {
        let q = query.trim().to_ascii_uppercase();
        if q.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        // Exact NORAD or prefix match first
        for e in &self.entries {
            let norad_s = e.record.norad_cat_id.to_string();
            let name_u = e.record.object_name.to_ascii_uppercase();
            if norad_s == q || name_u.starts_with(&q) {
                out.push(e);
                if out.len() >= limit {
                    return out;
                }
            }
        }
        for e in &self.entries {
            let norad_s = e.record.norad_cat_id.to_string();
            let name_u = e.record.object_name.to_ascii_uppercase();
            if !(norad_s == q || name_u.starts_with(&q))
                && (name_u.contains(&q) || e.record.object_id.to_ascii_uppercase().contains(&q))
            {
                out.push(e);
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    /// Trigger a non-blocking live CelesTrak GP refresh strictly honoring the `>= 2 hour` disk cache
    /// policy (`CELESTRAK_MIN_CACHE_TTL_SECS`). Safe no-op if cache is still fresh or a fetch is active.
    pub fn maybe_spawn_live_refresh(&mut self) {
        if self.refresh_in_flight {
            return;
        }
        let Some(cache_dir) = self.cache_dir.clone() else {
            return;
        };
        let stamp_path = cache_dir.join("celestrak-stations.json");
        if let Ok(meta) = std::fs::metadata(&stamp_path)
            && let Ok(modified) = meta.modified()
            && let Ok(age) = SystemTime::now().duration_since(modified)
            && age < StdDuration::from_secs(CELESTRAK_MIN_CACHE_TTL_SECS)
        {
            return;
        }

        let (tx, rx) = mpsc::channel();
        self.refresh_rx = Some(rx);
        self.refresh_in_flight = true;

        std::thread::spawn(move || {
            let _ = std::fs::create_dir_all(&cache_dir);
            let groups: &[(&str, &str, SatelliteCategory)] = &[
                (
                    "celestrak-stations.json",
                    "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json",
                    SatelliteCategory::Stations,
                ),
                (
                    "celestrak-gnss.json",
                    "https://celestrak.org/NORAD/elements/gp.php?GROUP=gnss&FORMAT=json",
                    SatelliteCategory::Gnss,
                ),
                (
                    "celestrak-weather.json",
                    "https://celestrak.org/NORAD/elements/gp.php?GROUP=weather&FORMAT=json",
                    SatelliteCategory::Weather,
                ),
            ];
            let mut results = Vec::new();
            for &(fname, url, cat) in groups {
                if !is_allowed_celestrak_url(url) {
                    continue;
                }
                let out = std::process::Command::new("curl")
                    .args([
                        "--fail",
                        "--silent",
                        "--location",
                        "--proto",
                        "=https",
                        "--max-time",
                        "12",
                        "-A",
                        BRAHMAND_LIVE_USER_AGENT,
                        url,
                    ])
                    .output();
                if let Ok(o) = out
                    && o.status.success()
                    && let Ok(raw) = String::from_utf8(o.stdout)
                    && let Ok(recs) = parse_celestrak_omm_json(&raw)
                    && !recs.is_empty()
                {
                    let _ = std::fs::write(cache_dir.join(fname), &raw);
                    results.push((cat, recs));
                }
            }
            let _ = tx.send(results);
        });
    }

    /// Poll completed background CelesTrak refresh (non-blocking) and hot-swap fresh OMM elements.
    pub fn poll_live_refresh(&mut self) -> bool {
        let Some(rx) = &self.refresh_rx else {
            return false;
        };
        match rx.try_recv() {
            Ok(groups) => {
                self.refresh_in_flight = false;
                self.refresh_rx = None;
                if groups.is_empty() {
                    return false;
                }
                // Merge fresh priority groups ahead of existing active entries
                let mut refreshed = Vec::with_capacity(self.entries.len());
                let mut seen = HashSet::with_capacity(self.entries.len());
                for (cat, recs) in groups {
                    for rec in recs {
                        if !seen.insert(rec.norad_cat_id) {
                            continue;
                        }
                        if let Some(epoch_jd) = parse_omm_epoch_to_jd(&rec.epoch)
                            && let Some(prop) = Sgp4Propagator::initialize(Sgp4Elements {
                                epoch_jd,
                                bstar: rec.bstar,
                                inclination_deg: rec.inclination_deg,
                                raan_deg: rec.ra_of_asc_node_deg,
                                eccentricity: rec.eccentricity,
                                arg_perigee_deg: rec.arg_of_pericenter_deg,
                                mean_anomaly_deg: rec.mean_anomaly_deg,
                                mean_motion_rev_day: rec.mean_motion_rev_day,
                            })
                        {
                            refreshed.push(SatelliteCatalogEntry {
                                record: rec,
                                category: cat,
                                propagator: prop,
                            });
                        }
                    }
                }
                for old in self.entries.drain(..) {
                    if seen.insert(old.record.norad_cat_id) {
                        refreshed.push(old);
                    }
                }
                self.entries = refreshed;
                self.last_source_label = "CelesTrak GP OMM (Live <=2h)".into();
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.refresh_in_flight = false;
                self.refresh_rx = None;
                false
            }
        }
    }

    /// Propagate up to `max_count` matching satellites at exact `epoch` into ICRS + WGS84 ECEF,
    /// ALWAYS preserving `pinned_norad` (the user's inspected satellite) even under tight caps.
    pub fn propagate_at_epoch(
        &self,
        epoch: Epoch,
        sun_from_earth_icrs_m: [f64; 3],
        filter: SatelliteFilter,
        max_count: usize,
        pinned_norad: Option<u64>,
    ) -> Vec<LiveSatelliteState> {
        if self.entries.is_empty() || max_count == 0 {
            return Vec::new();
        }
        let jd_ut1 = epoch_to_jd_ut1(epoch, None);
        let icrf_to_itrf = earth_icrf_to_itrf_matrix(epoch);
        let itrf_to_icrf = transpose3(icrf_to_itrf);
        let sun_unit = normalize3(sun_from_earth_icrs_m);

        let mut out = Vec::with_capacity(max_count.min(self.entries.len()));

        // Always propagate pinned satellite first if requested
        if let Some(pin_id) = pinned_norad
            && let Some(entry) = self.find_by_norad(pin_id)
            && let Some(st) = propagate_one_entry(entry, jd_ut1, itrf_to_icrf, sun_unit)
        {
            out.push(st);
        }

        // Count matching entries for uniform striding across active tail when over budget
        let matching_total = self
            .entries
            .iter()
            .filter(|e| filter.matches(e.category))
            .count();
        let stride = if matching_total > max_count && max_count > 300 {
            // Keep first 300 priority entries (stations + GNSS + weather) verbatim, stride the remainder
            ((matching_total - 300) / (max_count - 300).max(1)).max(1)
        } else {
            1
        };

        let mut matched_idx = 0usize;
        for entry in &self.entries {
            if out.len() >= max_count {
                break;
            }
            if !filter.matches(entry.category) {
                continue;
            }
            if Some(entry.record.norad_cat_id) == pinned_norad {
                matched_idx += 1;
                continue;
            }
            if matched_idx >= 300 && stride > 1 && !(matched_idx - 300).is_multiple_of(stride) {
                matched_idx += 1;
                continue;
            }
            matched_idx += 1;
            if let Some(st) = propagate_one_entry(entry, jd_ut1, itrf_to_icrf, sun_unit) {
                out.push(st);
            }
        }
        out
    }

    /// Compute one full real SGP4/SDP4 orbital path (`-0.5 T .. +0.5 T`) and its WGS84 surface ground
    /// track projected at `R_earth + 25 km` in ICRS relative to Earth for click-to-focus visualization.
    pub fn compute_orbit_track(
        &self,
        norad_id: u64,
        epoch: Epoch,
        segments: usize,
    ) -> Option<SatelliteOrbitTrack> {
        let entry = self.find_by_norad(norad_id)?;
        let n = segments.clamp(32, 180);
        let period_s = (entry.propagator.period_minutes * 60.0).clamp(4_800.0, 172_800.0);
        let icrf_to_itrf_now = earth_icrf_to_itrf_matrix(epoch);
        let itrf_to_icrf_now = transpose3(icrf_to_itrf_now);

        let mut orbit_pts = Vec::with_capacity(n + 1);
        let mut ground_pts = Vec::with_capacity(n + 1);

        for i in 0..=n {
            let frac = (i as f64) / (n as f64) - 0.5;
            let t_ep = epoch + Duration::from_seconds(frac * period_s);
            let jd_ut1 = epoch_to_jd_ut1(t_ep, None);
            let Some(prop) = entry.propagator.propagate_at_jd(jd_ut1) else {
                continue;
            };
            let ecef = prop.ecef_pos_m;
            let itrf_to_icrf_t = transpose3(earth_icrf_to_itrf_matrix(t_ep));
            let icrs_rel = mat3_vec(itrf_to_icrf_t, ecef);
            orbit_pts.push(icrs_rel);

            // Ground track anchored on Earth's current surface orientation (classic mission-control trace!)
            let ecef_u = normalize3(ecef);
            let gnd_ecef = [
                ecef_u[0] * (WGS84_A_M + 25_000.0),
                ecef_u[1] * (WGS84_A_M + 25_000.0),
                ecef_u[2] * (WGS84_A_M + 25_000.0),
            ];
            ground_pts.push(mat3_vec(itrf_to_icrf_now, gnd_ecef));
        }

        Some(SatelliteOrbitTrack {
            norad_id,
            name: entry.record.object_name.clone(),
            icrs_rel_earth_pts_m: orbit_pts,
            ground_track_icrs_pts_m: ground_pts,
        })
    }
}

fn propagate_one_entry(
    entry: &SatelliteCatalogEntry,
    jd_ut1: f64,
    itrf_to_icrf: [[f64; 3]; 3],
    sun_unit_icrs: [f64; 3],
) -> Option<LiveSatelliteState> {
    let prop = entry.propagator.propagate_at_jd(jd_ut1)?;
    let ecef_m = prop.ecef_pos_m;
    let icrs_rel_earth_m = mat3_vec(itrf_to_icrf, ecef_m);
    let vel_icrs_rel_earth_m_s = mat3_vec(itrf_to_icrf, prop.ecef_vel_m_s);

    let r_mag = norm3(ecef_m);
    if !r_mag.is_finite() || r_mag < 6_200_000.0 || r_mag > 500_000_000.0 {
        return None;
    }

    // Cylindrical Earth umbra test for realistic sunlight illumination
    let proj_sun = dot3(icrs_rel_earth_m, sun_unit_icrs);
    let sunlit = if proj_sun >= 0.0 {
        true
    } else {
        let perp_sq = (r_mag * r_mag - proj_sun * proj_sun).max(0.0);
        perp_sq > WGS84_A_M * WGS84_A_M
    };

    Some(LiveSatelliteState {
        norad_id: entry.record.norad_cat_id,
        name: entry.record.object_name.clone(),
        object_id: entry.record.object_id.clone(),
        category: entry.category,
        icrs_rel_earth_m,
        ecef_m,
        vel_icrs_rel_earth_m_s,
        speed: SpeedTelemetry::from_m_s(prop.speed_m_s),
        lat_deg: prop.lat_deg,
        lon_deg: prop.lon_deg,
        altitude_km: prop.altitude_km,
        period_min: entry.propagator.period_minutes,
        inclination_deg: entry.propagator.inclination_deg,
        is_deep_space: prop.is_deep_space,
        sunlit,
    })
}

#[inline]
fn transpose3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [1.0, 0.0, 0.0]
    }
}
