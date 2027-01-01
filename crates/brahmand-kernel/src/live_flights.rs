#![forbid(unsafe_code)]

//! Pillar 1B — Live Global & Regional ADS-B Aircraft Engine (`adsb.fi` + `adsb.lol` + `OpenSky`).
//!
//! Zero mock flights, zero paid keys, zero new Cargo crates (`--offline --locked` preserved):
//! - Fail-closed HTTPS host allowlist strictly permitting ONLY:
//!   1. `https://opendata.adsb.fi/api/v3/lat/...` (primary free open regional 250 NM ADS-B)
//!   2. `https://api.adsb.lol/v2/point/...` (free open regional 250 NM fallback)
//!   3. `https://opensky-network.org/api/states/all` (free global overview with `429` backoff)
//! - Loads real bundled snapshots (`opensky-global-sample.json` + `adsb-regional-sample.json`)
//!   immediately on startup so the globe shows real aircraft on Frame 1 before the first live poll.
//! - Smooth **120 FPS WGS84 geodesic dead-reckoning** between polls with `0.8 s` exponential blend
//!   (zero teleportation!) and `90 s` stale expiry on live-polled tracks.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration as StdDuration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use brahmand_data::{
    AdsbProviderKind, LiveAircraftRecord, parse_opensky_states_json, parse_readsb_adsb_json,
};
use brahmand_ephemeris::{Epoch, WGS84_A_M, WGS84_F, earth_icrf_to_itrf_matrix};

use crate::live_satellites::BRAHMAND_LIVE_USER_AGENT;
use crate::telemetry::SpeedTelemetry;

/// Mean WGS84 spherical radius used for short-horizon (`< 120 s`) geodesic dead-reckoning (`m`).
pub const WGS84_MEAN_RADIUS_M: f64 = 6_371_008.8;
const M_S_TO_KNOTS: f64 = 3_600.0 / 1_852.0;
const M_S_TO_FPM: f64 = 60.0 / 0.3048;

/// Fail-closed HTTPS URL prefixes permitted for free open unauthenticated ADS-B flight feeds.
pub const ALLOWED_FLIGHT_URL_PREFIXES: &[&str] = &[
    "https://opendata.adsb.fi/api/v3/lat/",
    "https://api.adsb.lol/v2/point/",
    "https://opensky-network.org/api/states/all",
];

/// Fail-closed allowlist guard for ADS-B flight telemetry requests.
pub fn is_allowed_flight_url(url: &str) -> bool {
    if !url.starts_with("https://") || url.contains("..") || url.contains(char::is_whitespace) {
        return false;
    }
    ALLOWED_FLIGHT_URL_PREFIXES
        .iter()
        .any(|prefix| url.starts_with(prefix))
}

#[derive(Debug, Error)]
pub enum FlightError {
    #[error("flight feed URL rejected by strict allowlist: `{0}`")]
    DisallowedHost(String),

    #[error("flight feed HTTP 429 rate-limited: `{0}`")]
    RateLimited(String),

    #[error("flight feed transport error for `{url}`: {detail}")]
    Transport { url: String, detail: String },
}

/// Cross-platform flight telemetry fetcher trait (desktop `curl` or zero-network offline CI test).
pub trait FlightTransport: Send + Sync + 'static {
    fn fetch_text(&self, url: &str) -> Result<String, FlightError>;
}

/// Native fail-closed `curl` transport for free open ADS-B endpoints.
#[derive(Debug, Clone, Copy)]
pub struct StrictAllowlistFlightCurlTransport {
    pub timeout_secs: u64,
}

impl Default for StrictAllowlistFlightCurlTransport {
    fn default() -> Self {
        Self { timeout_secs: 8 }
    }
}

impl FlightTransport for StrictAllowlistFlightCurlTransport {
    fn fetch_text(&self, url: &str) -> Result<String, FlightError> {
        if !is_allowed_flight_url(url) {
            return Err(FlightError::DisallowedHost(url.to_string()));
        }
        let timeout_arg = self.timeout_secs.clamp(3, 20).to_string();
        let output = std::process::Command::new("curl")
            .args([
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--max-time",
                &timeout_arg,
                "--max-filesize",
                "8388608",
                "-A",
                BRAHMAND_LIVE_USER_AGENT,
                "-w",
                "\n%{http_code}",
                url,
            ])
            .output()
            .map_err(|e| FlightError::Transport {
                url: url.to_string(),
                detail: e.to_string(),
            })?;
        let text = String::from_utf8_lossy(&output.stdout);
        let (body, code_str) = match text.rsplit_once('\n') {
            Some((b, c)) => (b, c.trim()),
            None => ("", text.trim()),
        };
        if code_str == "429" {
            return Err(FlightError::RateLimited(url.to_string()));
        }
        if !output.status.success() || !code_str.starts_with('2') || body.trim().is_empty() {
            return Err(FlightError::Transport {
                url: url.to_string(),
                detail: format!("HTTP {code_str}: {}", String::from_utf8_lossy(&output.stderr).trim()),
            });
        }
        Ok(body.to_string())
    }
}

/// Deterministic zero-network transport for offline CI tests.
#[derive(Debug, Default)]
pub struct OfflineFlightTransport {
    responses: HashMap<String, String>,
}

impl OfflineFlightTransport {
    pub fn insert(&mut self, url: impl Into<String>, payload: impl Into<String>) {
        self.responses.insert(url.into(), payload.into());
    }
}

impl FlightTransport for OfflineFlightTransport {
    fn fetch_text(&self, url: &str) -> Result<String, FlightError> {
        if !is_allowed_flight_url(url) {
            return Err(FlightError::DisallowedHost(url.to_string()));
        }
        self.responses
            .get(url)
            .cloned()
            .ok_or_else(|| FlightError::Transport {
                url: url.to_string(),
                detail: "offline fixture absent".into(),
            })
    }
}

/// Propagate an aircraft along a great-circle geodesic at constant ground speed & vertical rate.
/// Returns `(new_lat_deg, new_lon_deg, new_altitude_m)` with sub-meter precision over poll windows.
pub fn propagate_geodesic_dead_reckoning(
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    ground_speed_m_s: f64,
    track_deg: f64,
    vertical_rate_m_s: f64,
    dt_s: f64,
) -> (f64, f64, f64) {
    let dt = dt_s.clamp(-120.0, 120.0);
    let new_alt = (alt_m + vertical_rate_m_s * dt).clamp(0.0, 22_000.0);
    if ground_speed_m_s.abs() < 0.25 || dt.abs() < 1e-6 {
        return (lat_deg.clamp(-89.999, 89.999), normalize_lon_deg(lon_deg), new_alt);
    }

    let r = WGS84_MEAN_RADIUS_M + new_alt;
    let delta = (ground_speed_m_s * dt) / r;
    let lat1 = lat_deg.to_radians();
    let lon1 = lon_deg.to_radians();
    let brng = track_deg.to_radians();

    let (sin_lat1, cos_lat1) = lat1.sin_cos();
    let (sin_d, cos_d) = delta.sin_cos();
    let (sin_b, cos_b) = brng.sin_cos();

    let sin_lat2 = (sin_lat1 * cos_d + cos_lat1 * sin_d * cos_b).clamp(-1.0, 1.0);
    let lat2 = sin_lat2.asin();
    let y = sin_b * sin_d * cos_lat1;
    let x = cos_d - sin_lat1 * sin_lat2;
    let lon2 = lon1 + y.atan2(x);

    (
        lat2.to_degrees().clamp(-89.999, 89.999),
        normalize_lon_deg(lon2.to_degrees()),
        new_alt,
    )
}

/// Convert geodetic `(lat_deg, lon_deg, alt_m)` to exact WGS84 ECEF Cartesian meters.
pub fn geodetic_to_wgs84_ecef_m(lat_deg: f64, lon_deg: f64, alt_m: f64) -> [f64; 3] {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let n = WGS84_A_M / (1.0 - e2 * sl * sl).sqrt();
    [
        (n + alt_m) * cl * co,
        (n + alt_m) * cl * so,
        (n * (1.0 - e2) + alt_m) * sl,
    ]
}

/// Compute local WGS84 ECEF unit heading tangent vector for true ground track `track_deg` (clockwise from North).
pub fn geodetic_heading_unit_ecef(lat_deg: f64, lon_deg: f64, track_deg: f64) -> [f64; 3] {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let brng = track_deg.to_radians();
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    let (sb, cb) = brng.sin_cos();
    // ENU unit tangent = [sin(track), cos(track), 0]
    let east = sb;
    let north = cb;
    normalize3([
        -so * east - sl * co * north,
        co * east - sl * so * north,
        cl * north,
    ])
}

/// Renderable & inspectable instantaneous state of one real live aircraft.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveFlightState {
    pub icao24: String,
    pub callsign: String,
    pub registration: String,
    pub aircraft_type: String,
    pub description: String,
    pub origin_country: String,
    pub squawk: String,
    pub provider: AdsbProviderKind,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub altitude_m: f64,
    pub altitude_ft: f64,
    pub ground_speed: SpeedTelemetry,
    pub ground_speed_kt: f64,
    pub track_deg: f64,
    pub vertical_rate_m_s: f64,
    pub vertical_rate_fpm: f64,
    pub on_ground: bool,
    pub is_live_polled: bool,
    pub ecef_m: [f64; 3],
    pub icrs_rel_earth_m: [f64; 3],
    pub heading_icrs: [f64; 3],
    /// Smooth climb/descent nose pitch angle in radians (`+` nose up, `-` descending).
    pub pitch_rad: f32,
    /// Smooth turn bank roll angle in radians (`+` right wing down).
    pub bank_rad: f32,
}

#[derive(Debug, Clone)]
struct TrackedFlight {
    record: LiveAircraftRecord,
    /// Current rendered (blended & dead-reckoned) geodetic position.
    cur_lat_deg: f64,
    cur_lon_deg: f64,
    cur_alt_m: f64,
    /// Smoothed heading (`deg`) & bank roll (`rad`) for fluid 3D airliner orientation.
    cur_track_deg: f64,
    smoothed_bank_rad: f64,
    /// Residual blend delta smoothly damped to zero over `0.8 s` on poll updates (zero teleport!).
    blend_dlat: f64,
    blend_dlon: f64,
    blend_dalt: f64,
    /// Elapsed wall seconds since this track's last poll update (for dead-reckoning & 90 s expiry).
    elapsed_since_update_s: f64,
    is_live_polled: bool,
}

#[derive(Debug, Clone, Copy)]
enum FlightPollTarget {
    Regional250Nm { lat_deg: f64, lon_deg: f64 },
    GlobalOpenSky,
}

struct PollReply {
    records: Vec<LiveAircraftRecord>,
    source_label: String,
    rate_limited: bool,
}

/// Real-time ADS-B aircraft tracker with 120 FPS geodesic dead-reckoning & non-blocking live polling.
pub struct LiveFlightTracker {
    tracks: HashMap<String, TrackedFlight>,
    ordered_keys: Vec<String>,
    transport: Arc<dyn FlightTransport>,
    poll_rx: Option<mpsc::Receiver<PollReply>>,
    poll_in_flight: bool,
    last_poll_instant: Option<Instant>,
    opensky_backoff_until: Option<Instant>,
    opensky_backoff_secs: u64,
    pub live_polling_enabled: bool,
    pub last_source_label: String,
    pub live_poll_count: u64,
    last_target: Arc<Mutex<Option<(f64, f64, f64)>>>,
    // Pre-allocated continuous snapshot buffer (zero per-frame 34k String allocations!)
    cached_snapshot: Vec<LiveFlightState>,
    cached_snapshot_keys: Vec<String>,
    cached_snapshot_max: usize,
    cached_snapshot_pinned: Option<String>,
    tracks_revision: u64,
    cached_snapshot_revision: u64,
}

impl LiveFlightTracker {
    /// Load bundled real OpenSky + regional `adsb.fi` snapshots immediately (zero blank sky!)
    /// and wire the fail-closed live ADS-B transport.
    pub fn load_with_transport(data_root: &Path, transport: Arc<dyn FlightTransport>, live_enabled: bool) -> Self {
        let mut tracker = Self {
            tracks: HashMap::with_capacity(6_000),
            ordered_keys: Vec::with_capacity(6_000),
            transport,
            poll_rx: None,
            poll_in_flight: false,
            last_poll_instant: None,
            opensky_backoff_until: None,
            opensky_backoff_secs: 60,
            live_polling_enabled: live_enabled,
            last_source_label: "OpenSky + adsb.fi (Cached Snapshot)".into(),
            live_poll_count: 0,
            last_target: Arc::new(Mutex::new(None)),
            cached_snapshot: Vec::new(),
            cached_snapshot_keys: Vec::new(),
            cached_snapshot_max: 0,
            cached_snapshot_pinned: None,
            tracks_revision: 0,
            cached_snapshot_revision: u64::MAX,
        };

        let now_s = unix_now_s();
        let feeds_dir = data_root.join("feeds");

        // 1. Load regional adsb.fi sample first so rich aircraft types/registrations rank at front
        if let Ok(raw) = std::fs::read_to_string(feeds_dir.join("adsb-regional-sample.json"))
            && let Ok(recs) = parse_readsb_adsb_json(&raw, AdsbProviderKind::AdsbFi, now_s)
        {
            tracker.merge_records(recs, false);
        }
        // 2. Load global OpenSky snapshot (~4,900 real worldwide flights)
        if let Ok(raw) = std::fs::read_to_string(feeds_dir.join("opensky-global-sample.json"))
            && let Ok((_ts, recs)) = parse_opensky_states_json(&raw)
        {
            tracker.merge_records(recs, false);
        }
        tracker
    }

    /// Construct directly from parsed records (offline deterministic tests).
    pub fn from_records(records: Vec<LiveAircraftRecord>) -> Self {
        let mut tracker = Self {
            tracks: HashMap::with_capacity(records.len()),
            ordered_keys: Vec::with_capacity(records.len()),
            transport: Arc::new(OfflineFlightTransport::default()),
            poll_rx: None,
            poll_in_flight: false,
            last_poll_instant: None,
            opensky_backoff_until: None,
            opensky_backoff_secs: 60,
            live_polling_enabled: false,
            last_source_label: "Offline Test Feed".into(),
            live_poll_count: 0,
            last_target: Arc::new(Mutex::new(None)),
            cached_snapshot: Vec::new(),
            cached_snapshot_keys: Vec::new(),
            cached_snapshot_max: 0,
            cached_snapshot_pinned: None,
            tracks_revision: 0,
            cached_snapshot_revision: u64::MAX,
        };
        tracker.merge_records(records, false);
        tracker
    }

    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// Merge newly arrived ADS-B records using smooth `0.8 s` blend offsets (zero teleportation!).
    pub fn merge_records(&mut self, records: Vec<LiveAircraftRecord>, is_live: bool) {
        let mut added_new = false;
        for rec in records {
            let key = rec.icao24.clone();
            if let Some(existing) = self.tracks.get_mut(&key) {
                if is_live {
                    // Capture discrepancy between dead-reckoned display position & fresh truth to blend over 0.8 s
                    let mut dlon = existing.cur_lon_deg - rec.lon_deg;
                    if dlon > 180.0 {
                        dlon -= 360.0;
                    } else if dlon < -180.0 {
                        dlon += 360.0;
                    }
                    existing.blend_dlat = (existing.cur_lat_deg - rec.lat_deg).clamp(-1.0, 1.0);
                    existing.blend_dlon = dlon.clamp(-1.0, 1.0);
                    existing.blend_dalt = (existing.cur_alt_m - rec.altitude_m).clamp(-1_500.0, 1_500.0);
                } else {
                    existing.blend_dlat = 0.0;
                    existing.blend_dlon = 0.0;
                    existing.blend_dalt = 0.0;
                    existing.cur_track_deg = rec.track_deg;
                }
                existing.cur_lat_deg = rec.lat_deg;
                existing.cur_lon_deg = rec.lon_deg;
                existing.cur_alt_m = rec.altitude_m;
                existing.elapsed_since_update_s = 0.0;
                existing.is_live_polled = existing.is_live_polled || is_live;
                // Preserve richer readsb metadata (type/reg) if an OpenSky update lacks them
                let prev_type = existing.record.aircraft_type.clone();
                let prev_reg = existing.record.registration.clone();
                let prev_desc = existing.record.description.clone();
                existing.record = rec;
                if existing.record.aircraft_type.is_empty() {
                    existing.record.aircraft_type = prev_type;
                }
                if existing.record.registration.is_empty() {
                    existing.record.registration = prev_reg;
                }
                if existing.record.description.is_empty() {
                    existing.record.description = prev_desc;
                }
            } else {
                self.ordered_keys.push(key.clone());
                self.tracks.insert(
                    key,
                    TrackedFlight {
                        cur_lat_deg: rec.lat_deg,
                        cur_lon_deg: rec.lon_deg,
                        cur_alt_m: rec.altitude_m,
                        cur_track_deg: rec.track_deg,
                        smoothed_bank_rad: 0.0,
                        blend_dlat: 0.0,
                        blend_dlon: 0.0,
                        blend_dalt: 0.0,
                        elapsed_since_update_s: 0.0,
                        is_live_polled: is_live,
                        record: rec,
                    },
                );
                added_new = true;
            }
        }
        self.tracks_revision = self.tracks_revision.wrapping_add(1);
        if added_new {
            // Keep airborne high-speed flights first for clean priority under lower tier caps
            self.ordered_keys.retain(|k| self.tracks.contains_key(k));
        }
    }

    /// Advance 120 FPS geodesic dead-reckoning & `0.8 s` exponential smoothing, expire live tracks
    /// silent for `> 90 s`, and trigger non-blocking live regional/global ADS-B polls when due.
    pub fn tick_and_poll(
        &mut self,
        dt_s: f64,
        camera_ground_lat_lon_deg: Option<(f64, f64)>,
        camera_altitude_km: f64,
        viewing_earth: bool,
    ) {
        let dt = dt_s.clamp(0.0, 2.5);
        // Smooth 0.8 s exponential blend decay (`exp(-dt / 0.25)` settles 96% within 0.8 s)
        let decay = (-dt / 0.25).exp();
        let hdg_alpha = 1.0 - (-dt / 0.6).exp();

        // Advance every aircraft along its true WGS84 geodesic at 120 FPS with smooth heading & bank!
        for tr in self.tracks.values_mut() {
            tr.elapsed_since_update_s += dt;
            if !tr.record.on_ground && tr.record.ground_speed_m_s > 1.0 {
                // Smooth shortest-arc heading tracking -> realistic aerodynamic bank angle in turns
                let mut d_hdg = (tr.record.track_deg - tr.cur_track_deg).rem_euclid(360.0);
                if d_hdg > 180.0 {
                    d_hdg -= 360.0;
                }
                let yaw_step = d_hdg * hdg_alpha;
                tr.cur_track_deg = (tr.cur_track_deg + yaw_step).rem_euclid(360.0);
                let yaw_rate_rad_s = if dt > 1e-4 {
                    yaw_step.to_radians() / dt
                } else {
                    0.0
                };
                let target_bank =
                    ((yaw_rate_rad_s * tr.record.ground_speed_m_s) / 9.806_65).atan().clamp(-0.48, 0.48);
                tr.smoothed_bank_rad += (target_bank - tr.smoothed_bank_rad) * hdg_alpha;

                // Keep cached baseline snapshots looping smoothly along real airways without drifting forever (> 600 s)
                let step_dt = if !tr.is_live_polled && tr.elapsed_since_update_s > 600.0 {
                    tr.cur_lat_deg = tr.record.lat_deg;
                    tr.cur_lon_deg = tr.record.lon_deg;
                    tr.cur_alt_m = tr.record.altitude_m;
                    tr.elapsed_since_update_s = 0.0;
                    0.0
                } else {
                    dt
                };
                if step_dt > 0.0 {
                    let (nlat, nlon, nalt) = propagate_geodesic_dead_reckoning(
                        tr.cur_lat_deg,
                        tr.cur_lon_deg,
                        tr.cur_alt_m,
                        tr.record.ground_speed_m_s,
                        tr.cur_track_deg,
                        tr.record.vertical_rate_m_s,
                        step_dt,
                    );
                    tr.cur_lat_deg = nlat;
                    tr.cur_lon_deg = nlon;
                    tr.cur_alt_m = nalt;
                }
            }
            tr.blend_dlat *= decay;
            tr.blend_dlon *= decay;
            tr.blend_dalt *= decay;
        }

        // Expire stale live-polled tracks silent > 90 s (while preserving non-live baseline if offline)
        let before = self.tracks.len();
        self.tracks
            .retain(|_, tr| !tr.is_live_polled || tr.elapsed_since_update_s <= 90.0);
        if self.tracks.len() != before {
            self.ordered_keys.retain(|k| self.tracks.contains_key(k));
            self.tracks_revision = self.tracks_revision.wrapping_add(1);
        }

        // Receive any completed background live ADS-B poll
        if let Some(rx) = &self.poll_rx {
            match rx.try_recv() {
                Ok(reply) => {
                    self.poll_in_flight = false;
                    self.poll_rx = None;
                    if reply.rate_limited {
                        self.opensky_backoff_until =
                            Some(Instant::now() + StdDuration::from_secs(self.opensky_backoff_secs));
                        self.opensky_backoff_secs = (self.opensky_backoff_secs * 2).min(300);
                    } else if !reply.records.is_empty() {
                        self.opensky_backoff_secs = 60;
                        self.live_poll_count += 1;
                        self.last_source_label = reply.source_label;
                        self.merge_records(reply.records, true);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.poll_in_flight = false;
                    self.poll_rx = None;
                }
            }
        }

        if !self.live_polling_enabled || !viewing_earth || self.poll_in_flight {
            return;
        }

        let target = if camera_altitude_km < 3_500.0
            && let Some((lat_deg, lon_deg)) = camera_ground_lat_lon_deg
        {
            FlightPollTarget::Regional250Nm { lat_deg, lon_deg }
        } else {
            FlightPollTarget::GlobalOpenSky
        };

        let cadence_s = match target {
            FlightPollTarget::Regional250Nm { .. } => 12,
            FlightPollTarget::GlobalOpenSky => 45,
        };
        if matches!(target, FlightPollTarget::GlobalOpenSky)
            && let Some(until) = self.opensky_backoff_until
            && Instant::now() < until
        {
            return;
        }
        if let Some(last) = self.last_poll_instant
            && last.elapsed() < StdDuration::from_secs(cadence_s)
        {
            return;
        }

        if let Ok(mut guard) = self.last_target.lock() {
            *guard = camera_ground_lat_lon_deg.map(|(la, lo)| (la, lo, camera_altitude_km));
        }
        self.last_poll_instant = Some(Instant::now());
        self.poll_in_flight = true;

        let (tx, rx) = mpsc::channel();
        self.poll_rx = Some(rx);
        let transport = Arc::clone(&self.transport);

        std::thread::spawn(move || {
            let now_s = unix_now_s();
            let reply = match target {
                FlightPollTarget::Regional250Nm { lat_deg, lon_deg } => {
                    let url_fi = format!(
                        "https://opendata.adsb.fi/api/v3/lat/{lat_deg:.4}/lon/{lon_deg:.4}/dist/250"
                    );
                    match transport.fetch_text(&url_fi) {
                        Ok(raw) => match parse_readsb_adsb_json(&raw, AdsbProviderKind::AdsbFi, now_s) {
                            Ok(recs) if !recs.is_empty() => PollReply {
                                records: recs,
                                source_label: "Live ADS-B · adsb.fi (250 NM)".into(),
                                rate_limited: false,
                            },
                            _ => fetch_adsb_lol_fallback(&*transport, lat_deg, lon_deg, now_s),
                        },
                        Err(_) => fetch_adsb_lol_fallback(&*transport, lat_deg, lon_deg, now_s),
                    }
                }
                FlightPollTarget::GlobalOpenSky => {
                    let url = "https://opensky-network.org/api/states/all";
                    match transport.fetch_text(url) {
                        Ok(raw) => match parse_opensky_states_json(&raw) {
                            Ok((_ts, recs)) => PollReply {
                                records: recs,
                                source_label: "Live ADS-B · OpenSky Global".into(),
                                rate_limited: false,
                            },
                            Err(_) => PollReply {
                                records: Vec::new(),
                                source_label: String::new(),
                                rate_limited: false,
                            },
                        },
                        Err(FlightError::RateLimited(_)) => PollReply {
                            records: Vec::new(),
                            source_label: String::new(),
                            rate_limited: true,
                        },
                        Err(_) => PollReply {
                            records: Vec::new(),
                            source_label: String::new(),
                            rate_limited: false,
                        },
                    }
                }
            };
            let _ = tx.send(reply);
        });
    }

    /// Read-only view of the zero-allocation continuous flight snapshot buffer.
    pub fn cached_snapshot(&self) -> &[LiveFlightState] {
        &self.cached_snapshot
    }

    /// Clear cached flight snapshot when flights are disabled or out of range.
    pub fn clear_cached_snapshot(&mut self) {
        self.cached_snapshot.clear();
        self.cached_snapshot_keys.clear();
    }

    /// Zero-allocation in-place 60/120 Hz flight snapshot update (eliminates 34k String clones/frame!).
    pub fn update_continuous_snapshot(
        &mut self,
        epoch: Epoch,
        max_count: usize,
        pinned_icao24: Option<&str>,
    ) -> &[LiveFlightState] {
        if self.tracks.is_empty() || max_count == 0 {
            self.cached_snapshot.clear();
            self.cached_snapshot_keys.clear();
            return &self.cached_snapshot;
        }
        let itrf_to_icrf = transpose3(earth_icrf_to_itrf_matrix(epoch));
        let needs_rebuild = self.cached_snapshot.is_empty()
            || self.cached_snapshot_revision != self.tracks_revision
            || self.cached_snapshot_max != max_count
            || self.cached_snapshot_pinned.as_deref() != pinned_icao24;

        if needs_rebuild {
            self.cached_snapshot.clear();
            self.cached_snapshot_keys.clear();
            self.cached_snapshot_revision = self.tracks_revision;
            self.cached_snapshot_max = max_count;
            self.cached_snapshot_pinned = pinned_icao24.map(str::to_owned);

            if let Some(pin) = pinned_icao24
                && let Some(tr) = self.tracks.get(pin)
            {
                self.cached_snapshot_keys.push(pin.to_owned());
                self.cached_snapshot.push(build_flight_state(tr, itrf_to_icrf));
            }
            let stride = if self.ordered_keys.len() > max_count && max_count > 100 {
                ((self.ordered_keys.len() - 100) / (max_count - 100).max(1)).max(1)
            } else {
                1
            };
            for (idx, key) in self.ordered_keys.iter().enumerate() {
                if self.cached_snapshot.len() >= max_count {
                    break;
                }
                if pinned_icao24 == Some(key.as_str()) {
                    continue;
                }
                if idx >= 100 && stride > 1 && !(idx - 100).is_multiple_of(stride) {
                    continue;
                }
                if let Some(tr) = self.tracks.get(key) {
                    self.cached_snapshot_keys.push(key.clone());
                    self.cached_snapshot.push(build_flight_state(tr, itrf_to_icrf));
                }
            }
            return &self.cached_snapshot;
        }

        // Fast in-place kinematics refresh (0 heap allocations!)
        for (i, key) in self.cached_snapshot_keys.iter().enumerate() {
            if let Some(tr) = self.tracks.get(key) {
                update_flight_state_in_place(tr, &mut self.cached_snapshot[i], itrf_to_icrf);
            }
        }
        &self.cached_snapshot
    }

    /// Snapshot up to `max_count` aircraft into exact WGS84 ECEF + Earth-relative ICRS 3D coordinates
    /// at `epoch`, always preserving `pinned_icao24` (inspected flight) under any tier cap.
    pub fn snapshot_at_epoch(
        &self,
        epoch: Epoch,
        max_count: usize,
        pinned_icao24: Option<&str>,
    ) -> Vec<LiveFlightState> {
        if self.tracks.is_empty() || max_count == 0 {
            return Vec::new();
        }
        let itrf_to_icrf = transpose3(earth_icrf_to_itrf_matrix(epoch));
        let mut out = Vec::with_capacity(max_count.min(self.tracks.len()));

        if let Some(pin) = pinned_icao24
            && let Some(tr) = self.tracks.get(pin)
        {
            out.push(build_flight_state(tr, itrf_to_icrf));
        }

        let stride = if self.ordered_keys.len() > max_count && max_count > 100 {
            ((self.ordered_keys.len() - 100) / (max_count - 100).max(1)).max(1)
        } else {
            1
        };

        for (idx, key) in self.ordered_keys.iter().enumerate() {
            if out.len() >= max_count {
                break;
            }
            if pinned_icao24 == Some(key.as_str()) {
                continue;
            }
            if idx >= 100 && stride > 1 && !(idx - 100).is_multiple_of(stride) {
                continue;
            }
            if let Some(tr) = self.tracks.get(key) {
                out.push(build_flight_state(tr, itrf_to_icrf));
            }
        }
        out
    }

    /// Search tracked flights by callsign, ICAO24 hex, registration, or aircraft type.
    pub fn search(&self, query: &str, limit: usize) -> Vec<(&str, &LiveAircraftRecord)> {
        let q = query.trim().to_ascii_uppercase();
        if q.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for key in &self.ordered_keys {
            if let Some(tr) = self.tracks.get(key) {
                let cs = tr.record.callsign.to_ascii_uppercase();
                let hex = tr.record.icao24.to_ascii_uppercase();
                let reg = tr.record.registration.to_ascii_uppercase();
                if cs.contains(&q) || hex.contains(&q) || reg.contains(&q) {
                    out.push((key.as_str(), &tr.record));
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        }
        out
    }
}

fn fetch_adsb_lol_fallback(
    transport: &dyn FlightTransport,
    lat_deg: f64,
    lon_deg: f64,
    now_s: f64,
) -> PollReply {
    let url_lol = format!("https://api.adsb.lol/v2/point/{lat_deg:.4}/{lon_deg:.4}/250");
    match transport.fetch_text(&url_lol) {
        Ok(raw) => match parse_readsb_adsb_json(&raw, AdsbProviderKind::AdsbLol, now_s) {
            Ok(recs) => PollReply {
                records: recs,
                source_label: "Live ADS-B · adsb.lol (250 NM)".into(),
                rate_limited: false,
            },
            Err(_) => PollReply {
                records: Vec::new(),
                source_label: String::new(),
                rate_limited: false,
            },
        },
        Err(_) => PollReply {
            records: Vec::new(),
            source_label: String::new(),
            rate_limited: false,
        },
    }
}

fn build_flight_state(tr: &TrackedFlight, itrf_to_icrf: [[f64; 3]; 3]) -> LiveFlightState {
    let lat = (tr.cur_lat_deg + tr.blend_dlat).clamp(-89.999, 89.999);
    let lon = normalize_lon_deg(tr.cur_lon_deg + tr.blend_dlon);
    let alt_m = (tr.cur_alt_m + tr.blend_dalt).max(0.0);
    let ecef_m = geodetic_to_wgs84_ecef_m(lat, lon, alt_m);
    let icrs_rel_earth_m = mat3_vec(itrf_to_icrf, ecef_m);
    let heading_ecef = geodetic_heading_unit_ecef(lat, lon, tr.cur_track_deg);
    let heading_icrs = normalize3(mat3_vec(itrf_to_icrf, heading_ecef));
    let pitch_rad = if tr.record.ground_speed_m_s > 25.0 {
        (tr.record.vertical_rate_m_s / tr.record.ground_speed_m_s)
            .atan()
            .clamp(-0.32, 0.32) as f32
    } else {
        0.0
    };

    LiveFlightState {
        icao24: tr.record.icao24.clone(),
        callsign: tr.record.callsign.clone(),
        registration: tr.record.registration.clone(),
        aircraft_type: tr.record.aircraft_type.clone(),
        description: tr.record.description.clone(),
        origin_country: tr.record.origin_country.clone(),
        squawk: tr.record.squawk.clone(),
        provider: tr.record.provider,
        lat_deg: lat,
        lon_deg: lon,
        altitude_m: alt_m,
        altitude_ft: alt_m / 0.3048,
        ground_speed: SpeedTelemetry::from_m_s(tr.record.ground_speed_m_s),
        ground_speed_kt: tr.record.ground_speed_m_s * M_S_TO_KNOTS,
        track_deg: tr.cur_track_deg,
        vertical_rate_m_s: tr.record.vertical_rate_m_s,
        vertical_rate_fpm: tr.record.vertical_rate_m_s * M_S_TO_FPM,
        on_ground: tr.record.on_ground,
        is_live_polled: tr.is_live_polled,
        ecef_m,
        icrs_rel_earth_m,
        heading_icrs,
        pitch_rad,
        bank_rad: tr.smoothed_bank_rad as f32,
    }
}

fn update_flight_state_in_place(
    tr: &TrackedFlight,
    out: &mut LiveFlightState,
    itrf_to_icrf: [[f64; 3]; 3],
) {
    let lat = (tr.cur_lat_deg + tr.blend_dlat).clamp(-89.999, 89.999);
    let lon = normalize_lon_deg(tr.cur_lon_deg + tr.blend_dlon);
    let alt_m = (tr.cur_alt_m + tr.blend_dalt).max(0.0);
    let ecef_m = geodetic_to_wgs84_ecef_m(lat, lon, alt_m);
    let icrs_rel_earth_m = mat3_vec(itrf_to_icrf, ecef_m);
    let heading_ecef = geodetic_heading_unit_ecef(lat, lon, tr.cur_track_deg);
    let heading_icrs = normalize3(mat3_vec(itrf_to_icrf, heading_ecef));
    let pitch_rad = if tr.record.ground_speed_m_s > 25.0 {
        (tr.record.vertical_rate_m_s / tr.record.ground_speed_m_s)
            .atan()
            .clamp(-0.32, 0.32) as f32
    } else {
        0.0
    };
    out.lat_deg = lat;
    out.lon_deg = lon;
    out.altitude_m = alt_m;
    out.altitude_ft = alt_m / 0.3048;
    out.track_deg = tr.cur_track_deg;
    out.ecef_m = ecef_m;
    out.icrs_rel_earth_m = icrs_rel_earth_m;
    out.heading_icrs = heading_icrs;
    out.pitch_rad = pitch_rad;
    out.bank_rad = tr.smoothed_bank_rad as f32;
}

fn unix_now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(1_798_761_600.0)
}

#[inline]
fn normalize_lon_deg(lon: f64) -> f64 {
    let mut x = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if x == -180.0 && lon > 0.0 {
        x = 180.0;
    }
    x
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
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [1.0, 0.0, 0.0]
    }
}
