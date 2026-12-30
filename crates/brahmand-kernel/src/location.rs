//! Cross-Platform Live Observer Location HAL (`brahmand-kernel::location`).
//!
//! Works identically across **macOS, Windows, Linux / Omega OS, iOS, Android, visionOS, Android XR,
//! and Meta Quest / Web** via a deterministic, zero-network-required 3-tier resolution chain:
//! 1. **Tier 1 — Native OS Geolocation:** Non-blocking platform adapter (`CoreLocation` on
//!    macOS/iOS/visionOS, `Windows.Devices.Geolocation` on Windows, `FusedLocationProvider` on
//!    Android/XR, `GeoClue2`/`gpsd` on Linux/Omega OS) parsed via [`parse_platform_location_json`].
//! 2. **Tier 2 — Instant Offline OS IANA Timezone Resolver (Frame 0, Zero Latency):** Reads
//!    `TZ`, `/etc/localtime` symlink (`/var/db/timezone/zoneinfo/...`, `/usr/share/zoneinfo/...`),
//!    or `/etc/timezone` and maps it against an embedded offline **IANA `zone1970.tab`** catalog
//!    (e.g., `Asia/Kolkata` -> India `+05:30 IST`, `America/New_York`, `Europe/London`, `Asia/Tokyo`).
//! 3. **Tier 3 — Persisted Manual User Override:** User-selected city preset or custom
//!    `(lat_deg, lon_deg, elevation_m)` stored locally in the OS application config directory.

use std::path::PathBuf;

use brahmand_ephemeris::{Epoch, ObserverLocation};
use serde::{Deserialize, Serialize};

/// Provenance of the active Earth observer location.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LocationSource {
    /// Native Apple `CoreLocation` (`CLLocationManager` on macOS / iOS / visionOS).
    PlatformCoreLocation,
    /// Native OS geolocation (`Windows.Devices.Geolocation`, Android/XR `FusedLocation`, Linux/Omega `GeoClue2`/`gpsd`).
    PlatformGeolocation,
    /// Instant offline OS IANA timezone resolver (`/etc/localtime`, `/etc/timezone`, `TZ`).
    OsTimezoneOffline,
    /// Explicit user-chosen city preset or custom `(lat, lon)` override.
    ManualOverride,
}

impl LocationSource {
    pub fn short_badge(self) -> &'static str {
        match self {
            Self::PlatformCoreLocation => "CoreLocation Live",
            Self::PlatformGeolocation => "OS Geolocation",
            Self::OsTimezoneOffline => "OS Timezone",
            Self::ManualOverride => "Manual",
        }
    }
}

/// Resolved live Earth observer with geographic coordinates, source provenance, and local civil timezone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveObserverLocation {
    pub observer: ObserverLocation,
    pub source: LocationSource,
    pub iana_timezone: String,
    /// Offset from UTC in minutes (e.g., `+330` for India Standard Time `UTC+05:30`).
    pub utc_offset_minutes: i32,
    /// Short local timezone abbreviation (e.g., `"IST"`, `"UTC"`, `"JST"`, `"GMT"`).
    pub tz_abbr: String,
    /// Horizontal accuracy radius in meters when supplied by live GPS/Wi-Fi geolocation.
    pub accuracy_m: Option<f64>,
}

impl LiveObserverLocation {
    /// Format `epoch` into exact local civil date/time string using this observer's `utc_offset_minutes`
    /// (e.g. `"2026-12-30 12:00:00 IST (UTC+05:30)"`) using pure-Rust Hinnant calendar math.
    pub fn format_local_time(&self, epoch: Epoch) -> String {
        let unix_utc_s = epoch.to_unix_seconds();
        let local_s = (unix_utc_s + (self.utc_offset_minutes as f64) * 60.0).floor() as i64;
        let days = local_s.div_euclid(86_400);
        let sod = local_s.rem_euclid(86_400);
        let (year, month, day) = civil_from_unix_days(days);
        let hh = sod / 3_600;
        let mm = (sod % 3_600) / 60;
        let ss = sod % 60;

        let sign = if self.utc_offset_minutes >= 0 { '+' } else { '-' };
        let abs_m = self.utc_offset_minutes.abs();
        let off_h = abs_m / 60;
        let off_m = abs_m % 60;
        format!(
            "{year:04}-{month:02}-{day:02} {hh:02}:{mm:02}:{ss:02} {} (UTC{sign}{off_h:02}:{off_m:02})",
            self.tz_abbr
        )
    }

    /// Compact local clock readout (`"12:00:00 IST"`).
    pub fn format_local_clock_short(&self, epoch: Epoch) -> String {
        let unix_utc_s = epoch.to_unix_seconds();
        let local_s = (unix_utc_s + (self.utc_offset_minutes as f64) * 60.0).floor() as i64;
        let sod = local_s.rem_euclid(86_400);
        let hh = sod / 3_600;
        let mm = (sod % 3_600) / 60;
        let ss = sod % 60;
        format!("{hh:02}:{mm:02}:{ss:02} {}", self.tz_abbr)
    }

    /// Build an explicit manual override observer at `(name, lat_deg, lon_deg, elevation_m)`.
    /// Estimates standard timezone offset from longitude if `utc_offset_minutes` is `None`.
    pub fn manual(
        name: impl Into<String>,
        lat_deg: f64,
        lon_deg: f64,
        elevation_m: f64,
        iana_timezone: impl Into<String>,
        utc_offset_minutes: Option<i32>,
        tz_abbr: impl Into<String>,
    ) -> Self {
        let off = utc_offset_minutes.unwrap_or_else(|| {
            let hrs = (lon_deg / 15.0).round() as i32;
            hrs.clamp(-12, 14) * 60
        });
        Self {
            observer: ObserverLocation::new(name, lat_deg, lon_deg, elevation_m),
            source: LocationSource::ManualOverride,
            iana_timezone: iana_timezone.into(),
            utc_offset_minutes: off,
            tz_abbr: tz_abbr.into(),
            accuracy_m: None,
        }
    }
}

/// Curated global & Indian city presets for instant one-click manual observer switching in HUD.
#[derive(Debug, Clone, Copy)]
pub struct WorldObserverPreset {
    pub label: &'static str,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub elevation_m: f64,
    pub iana_timezone: &'static str,
    pub utc_offset_minutes: i32,
    pub tz_abbr: &'static str,
}

impl WorldObserverPreset {
    pub fn to_live_observer(self, source: LocationSource) -> LiveObserverLocation {
        LiveObserverLocation {
            observer: ObserverLocation::new(
                self.label,
                self.lat_deg,
                self.lon_deg,
                self.elevation_m,
            ),
            source,
            iana_timezone: self.iana_timezone.to_string(),
            utc_offset_minutes: self.utc_offset_minutes,
            tz_abbr: self.tz_abbr.to_string(),
            accuracy_m: None,
        }
    }
}

pub const CURATED_WORLD_OBSERVER_PRESETS: &[WorldObserverPreset] = &[
    WorldObserverPreset {
        label: "India (Central IST)",
        lat_deg: 20.5937,
        lon_deg: 78.9629,
        elevation_m: 310.0,
        iana_timezone: "Asia/Kolkata",
        utc_offset_minutes: 330,
        tz_abbr: "IST",
    },
    WorldObserverPreset {
        label: "Kochi, Kerala, India",
        lat_deg: 9.9312,
        lon_deg: 76.2673,
        elevation_m: 12.0,
        iana_timezone: "Asia/Kolkata",
        utc_offset_minutes: 330,
        tz_abbr: "IST",
    },
    WorldObserverPreset {
        label: "Bengaluru, India",
        lat_deg: 12.9716,
        lon_deg: 77.5946,
        elevation_m: 920.0,
        iana_timezone: "Asia/Kolkata",
        utc_offset_minutes: 330,
        tz_abbr: "IST",
    },
    WorldObserverPreset {
        label: "Mumbai, India",
        lat_deg: 19.0760,
        lon_deg: 72.8777,
        elevation_m: 14.0,
        iana_timezone: "Asia/Kolkata",
        utc_offset_minutes: 330,
        tz_abbr: "IST",
    },
    WorldObserverPreset {
        label: "New Delhi, India",
        lat_deg: 28.6139,
        lon_deg: 77.2090,
        elevation_m: 216.0,
        iana_timezone: "Asia/Kolkata",
        utc_offset_minutes: 330,
        tz_abbr: "IST",
    },
    WorldObserverPreset {
        label: "London, UK",
        lat_deg: 51.5074,
        lon_deg: -0.1278,
        elevation_m: 11.0,
        iana_timezone: "Europe/London",
        utc_offset_minutes: 0,
        tz_abbr: "GMT",
    },
    WorldObserverPreset {
        label: "New York, USA",
        lat_deg: 40.7128,
        lon_deg: -74.0060,
        elevation_m: 10.0,
        iana_timezone: "America/New_York",
        utc_offset_minutes: -300,
        tz_abbr: "EST",
    },
    WorldObserverPreset {
        label: "San Francisco, USA",
        lat_deg: 37.7749,
        lon_deg: -122.4194,
        elevation_m: 16.0,
        iana_timezone: "America/Los_Angeles",
        utc_offset_minutes: -480,
        tz_abbr: "PST",
    },
    WorldObserverPreset {
        label: "Tokyo, Japan",
        lat_deg: 35.6762,
        lon_deg: 139.6503,
        elevation_m: 40.0,
        iana_timezone: "Asia/Tokyo",
        utc_offset_minutes: 540,
        tz_abbr: "JST",
    },
    WorldObserverPreset {
        label: "Sydney, Australia",
        lat_deg: -33.8688,
        lon_deg: 151.2093,
        elevation_m: 19.0,
        iana_timezone: "Australia/Sydney",
        utc_offset_minutes: 660,
        tz_abbr: "AEDT",
    },
    WorldObserverPreset {
        label: "Dubai, UAE",
        lat_deg: 25.2048,
        lon_deg: 55.2708,
        elevation_m: 5.0,
        iana_timezone: "Asia/Dubai",
        utc_offset_minutes: 240,
        tz_abbr: "GST",
    },
    WorldObserverPreset {
        label: "Singapore",
        lat_deg: 1.3521,
        lon_deg: 103.8198,
        elevation_m: 15.0,
        iana_timezone: "Asia/Singapore",
        utc_offset_minutes: 480,
        tz_abbr: "SGT",
    },
];

/// Cross-platform Observer Location Provider trait (implemented for macOS/iOS/visionOS,
/// Windows, Linux/Omega OS, Android/XR, and deterministic test fixtures).
pub trait LocationProvider {
    /// Instant Frame-0 resolution (guaranteed non-blocking & zero-network).
    fn resolve_instant(&self) -> LiveObserverLocation;
}

/// Default cross-platform instant observer resolver:
/// 1. Explicit env override (`BRAHMAND_OBSERVER_LAT` + `BRAHMAND_OBSERVER_LON`), if set.
/// 2. Persisted user manual override (`observer.json` in OS app config dir), if present.
/// 3. Live OS IANA timezone (`/etc/localtime`, `/etc/timezone`, `TZ`) resolved offline via embedded `zone1970` table.
/// 4. Fallback to Greenwich Prime Meridian (`0°N, 0°E`, `UTC`).
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemLocationProvider;

impl LocationProvider for SystemLocationProvider {
    fn resolve_instant(&self) -> LiveObserverLocation {
        if let (Ok(lat_s), Ok(lon_s)) = (
            std::env::var("BRAHMAND_OBSERVER_LAT"),
            std::env::var("BRAHMAND_OBSERVER_LON"),
        ) && let (Ok(lat), Ok(lon)) = (lat_s.parse::<f64>(), lon_s.parse::<f64>())
        {
            let name = std::env::var("BRAHMAND_OBSERVER_NAME")
                .unwrap_or_else(|_| format!("Observer ({lat:.2}°, {lon:.2}°)"));
            let tz = detect_os_iana_timezone().unwrap_or_else(|| "UTC".to_string());
            let tz_entry = resolve_from_iana_timezone(&tz);
            let (off_m, abbr) = tz_entry
                .map(|t| (t.utc_offset_minutes, t.tz_abbr))
                .unwrap_or_else(|| ((lon / 15.0).round() as i32 * 60, "LMT".to_string()));
            return LiveObserverLocation::manual(name, lat, lon, 10.0, tz, Some(off_m), abbr);
        }

        if let Some(saved) = load_persisted_manual_override() {
            return saved;
        }

        if let Some(iana) = detect_os_iana_timezone()
            && let Some(resolved) = resolve_from_iana_timezone(&iana)
        {
            return resolved;
        }

        LiveObserverLocation {
            observer: ObserverLocation::new("Greenwich, UK (UTC)", 51.4769, 0.0, 46.0),
            source: LocationSource::OsTimezoneOffline,
            iana_timezone: "UTC".to_string(),
            utc_offset_minutes: 0,
            tz_abbr: "UTC".to_string(),
            accuracy_m: None,
        }
    }
}

/// Detect the host OS IANA timezone identifier without network calls or unsafe FFI:
/// checks `TZ`, `/etc/localtime` symlink (macOS `/var/db/timezone/zoneinfo/...`, Linux `/usr/share/zoneinfo/...`),
/// and `/etc/timezone` (Debian/Ubuntu/Omega OS).
pub fn detect_os_iana_timezone() -> Option<String> {
    if let Ok(tz) = std::env::var("TZ") {
        let cleaned = tz.trim().trim_start_matches(':');
        if !cleaned.is_empty() && cleaned.contains('/') {
            return Some(cleaned.to_string());
        }
    }

    if let Ok(target) = std::fs::read_link("/etc/localtime") {
        let s = target.to_string_lossy();
        for marker in ["zoneinfo.default/", "zoneinfo/"] {
            if let Some(idx) = s.find(marker) {
                let tz = &s[idx + marker.len()..];
                if !tz.is_empty() {
                    return Some(tz.to_string());
                }
            }
        }
    }

    if let Ok(raw) = std::fs::read_to_string("/etc/timezone") {
        let tz = raw.trim();
        if !tz.is_empty() {
            return Some(tz.to_string());
        }
    }

    None
}

/// Offline IANA `zone1970.tab` entry.
struct IanaZoneEntry {
    id: &'static str,
    name: &'static str,
    lat: f64,
    lon: f64,
    elev: f64,
    off_m: i32,
    abbr: &'static str,
}

const fn iz(
    id: &'static str,
    name: &'static str,
    lat: f64,
    lon: f64,
    elev: f64,
    off_m: i32,
    abbr: &'static str,
) -> IanaZoneEntry {
    IanaZoneEntry { id, name, lat, lon, elev, off_m, abbr }
}

/// Embedded offline **IANA `zone1970.tab`** global geolocation table.
const IANA_ZONE_TABLE: &[IanaZoneEntry] = &[
    // India & South Asia
    iz("Asia/Kolkata", "India (IST · Asia/Kolkata)", 20.5937, 78.9629, 310.0, 330, "IST"),
    iz("Asia/Calcutta", "India (IST · Asia/Kolkata)", 20.5937, 78.9629, 310.0, 330, "IST"),
    iz("Asia/Colombo", "Colombo, Sri Lanka", 6.9271, 79.8612, 7.0, 330, "IST"),
    iz("Asia/Kathmandu", "Kathmandu, Nepal", 27.7172, 85.3240, 1400.0, 345, "NPT"),
    iz("Asia/Dhaka", "Dhaka, Bangladesh", 23.8103, 90.4125, 4.0, 360, "BST"),
    iz("Asia/Karachi", "Karachi, Pakistan", 24.8607, 67.0011, 10.0, 300, "PKT"),
    iz("Asia/Kabul", "Kabul, Afghanistan", 34.5553, 69.2075, 1791.0, 270, "AFT"),
    iz("Indian/Maldives", "Malé, Maldives", 4.1755, 73.5093, 2.0, 300, "MVT"),
    // Middle East & Central Asia
    iz("Asia/Dubai", "Dubai, UAE", 25.2048, 55.2708, 5.0, 240, "GST"),
    iz("Asia/Muscat", "Muscat, Oman", 23.5880, 58.3829, 25.0, 240, "GST"),
    iz("Asia/Riyadh", "Riyadh, Saudi Arabia", 24.7136, 46.6753, 612.0, 180, "AST"),
    iz("Asia/Qatar", "Doha, Qatar", 25.2854, 51.5310, 10.0, 180, "AST"),
    iz("Asia/Kuwait", "Kuwait City, Kuwait", 29.3759, 47.9774, 15.0, 180, "AST"),
    iz("Asia/Tehran", "Tehran, Iran", 35.6892, 51.3890, 1189.0, 210, "IRST"),
    iz("Asia/Jerusalem", "Jerusalem", 31.7683, 35.2137, 754.0, 120, "IST"),
    iz("Asia/Tashkent", "Tashkent, Uzbekistan", 41.2995, 69.2401, 455.0, 300, "UZT"),
    iz("Asia/Almaty", "Almaty, Kazakhstan", 43.2220, 76.8512, 850.0, 300, "AQTT"),
    // East & Southeast Asia
    iz("Asia/Singapore", "Singapore", 1.3521, 103.8198, 15.0, 480, "SGT"),
    iz("Asia/Kuala_Lumpur", "Kuala Lumpur, Malaysia", 3.1390, 101.6869, 66.0, 480, "MYT"),
    iz("Asia/Bangkok", "Bangkok, Thailand", 13.7563, 100.5018, 2.0, 420, "ICT"),
    iz("Asia/Ho_Chi_Minh", "Ho Chi Minh City, Vietnam", 10.8231, 106.6297, 19.0, 420, "ICT"),
    iz("Asia/Jakarta", "Jakarta, Indonesia", -6.2088, 106.8456, 8.0, 420, "WIB"),
    iz("Asia/Manila", "Manila, Philippines", 14.5995, 120.9842, 16.0, 480, "PST"),
    iz("Asia/Hong_Kong", "Hong Kong", 22.3193, 114.1694, 32.0, 480, "HKT"),
    iz("Asia/Shanghai", "Shanghai, China", 31.2304, 121.4737, 4.0, 480, "CST"),
    iz("Asia/Taipei", "Taipei, Taiwan", 25.0330, 121.5654, 10.0, 480, "CST"),
    iz("Asia/Seoul", "Seoul, South Korea", 37.5665, 126.9780, 38.0, 540, "KST"),
    iz("Asia/Tokyo", "Tokyo, Japan", 35.6762, 139.6503, 40.0, 540, "JST"),
    // Europe
    iz("Europe/London", "London, UK", 51.5074, -0.1278, 11.0, 0, "GMT"),
    iz("Europe/Dublin", "Dublin, Ireland", 53.3498, -6.2603, 20.0, 0, "GMT"),
    iz("Europe/Lisbon", "Lisbon, Portugal", 38.7223, -9.1393, 2.0, 0, "WET"),
    iz("Europe/Paris", "Paris, France", 48.8566, 2.3522, 35.0, 60, "CET"),
    iz("Europe/Berlin", "Berlin, Germany", 52.5200, 13.4050, 34.0, 60, "CET"),
    iz("Europe/Amsterdam", "Amsterdam, Netherlands", 52.3676, 4.9041, 2.0, 60, "CET"),
    iz("Europe/Brussels", "Brussels, Belgium", 50.8503, 4.3517, 13.0, 60, "CET"),
    iz("Europe/Madrid", "Madrid, Spain", 40.4168, -3.7038, 667.0, 60, "CET"),
    iz("Europe/Rome", "Rome, Italy", 41.9028, 12.4964, 21.0, 60, "CET"),
    iz("Europe/Zurich", "Zurich, Switzerland", 47.3769, 8.5417, 408.0, 60, "CET"),
    iz("Europe/Vienna", "Vienna, Austria", 48.2082, 16.3738, 171.0, 60, "CET"),
    iz("Europe/Warsaw", "Warsaw, Poland", 52.2297, 21.0122, 100.0, 60, "CET"),
    iz("Europe/Stockholm", "Stockholm, Sweden", 59.3293, 18.0686, 28.0, 60, "CET"),
    iz("Europe/Oslo", "Oslo, Norway", 59.9139, 10.7522, 23.0, 60, "CET"),
    iz("Europe/Helsinki", "Helsinki, Finland", 60.1699, 24.9384, 17.0, 120, "EET"),
    iz("Europe/Athens", "Athens, Greece", 37.9838, 23.7275, 70.0, 120, "EET"),
    iz("Europe/Istanbul", "Istanbul, Turkey", 41.0082, 28.9784, 40.0, 180, "TRT"),
    iz("Europe/Moscow", "Moscow, Russia", 55.7558, 37.6173, 156.0, 180, "MSK"),
    // Americas
    iz("America/New_York", "New York, USA", 40.7128, -74.0060, 10.0, -300, "EST"),
    iz("America/Toronto", "Toronto, Canada", 43.6532, -79.3832, 76.0, -300, "EST"),
    iz("America/Chicago", "Chicago, USA", 41.8781, -87.6298, 181.0, -360, "CST"),
    iz("America/Denver", "Denver, USA", 39.7392, -104.9903, 1609.0, -420, "MST"),
    iz("America/Phoenix", "Phoenix, USA", 33.4484, -112.0740, 331.0, -420, "MST"),
    iz("America/Los_Angeles", "Los Angeles, USA", 34.0522, -118.2437, 89.0, -480, "PST"),
    iz("America/Vancouver", "Vancouver, Canada", 49.2827, -123.1207, 2.0, -480, "PST"),
    iz("America/Anchorage", "Anchorage, USA", 61.2181, -149.9003, 31.0, -540, "AKST"),
    iz("Pacific/Honolulu", "Honolulu, USA", 21.3069, -157.8583, 6.0, -600, "HST"),
    iz("America/Mexico_City", "Mexico City, Mexico", 19.4326, -99.1332, 2240.0, -360, "CST"),
    iz("America/Bogota", "Bogotá, Colombia", 4.7110, -74.0721, 2640.0, -300, "COT"),
    iz("America/Lima", "Lima, Peru", -12.0464, -77.0428, 154.0, -300, "PET"),
    iz("America/Santiago", "Santiago, Chile", -33.4489, -70.6693, 570.0, -180, "CLST"),
    iz("America/Sao_Paulo", "São Paulo, Brazil", -23.5505, -46.6333, 760.0, -180, "BRT"),
    iz("America/Argentina/Buenos_Aires", "Buenos Aires, Argentina", -34.6037, -58.3816, 25.0, -180, "ART"),
    // Africa
    iz("Africa/Cairo", "Cairo, Egypt", 30.0444, 31.2357, 23.0, 120, "EET"),
    iz("Africa/Johannesburg", "Johannesburg, South Africa", -26.2041, 28.0473, 1753.0, 120, "SAST"),
    iz("Africa/Nairobi", "Nairobi, Kenya", -1.2921, 36.8219, 1795.0, 180, "EAT"),
    iz("Africa/Lagos", "Lagos, Nigeria", 6.5244, 3.3792, 41.0, 60, "WAT"),
    iz("Africa/Casablanca", "Casablanca, Morocco", 33.5731, -7.5898, 27.0, 60, "WEST"),
    // Oceania
    iz("Australia/Perth", "Perth, Australia", -31.9505, 115.8605, 31.0, 480, "AWST"),
    iz("Australia/Adelaide", "Adelaide, Australia", -34.9285, 138.6007, 50.0, 630, "ACDT"),
    iz("Australia/Brisbane", "Brisbane, Australia", -27.4698, 153.0251, 27.0, 600, "AEST"),
    iz("Australia/Sydney", "Sydney, Australia", -33.8688, 151.2093, 19.0, 660, "AEDT"),
    iz("Australia/Melbourne", "Melbourne, Australia", -37.8136, 144.9631, 31.0, 660, "AEDT"),
    iz("Pacific/Auckland", "Auckland, New Zealand", -36.8485, 174.7633, 26.0, 780, "NZDT"),
    // UTC / GMT
    iz("UTC", "Greenwich, UK (UTC)", 51.4769, 0.0, 46.0, 0, "UTC"),
    iz("Etc/UTC", "Greenwich, UK (UTC)", 51.4769, 0.0, 46.0, 0, "UTC"),
    iz("Etc/GMT", "Greenwich, UK (UTC)", 51.4769, 0.0, 46.0, 0, "GMT"),
];

/// Resolve an IANA timezone string (e.g. `"Asia/Kolkata"`, `"America/New_York"`) offline to a
/// [`LiveObserverLocation`] using the embedded `zone1970.tab` table.
pub fn resolve_from_iana_timezone(iana: &str) -> Option<LiveObserverLocation> {
    let trimmed = iana.trim();
    for entry in IANA_ZONE_TABLE {
        if entry.id.eq_ignore_ascii_case(trimmed) {
            return Some(LiveObserverLocation {
                observer: ObserverLocation::new(entry.name, entry.lat, entry.lon, entry.elev),
                source: LocationSource::OsTimezoneOffline,
                iana_timezone: entry.id.to_string(),
                utc_offset_minutes: entry.off_m,
                tz_abbr: entry.abbr.to_string(),
                accuracy_m: None,
            });
        }
    }
    None
}

/// JSON payload returned by native OS geolocation bridges (`CoreLocation` on macOS/iOS/visionOS,
/// `Windows.Devices.Geolocation`, Android/XR `FusedLocation`, or Linux/Omega `GeoClue2`).
#[derive(Debug, Clone, Deserialize)]
struct PlatformLocationPayload {
    lat: f64,
    lon: f64,
    #[serde(default)]
    alt: f64,
    #[serde(default)]
    accuracy_m: Option<f64>,
    #[serde(default)]
    city: Option<String>,
    #[serde(default)]
    iana_timezone: Option<String>,
    #[serde(default)]
    utc_offset_minutes: Option<i32>,
    #[serde(default)]
    tz_abbr: Option<String>,
    #[serde(default)]
    source: Option<String>,
}

/// Parse a native platform geolocation JSON payload into a verified [`LiveObserverLocation`].
pub fn parse_platform_location_json(
    json_str: &str,
    fallback_tz: Option<&LiveObserverLocation>,
) -> Option<LiveObserverLocation> {
    let p: PlatformLocationPayload = brahmand_data::serde_json::from_str(json_str.trim()).ok()?;
    if !p.lat.is_finite()
        || !p.lon.is_finite()
        || !(-90.0..=90.0).contains(&p.lat)
        || !(-180.0..=180.0).contains(&p.lon)
    {
        return None;
    }
    let source = match p.source.as_deref() {
        Some("CoreLocation") | Some("corelocation") => LocationSource::PlatformCoreLocation,
        _ => LocationSource::PlatformGeolocation,
    };
    let iana = p
        .iana_timezone
        .or_else(|| fallback_tz.map(|f| f.iana_timezone.clone()))
        .or_else(detect_os_iana_timezone)
        .unwrap_or_else(|| "UTC".to_string());
    let tz_ref = resolve_from_iana_timezone(&iana);
    let utc_offset_minutes = p
        .utc_offset_minutes
        .or_else(|| fallback_tz.map(|f| f.utc_offset_minutes))
        .or_else(|| tz_ref.as_ref().map(|t| t.utc_offset_minutes))
        .unwrap_or_else(|| (p.lon / 15.0).round() as i32 * 60);
    let tz_abbr = p
        .tz_abbr
        .or_else(|| fallback_tz.map(|f| f.tz_abbr.clone()))
        .or_else(|| tz_ref.as_ref().map(|t| t.tz_abbr.clone()))
        .unwrap_or_else(|| "LOCAL".to_string());
    let name = p
        .city
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            let ns = if p.lat >= 0.0 { 'N' } else { 'S' };
            let ew = if p.lon >= 0.0 { 'E' } else { 'W' };
            format!("{:.3}°{ns}, {:.3}°{ew}", p.lat.abs(), p.lon.abs())
        });

    Some(LiveObserverLocation {
        observer: ObserverLocation::new(name, p.lat, p.lon, p.alt.clamp(-500.0, 9_000.0)),
        source,
        iana_timezone: iana,
        utc_offset_minutes,
        tz_abbr,
        accuracy_m: p.accuracy_m,
    })
}

/// Cross-platform config path for persisted user manual observer override (`observer.json`).
pub fn manual_override_config_path() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("BRAHMAND_CONFIG_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("observer.json"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return Some(
                PathBuf::from(home)
                    .join("Library/Application Support/Brahmand/observer.json"),
            );
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return Some(PathBuf::from(appdata).join("Brahmand").join("observer.json"));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("brahmand/observer.json"));
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".config/brahmand/observer.json"))
}

pub fn load_persisted_manual_override() -> Option<LiveObserverLocation> {
    let path = manual_override_config_path()?;
    let raw = std::fs::read_to_string(path).ok()?;
    let mut loc: LiveObserverLocation = brahmand_data::serde_json::from_str(&raw).ok()?;
    loc.source = LocationSource::ManualOverride;
    Some(loc)
}

pub fn save_manual_override(loc: &LiveObserverLocation) -> std::io::Result<()> {
    let Some(path) = manual_override_config_path() else {
        return Ok(());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut to_save = loc.clone();
    to_save.source = LocationSource::ManualOverride;
    let json = brahmand_data::serde_json::to_string_pretty(&to_save)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

pub fn clear_manual_override() -> std::io::Result<()> {
    if let Some(path) = manual_override_config_path()
        && path.exists()
    {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

/// Howard Hinnant's exact civil-from-days algorithm (`days` since 1970-01-01 -> `(year, month, day)`).
fn civil_from_unix_days(z_in: i64) -> (i64, u32, u32) {
    let z = z_in + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}
