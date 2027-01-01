#![forbid(unsafe_code)]

//! Pillar C — Dual-Unit Real Motion & Speed Telemetry (`km/h` + `mph`) & Cosmic Velocity Engine.
//!
//! Computes exact instantaneous rotational, orbital, Galactic, Local Group, and CMB rest-frame
//! velocities in BOTH `km/h` and `mph` (`1 km/s = 3,600.0 km/h = 2,236.936292 mph`) alongside
//! 3D ICRS direction vectors for live HUD inspection & 3D velocity arrow rendering.

use serde::{Deserialize, Serialize};

use brahmand_data::PckDatabase;
use brahmand_ephemeris::{
    EARTH_SIDEREAL_OMEGA_RAD_S, NAIF_EARTH, NAIF_JUPITER_BARYCENTER, NAIF_MARS_BARYCENTER,
    NAIF_MERCURY_BARYCENTER, NAIF_MOON, NAIF_NEPTUNE_BARYCENTER, NAIF_PLUTO_BARYCENTER,
    NAIF_SATURN_BARYCENTER, NAIF_SUN, NAIF_URANUS_BARYCENTER, NAIF_VENUS_BARYCENTER,
    moon_parent_name,
};
use brahmand_physics::galactic_vec_to_icrs;

/// Exact SI `m/s` to `km/h` conversion factor (`3,600 / 1,000 = 3.6`).
pub const M_S_TO_KM_H: f64 = 3.6;
/// Exact international statute mile conversion: `1 m/s = 3600 / 1609.344 mph = 2.2369362920544025 mph`.
pub const M_S_TO_MPH: f64 = 3_600.0 / 1_609.344;
/// Exact `km/s` to `km/h` (`3,600.0`).
pub const KM_S_TO_KM_H: f64 = 3_600.0;
/// Exact `km/s` to `mph` (`2,236.9362920544025`).
pub const KM_S_TO_MPH: f64 = 3_600_000.0 / 1_609.344;

/// Dual-unit physical speed telemetry (`m/s`, `km/s`, `km/h`, `mph`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeedTelemetry {
    pub m_s: f64,
    pub km_s: f64,
    pub km_h: f64,
    pub mph: f64,
}

impl SpeedTelemetry {
    pub fn from_m_s(m_s: f64) -> Self {
        let v = m_s.abs();
        Self {
            m_s: v,
            km_s: v / 1_000.0,
            km_h: v * M_S_TO_KM_H,
            mph: v * M_S_TO_MPH,
        }
    }

    pub fn from_km_s(km_s: f64) -> Self {
        Self::from_m_s(km_s * 1_000.0)
    }

    /// Crisp dual-unit string formatted with comma thousands separators, e.g.:
    /// `"107,226 km/h · 66,627 mph"` or `"1,674.4 km/h · 1,040.4 mph"`.
    pub fn format_dual_kmh_mph(&self) -> String {
        if self.km_h >= 10_000.0 {
            format!(
                "{} km/h · {} mph",
                format_commas_i64(self.km_h.round() as i64),
                format_commas_i64(self.mph.round() as i64)
            )
        } else {
            format!(
                "{} km/h · {} mph",
                format_commas_f64_1(self.km_h),
                format_commas_f64_1(self.mph)
            )
        }
    }
}

/// Axial rotation sense of a planet, moon, or star.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpinSense {
    Prograde,
    Retrograde,
}

impl SpinSense {
    pub fn label(self) -> &'static str {
        match self {
            Self::Prograde => "Prograde (W->E)",
            Self::Retrograde => "Retrograde (E->W)",
        }
    }
}

/// Complete real-physics axial spin + orbital velocity telemetry for any Solar System body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyMotionTelemetry {
    pub naif_id: i32,
    pub body_name: String,
    pub parent_name: String,
    /// Instantaneous orbital speed relative to parent (`Sun` for planets, `Earth` for Moon, `SSB` for Sun).
    pub orbital_speed: SpeedTelemetry,
    /// Unit 3D ICRS orbital velocity direction vector.
    pub orbital_velocity_dir_icrs: [f64; 3],
    /// Equatorial axial rotation speed (`v_eq = |omega| * R_eq`).
    pub equatorial_spin_speed: SpeedTelemetry,
    /// Axial rotation speed at a given latitude (`v_lat = v_eq * cos(lat)`).
    pub observer_latitude_spin_speed: SpeedTelemetry,
    pub observer_latitude_deg: f64,
    /// Sidereal rotation period in Earth hours (`|360 / W1| * 24`).
    pub sidereal_period_hours: f64,
    /// Mean axial obliquity relative to orbital/ecliptic plane in degrees.
    pub obliquity_deg: f64,
    pub spin_sense: SpinSense,
}

/// Authoritative Galactic & Extragalactic motion vectors of the Solar System and Milky Way.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CosmicMotionTelemetry {
    /// Solar System galactic orbital velocity around Sagittarius A* (`~230 km/s = 828,000 km/h / 514,495 mph`).
    pub solar_system_galactic_orbit: SpeedTelemetry,
    /// Cosmic Year (one full galactic revolution at `R_0 = 8.178 kpc`) in millions of years (`~230 Myr`).
    pub galactic_year_myr: f64,
    /// Unit ICRS direction toward Galactic rotation apex (`l = 90°, b = 0°`, Cygnus).
    pub galactic_orbit_dir_icrs: [f64; 3],

    /// Solar Apex motion relative to the Local Standard of Rest (`19.5 km/s = 70,200 km/h / 43,620 mph` toward Hercules/Vega).
    pub solar_apex_lsr: SpeedTelemetry,
    /// Unit ICRS direction toward Solar Apex (`l = 51°, b = +23°`, Hercules / Vega).
    pub solar_apex_lsr_dir_icrs: [f64; 3],

    /// Milky Way approach velocity toward Andromeda (`M31`, `~111.1 km/s = 400,000 km/h / 248,548 mph`).
    pub milky_way_m31_approach: SpeedTelemetry,
    /// Unit ICRS direction toward M31 (`RA 10.6847°, Dec +41.2687°`).
    pub m31_dir_icrs: [f64; 3],

    /// Milky Way / Local Group bulk velocity relative to the Cosmic Microwave Background dipole rest frame
    /// (`600 km/s = 2,160,000 km/h / 1,342,162 mph` toward Hydra-Centaurus / Shapley `l = 276°, b = +30°`).
    pub milky_way_cmb_dipole: SpeedTelemetry,
    /// Unit ICRS direction of CMB dipole motion (`l = 276°, b = +30°`).
    pub cmb_dipole_dir_icrs: [f64; 3],
}

/// Compute exact Galactic, LSR, Andromeda-approach, and CMB dipole velocities & 3D ICRS directions.
pub fn cosmic_motion_telemetry() -> CosmicMotionTelemetry {
    // Galactic longitude/latitude -> Galactic unit vector -> exact ICRS unit vector via transpose R^T
    let gal_dir_to_icrs = |l_deg: f64, b_deg: f64| -> [f64; 3] {
        let l = l_deg.to_radians();
        let b = b_deg.to_radians();
        let (sb, cb) = b.sin_cos();
        let (sl, cl) = l.sin_cos();
        normalize3(galactic_vec_to_icrs([cb * cl, cb * sl, sb]))
    };
    let ra_dec_to_icrs = |ra_deg: f64, dec_deg: f64| -> [f64; 3] {
        let ra = ra_deg.to_radians();
        let dec = dec_deg.to_radians();
        let (sd, cd) = dec.sin_cos();
        let (sr, cr) = ra.sin_cos();
        normalize3([cd * cr, cd * sr, sd])
    };

    CosmicMotionTelemetry {
        solar_system_galactic_orbit: SpeedTelemetry::from_km_s(230.0),
        galactic_year_myr: 230.0,
        galactic_orbit_dir_icrs: gal_dir_to_icrs(90.0, 0.0),
        solar_apex_lsr: SpeedTelemetry::from_km_s(19.5),
        solar_apex_lsr_dir_icrs: gal_dir_to_icrs(51.0, 23.0),
        milky_way_m31_approach: SpeedTelemetry::from_km_s(400_000.0 / 3_600.0),
        m31_dir_icrs: ra_dec_to_icrs(10.6847, 41.2687),
        milky_way_cmb_dipole: SpeedTelemetry::from_km_s(600.0),
        cmb_dipole_dir_icrs: gal_dir_to_icrs(276.0, 30.0),
    }
}

/// Compute exact axial rotation & orbital speed telemetry (`km/h` + `mph`) for any Solar System body
/// from authoritative NAIF `pck00011.tpc` and live `DE440s` / `IAS15` state velocities.
pub fn compute_body_motion_telemetry(
    pck: &PckDatabase,
    naif_id: i32,
    body_name: &str,
    body_vel_ssb_m_s: [f64; 3],
    parent_vel_ssb_m_s: [f64; 3],
    observer_latitude_deg: f64,
) -> BodyMotionTelemetry {
    let parent_name = if naif_id == NAIF_SUN {
        "Milky Way (Sgr A*)"
    } else {
        moon_parent_name(naif_id).unwrap_or("Sun")
    };

    // Relative orbital velocity vector in ICRS
    let rel_v = if naif_id == NAIF_SUN {
        // Sun's primary cosmic speed is its 230 km/s galactic orbit around Sgr A*
        let cm = cosmic_motion_telemetry();
        [
            cm.galactic_orbit_dir_icrs[0] * cm.solar_system_galactic_orbit.m_s,
            cm.galactic_orbit_dir_icrs[1] * cm.solar_system_galactic_orbit.m_s,
            cm.galactic_orbit_dir_icrs[2] * cm.solar_system_galactic_orbit.m_s,
        ]
    } else {
        [
            body_vel_ssb_m_s[0] - parent_vel_ssb_m_s[0],
            body_vel_ssb_m_s[1] - parent_vel_ssb_m_s[1],
            body_vel_ssb_m_s[2] - parent_vel_ssb_m_s[2],
        ]
    };
    let v_mag = norm3(rel_v);
    let dir = if v_mag > 1e-9 {
        [rel_v[0] / v_mag, rel_v[1] / v_mag, rel_v[2] / v_mag]
    } else {
        [1.0, 0.0, 0.0]
    };

    let phys_id = if naif_id < 10 { naif_id * 100 + 99 } else { naif_id };
    let (r_eq_m, omega_rad_s, spin_sense) = if naif_id == NAIF_EARTH {
        let r = pck
            .body(NAIF_EARTH)
            .map(|b| b.equatorial_radius_m())
            .unwrap_or(6_378_137.0);
        (r, EARTH_SIDEREAL_OMEGA_RAD_S, SpinSense::Prograde)
    } else if naif_id == NAIF_SUN {
        // Snodgrass & Ulrich equatorial solar sidereal rate: 14.713 deg/day (~24.47 d, v_eq ~ 7,189 km/h)
        let r = pck
            .body(NAIF_SUN)
            .map(|b| b.equatorial_radius_m())
            .unwrap_or(695_700_000.0);
        let w = (14.713_f64.to_radians()) / 86_400.0;
        (r, w, SpinSense::Prograde)
    } else if let Ok(body) = pck.body(phys_id) {
        let r = body.equatorial_radius_m();
        if let Some(rot) = &body.rotation {
            let w1_deg_day = rot.pm_deg[1];
            let sense = if w1_deg_day < 0.0 {
                SpinSense::Retrograde
            } else {
                SpinSense::Prograde
            };
            let w_rad_s = (w1_deg_day.abs().to_radians()) / 86_400.0;
            (r, w_rad_s, sense)
        } else {
            (r, 0.0, SpinSense::Prograde)
        }
    } else {
        (6_378_137.0, 0.0, SpinSense::Prograde)
    };

    let v_eq_m_s = omega_rad_s * r_eq_m;
    let lat_clamped = observer_latitude_deg.clamp(-90.0, 90.0);
    let v_lat_m_s = v_eq_m_s * lat_clamped.to_radians().cos().max(0.0);
    let sidereal_period_hours = if omega_rad_s > 1e-12 {
        (std::f64::consts::TAU / omega_rad_s) / 3_600.0
    } else {
        0.0
    };
    let obliquity_deg = match naif_id {
        NAIF_SUN => 7.25,
        NAIF_MERCURY_BARYCENTER => 0.034,
        NAIF_VENUS_BARYCENTER => 177.36,
        NAIF_EARTH => 23.4393,
        NAIF_MOON => 6.687,
        NAIF_MARS_BARYCENTER => 25.19,
        NAIF_JUPITER_BARYCENTER => 3.13,
        NAIF_SATURN_BARYCENTER => 26.73,
        NAIF_URANUS_BARYCENTER => 97.77,
        NAIF_NEPTUNE_BARYCENTER => 28.32,
        NAIF_PLUTO_BARYCENTER => 122.53,
        _ => 0.0,
    };

    BodyMotionTelemetry {
        naif_id,
        body_name: body_name.to_string(),
        parent_name: parent_name.to_string(),
        orbital_speed: SpeedTelemetry::from_m_s(v_mag),
        orbital_velocity_dir_icrs: dir,
        equatorial_spin_speed: SpeedTelemetry::from_m_s(v_eq_m_s),
        observer_latitude_spin_speed: SpeedTelemetry::from_m_s(v_lat_m_s),
        observer_latitude_deg: lat_clamped,
        sidereal_period_hours,
        obliquity_deg,
        spin_sense,
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// Format an integer with comma thousands separators (`107226` -> `"107,226"`).
pub fn format_commas_i64(n: i64) -> String {
    let neg = n < 0;
    let digits = n.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 1);
    if neg {
        out.push('-');
    }
    let len = digits.len();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Format a floating-point speed with 1 decimal place and comma thousands separators (`1674.4` -> `"1,674.4"`).
pub fn format_commas_f64_1(v: f64) -> String {
    let rounded_tenths = (v.abs() * 10.0).round() as i64;
    let whole = rounded_tenths / 10;
    let frac = rounded_tenths % 10;
    let prefix = if v < 0.0 { "-" } else { "" };
    format!("{prefix}{}.{frac}", format_commas_i64(whole))
}
