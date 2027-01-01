//! Native NAIF SPICE Text PCK (`pck00011.tpc`) & `gm_de440.tpc` Parser + IAU WGCCRE Rotation & Oblate Gravity Physics.
//!
//! Zero hardcoded planetary mock fallbacks: all radii, `GM`, pole right ascension/declination,
//! prime meridian rates, and rotation matrices are parsed directly from verified NASA/JPL NAIF kernels.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::DataError;

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const SECONDS_PER_DAY: f64 = 86_400.0;
const DAYS_PER_JULIAN_CENTURY: f64 = 36_525.0;

/// IAU WGCCRE rotational pole & prime-meridian polynomial model parsed from `pck00011.tpc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IauRotationModel {
    /// `[alpha0, alpha1_per_cy, alpha2_per_cy2]` in degrees.
    pub pole_ra_deg: [f64; 3],
    /// `[delta0, delta1_per_cy, delta2_per_cy2]` in degrees.
    pub pole_dec_deg: [f64; 3],
    /// `[w0, w1_per_day, w2_per_day2]` in degrees.
    pub pm_deg: [f64; 3],
    /// Optional periodic nutation/precession amplitudes in RA, Dec, PM (degrees) + parent system terms.
    pub nut_prec_ra_deg: Vec<f64>,
    pub nut_prec_dec_deg: Vec<f64>,
    pub nut_prec_pm_deg: Vec<f64>,
}

impl IauRotationModel {
    /// Evaluate body north pole `(alpha_rad, delta_rad)` and prime meridian angle `w_rad` at
    /// `et_tdb_seconds` (ephemeris seconds past J2000 TDB = JD 2451545.0).
    /// Supports both linear `(a0, a1, 0.0)` and N0067 quadratic `(a0, a1, a2)` phase polynomials.
    pub fn evaluate_rad(&self, et_tdb_seconds: f64, nut_prec_angles_deg: &[[f64; 3]]) -> (f64, f64, f64) {
        let d = et_tdb_seconds / SECONDS_PER_DAY;
        let t = d / DAYS_PER_JULIAN_CENTURY;

        let mut ra = self.pole_ra_deg[0] + self.pole_ra_deg[1] * t + self.pole_ra_deg[2] * t * t;
        let mut dec = self.pole_dec_deg[0] + self.pole_dec_deg[1] * t + self.pole_dec_deg[2] * t * t;
        let mut w = self.pm_deg[0] + self.pm_deg[1] * d + self.pm_deg[2] * d * d;

        for (i, &[a0, a1, a2]) in nut_prec_angles_deg.iter().enumerate() {
            let theta = (a0 + a1 * t + a2 * t * t) * DEG_TO_RAD;
            if let Some(&amp) = self.nut_prec_ra_deg.get(i) {
                ra += amp * theta.sin();
            }
            if let Some(&amp) = self.nut_prec_dec_deg.get(i) {
                dec += amp * theta.cos();
            }
            if let Some(&amp) = self.nut_prec_pm_deg.get(i) {
                w += amp * theta.sin();
            }
        }

        (
            ra * DEG_TO_RAD,
            dec * DEG_TO_RAD,
            w.rem_euclid(360.0) * DEG_TO_RAD,
        )
    }

    /// Evaluate the body's unit IAU north-pole vector in `ICRF (J2000)` at `et_tdb_seconds`.
    pub fn pole_icrf_unit(&self, et_tdb_seconds: f64, nut_prec_angles_deg: &[[f64; 3]]) -> [f64; 3] {
        let (alpha, delta, _) = self.evaluate_rad(et_tdb_seconds, nut_prec_angles_deg);
        let (sd, cd) = delta.sin_cos();
        let (sa, ca) = alpha.sin_cos();
        [cd * ca, cd * sa, sd]
    }

    /// Right-hand spin angular velocity unit vector in `ICRF` (`+pole` for `Wdot >= 0`, `-pole` for `Wdot < 0`).
    /// For Venus (`Wdot < 0`) and Uranus (`Wdot < 0`), this points opposite the IAU north pole (`177.36°` & `97.77°`
    /// obliquity); for Pluto (`Wdot > 0`, IAU south-pointing positive pole), it points along its south-pointing pole (`122.5°`).
    pub fn spin_axis_icrf_unit(
        &self,
        et_tdb_seconds: f64,
        nut_prec_angles_deg: &[[f64; 3]],
    ) -> [f64; 3] {
        let p = self.pole_icrf_unit(et_tdb_seconds, nut_prec_angles_deg);
        if self.pm_deg[1] < 0.0 {
            [-p[0], -p[1], -p[2]]
        } else {
            p
        }
    }

    /// Compute the exact 3x3 orthogonal rotation matrix transforming vectors from `ICRF (J2000)`
    /// into the body-fixed equatorial frame `IAU_<BODY>`:
    /// `R = R_z(W) * R_x(pi/2 - delta) * R_z(pi/2 + alpha)`.
    pub fn icrf_to_body_fixed_matrix(
        &self,
        et_tdb_seconds: f64,
        nut_prec_angles_deg: &[[f64; 3]],
    ) -> [[f64; 3]; 3] {
        let (alpha, delta, w) = self.evaluate_rad(et_tdb_seconds, nut_prec_angles_deg);
        let rz1 = rot_z(std::f64::consts::FRAC_PI_2 + alpha);
        let rx = rot_x(std::f64::consts::FRAC_PI_2 - delta);
        let rz2 = rot_z(w);
        mat3_mul(rz2, mat3_mul(rx, rz1))
    }

    /// Sidereal angular rotation rate `omega` in `rad/s`.
    pub fn angular_velocity_rad_s(&self) -> f64 {
        (self.pm_deg[1] * DEG_TO_RAD) / SECONDS_PER_DAY
    }

    /// Sidereal rotation period in seconds (negative indicates retrograde rotation, e.g., Venus/Uranus).
    pub fn sidereal_period_seconds(&self) -> Option<f64> {
        if self.pm_deg[1].abs() < 1e-12 {
            return None;
        }
        Some((360.0 / self.pm_deg[1]) * SECONDS_PER_DAY)
    }
}

/// Real physical shape, gravity, and rotation parameters parsed from NAIF `pck00011.tpc` + `gm_de440.tpc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyPhysicalConstants {
    pub naif_id: i32,
    /// Triaxial ellipsoid semi-axes `[a_eq1, b_eq2, c_polar]` in kilometers.
    pub radii_km: [f64; 3],
    /// Gravitational parameter `GM` in `km^3 / s^2` (DE440 consistent).
    pub gm_km3_s2: Option<f64>,
    /// Optional zonal harmonic `J2` (dimensionless, positive for oblate spheroids).
    pub j2: Option<f64>,
    /// Optional zonal harmonic `J4` (dimensionless).
    pub j4: Option<f64>,
    /// IAU WGCCRE pole & prime-meridian rotation model.
    pub rotation: Option<IauRotationModel>,
}

/// Centrifugal-adjusted oblate surface gravity readout (SI `m/s^2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceGravityProfile {
    pub equatorial_m_s2: f64,
    pub polar_m_s2: f64,
    pub centrifugal_equator_m_s2: f64,
    pub flattening: f64,
    pub escape_velocity_equator_m_s: f64,
}

impl BodyPhysicalConstants {
    /// Mean equatorial radius in meters.
    pub fn equatorial_radius_m(&self) -> f64 {
        0.5 * (self.radii_km[0] + self.radii_km[1]) * 1_000.0
    }

    /// Polar radius in meters.
    pub fn polar_radius_m(&self) -> f64 {
        self.radii_km[2] * 1_000.0
    }

    /// Oblate flattening `f = (a - c) / a`.
    pub fn flattening(&self) -> f64 {
        let a = 0.5 * (self.radii_km[0] + self.radii_km[1]);
        if a <= 0.0 {
            return 0.0;
        }
        (a - self.radii_km[2]) / a
    }

    /// Gravitational parameter `GM` in SI `m^3 / s^2`.
    pub fn gm_m3_s2(&self) -> Option<f64> {
        self.gm_km3_s2.map(|gm| gm * 1e9)
    }

    /// Effective oblateness harmonic `J2`: uses explicit kernel `BODY*_J2` when present,
    /// otherwise derives the exact MacCullagh–Clairaut level-ellipsoid `J2` directly from the
    /// body's real NAIF PCK flattening `f`, equatorial radius `a`, rotation rate `omega`, and `GM`.
    pub fn effective_j2(&self) -> f64 {
        if let Some(j2) = self.j2 {
            return j2;
        }
        let Some(gm) = self.gm_m3_s2() else {
            return 0.0;
        };
        let a = self.equatorial_radius_m();
        let f = self.flattening();
        if a <= 0.0 || gm <= 0.0 || f <= 0.0 {
            return 0.0;
        }
        let omega = self
            .rotation
            .as_ref()
            .map(IauRotationModel::angular_velocity_rad_s)
            .unwrap_or(0.0);
        // Exact 2nd-order MacCullagh–Clairaut hydrostatic level-ellipsoid relation:
        // m = omega^2 * a^3 * (1 - f) / GM
        // J2 = (2/3) * f * (1 - f/2) - (1/3) * m * (1 - (3/2)*m - (2/7)*f)
        let m = (omega * omega * a * a * a * (1.0 - f)) / gm;
        ((2.0 / 3.0) * f * (1.0 - 0.5 * f) - (1.0 / 3.0) * m * (1.0 - 1.5 * m - (2.0 / 7.0) * f))
            .max(0.0)
    }

    /// Compute real equatorial & polar surface gravity including `J2` oblateness and centrifugal
    /// reduction `omega^2 * a` directly from parsed PCK/GM parameters.
    pub fn surface_gravity_profile(&self) -> Option<SurfaceGravityProfile> {
        let gm = self.gm_m3_s2()?;
        let a = self.equatorial_radius_m();
        let c = self.polar_radius_m();
        if a <= 0.0 || c <= 0.0 {
            return None;
        }
        let j2 = self.effective_j2();
        let omega = self
            .rotation
            .as_ref()
            .map(IauRotationModel::angular_velocity_rad_s)
            .unwrap_or(0.0);
        let centrifugal = omega * omega * a;
        let g_eq = (gm / (a * a)) * (1.0 + 1.5 * j2) - centrifugal;
        let g_pol = (gm / (c * c)) * (1.0 - 3.0 * j2 * (a * a) / (c * c));
        let v_esc = (2.0 * gm / a).sqrt();
        Some(SurfaceGravityProfile {
            equatorial_m_s2: g_eq,
            polar_m_s2: g_pol,
            centrifugal_equator_m_s2: centrifugal,
            flattening: self.flattening(),
            escape_velocity_equator_m_s: v_esc,
        })
    }
}

/// Complete in-memory NAIF PCK + GM database parsed from real kernel files.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PckDatabase {
    pub bodies: BTreeMap<i32, BodyPhysicalConstants>,
    /// System nutation/precession angle polynomials `[a0, a1_per_cy, a2_per_cy2]` keyed by barycenter ID.
    pub system_nut_prec_angles: BTreeMap<i32, Vec<[f64; 3]>>,
}

impl PckDatabase {
    /// Load and merge official `pck00011.tpc` and `gm_de440.tpc` files from disk.
    pub fn load_from_files(pck_path: &Path, gm_path: &Path) -> Result<Self, DataError> {
        let pck_raw = std::fs::read_to_string(pck_path).map_err(|source| DataError::Io {
            path: pck_path.display().to_string(),
            source,
        })?;
        let gm_raw = std::fs::read_to_string(gm_path).map_err(|source| DataError::Io {
            path: gm_path.display().to_string(),
            source,
        })?;
        let mut db = parse_pck_kernel_text(&pck_raw)?;
        let gm_map = parse_gm_kernel_text(&gm_raw)?;
        for (naif_id, gm) in gm_map {
            db.bodies
                .entry(naif_id)
                .and_modify(|b| b.gm_km3_s2 = Some(gm))
                .or_insert(BodyPhysicalConstants {
                    naif_id,
                    radii_km: [0.0; 3],
                    gm_km3_s2: Some(gm),
                    j2: None,
                    j4: None,
                    rotation: None,
                });
        }
        Ok(db)
    }

    pub fn body(&self, naif_id: i32) -> Result<&BodyPhysicalConstants, DataError> {
        self.bodies
            .get(&naif_id)
            .ok_or(DataError::MissingBody { naif_id })
    }

    /// Return system nutation/precession angle polynomials `[a0, a1, a2]` for a body (parent barycenter = `naif_id / 100`).
    pub fn nut_prec_angles_for(&self, naif_id: i32) -> &[[f64; 3]] {
        let sys_id = if naif_id >= 100 { naif_id / 100 } else { naif_id };
        self.system_nut_prec_angles
            .get(&sys_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Parse raw NAIF text kernel `\begindata` assignments into key -> `Vec<f64>`.
fn extract_naif_numeric_assignments(text: &str) -> Result<BTreeMap<String, Vec<f64>>, DataError> {
    let mut in_data = false;
    let mut cleaned = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("\\begindata") {
            in_data = true;
            continue;
        }
        if trimmed.eq_ignore_ascii_case("\\begintext") {
            in_data = false;
            continue;
        }
        if in_data && !trimmed.is_empty() {
            cleaned.push_str(trimmed);
            cleaned.push(' ');
        }
    }

    let mut map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let bytes = cleaned.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        // Read key up to '=' or '+=' (NAIF SPICE: '=' replaces previous values; '+=' appends!)
        let key_start = i;
        while i < bytes.len()
            && bytes[i] != b'='
            && bytes[i] != b'+'
            && !bytes[i].is_ascii_whitespace()
        {
            i += 1;
        }
        let key = cleaned[key_start..i].trim().to_string();
        let mut is_append = false;
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'+') {
            if bytes[i] == b'+' {
                is_append = true;
            }
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let val_str = if bytes[i] == b'(' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b')' {
                i += 1;
            }
            let slice = &cleaned[start..i];
            if i < bytes.len() {
                i += 1;
            }
            slice
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            &cleaned[start..i]
        };

        let mut nums = Vec::new();
        for tok in val_str.split(|ch: char| ch.is_ascii_whitespace() || ch == ',') {
            let t = tok.trim();
            if t.is_empty() || t.starts_with('\'') {
                continue;
            }
            // NAIF uses Fortran 'D' exponent notation (e.g. 1.3271244004193938D+11)
            let normalized = t.replace(['D', 'd'], "E");
            if let Ok(v) = normalized.parse::<f64>() {
                nums.push(v);
            }
        }
        if !key.is_empty() && !nums.is_empty() {
            if is_append {
                map.entry(key).or_default().extend(nums);
            } else {
                map.insert(key, nums);
            }
        }
    }
    Ok(map)
}

/// Parse official NAIF `pck00011.tpc` text content into a `PckDatabase`.
pub fn parse_pck_kernel_text(text: &str) -> Result<PckDatabase, DataError> {
    let assignments = extract_naif_numeric_assignments(text)?;
    let mut db = PckDatabase::default();

    // First pass: capture N0067+ `BODY{sys}_MAX_PHASE_DEGREE` (e.g., Mars system `BODY4_MAX_PHASE_DEGREE = 2`)
    // so `NUT_PREC_ANGLES` uses the exact stride `degree + 1` instead of hardcoding 2!
    let mut max_phase_degree: BTreeMap<i32, usize> = BTreeMap::new();
    for (key, vals) in &assignments {
        if let Some(rest) = key.strip_prefix("BODY")
            && let Some((id_str, "MAX_PHASE_DEGREE")) = rest.split_once('_')
            && let Ok(sys_id) = id_str.parse::<i32>()
            && let Some(&deg) = vals.first()
        {
            let d = (deg.round() as isize).clamp(1, 2) as usize;
            max_phase_degree.insert(sys_id, d);
        }
    }

    for (key, vals) in &assignments {
        let Some(rest) = key.strip_prefix("BODY") else {
            continue;
        };
        let Some((id_str, field)) = rest.split_once('_') else {
            continue;
        };
        let Ok(naif_id) = id_str.parse::<i32>() else {
            continue;
        };

        if field == "NUT_PREC_ANGLES" {
            let degree = max_phase_degree.get(&naif_id).copied().unwrap_or(1);
            let stride = degree + 1;
            let mut polys = Vec::with_capacity(vals.len() / stride);
            for chunk in vals.chunks_exact(stride) {
                let a0 = chunk[0];
                let a1 = chunk[1];
                let a2 = if stride >= 3 { chunk[2] } else { 0.0 };
                polys.push([a0, a1, a2]);
            }
            db.system_nut_prec_angles.insert(naif_id, polys);
            continue;
        }

        let entry = db.bodies.entry(naif_id).or_insert(BodyPhysicalConstants {
            naif_id,
            radii_km: [0.0; 3],
            gm_km3_s2: None,
            j2: None,
            j4: None,
            rotation: None,
        });

        match field {
            "RADII" if vals.len() >= 3 => {
                entry.radii_km = [vals[0], vals[1], vals[2]];
            }
            "GM" if !vals.is_empty() => {
                entry.gm_km3_s2 = Some(vals[0]);
            }
            "POLE_RA" => {
                let rot = entry.rotation.get_or_insert_with(empty_rotation);
                rot.pole_ra_deg = [
                    vals.first().copied().unwrap_or(0.0),
                    vals.get(1).copied().unwrap_or(0.0),
                    vals.get(2).copied().unwrap_or(0.0),
                ];
            }
            "POLE_DEC" => {
                let rot = entry.rotation.get_or_insert_with(empty_rotation);
                rot.pole_dec_deg = [
                    vals.first().copied().unwrap_or(0.0),
                    vals.get(1).copied().unwrap_or(0.0),
                    vals.get(2).copied().unwrap_or(0.0),
                ];
            }
            "PM" => {
                let rot = entry.rotation.get_or_insert_with(empty_rotation);
                rot.pm_deg = [
                    vals.first().copied().unwrap_or(0.0),
                    vals.get(1).copied().unwrap_or(0.0),
                    vals.get(2).copied().unwrap_or(0.0),
                ];
            }
            "NUT_PREC_RA" => {
                let rot = entry.rotation.get_or_insert_with(empty_rotation);
                rot.nut_prec_ra_deg = vals.clone();
            }
            "NUT_PREC_DEC" => {
                let rot = entry.rotation.get_or_insert_with(empty_rotation);
                rot.nut_prec_dec_deg = vals.clone();
            }
            "NUT_PREC_PM" => {
                let rot = entry.rotation.get_or_insert_with(empty_rotation);
                rot.nut_prec_pm_deg = vals.clone();
            }
            "J2" if !vals.is_empty() => {
                entry.j2 = Some(vals[0]);
            }
            "J4" if !vals.is_empty() => {
                entry.j4 = Some(vals[0]);
            }
            _ => {}
        }
    }

    if db.bodies.is_empty() {
        return Err(DataError::ParseError {
            context: "pck00011.tpc".into(),
            detail: "no BODY*_RADII / BODY*_PM entries found in kernel".into(),
        });
    }
    Ok(db)
}

/// Parse official NAIF `gm_de440.tpc` text content into `naif_id -> GM (km^3/s^2)`.
pub fn parse_gm_kernel_text(text: &str) -> Result<BTreeMap<i32, f64>, DataError> {
    let assignments = extract_naif_numeric_assignments(text)?;
    let mut out = BTreeMap::new();
    for (key, vals) in assignments {
        if let Some(rest) = key.strip_prefix("BODY")
            && let Some((id_str, "GM")) = rest.split_once('_')
            && let Ok(naif_id) = id_str.parse::<i32>()
            && let Some(&gm) = vals.first()
        {
            out.insert(naif_id, gm);
        }
    }
    if out.is_empty() {
        return Err(DataError::ParseError {
            context: "gm_de440.tpc".into(),
            detail: "no BODY*_GM entries found in kernel".into(),
        });
    }
    Ok(out)
}

fn empty_rotation() -> IauRotationModel {
    IauRotationModel {
        pole_ra_deg: [0.0; 3],
        pole_dec_deg: [0.0; 3],
        pm_deg: [0.0; 3],
        nut_prec_ra_deg: Vec::new(),
        nut_prec_dec_deg: Vec::new(),
        nut_prec_pm_deg: Vec::new(),
    }
}

fn rot_x(a: f64) -> [[f64; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]
}

fn rot_z(a: f64) -> [[f64; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}
