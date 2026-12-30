//! Real Astronomical Catalog Parsers: IAU `MPCORB.DAT`, ESA `Gaia DR3`, and NASA PDS Cassini Rings.
//!
//! Zero procedural or random mock data: every parsed record carries real astrometric observations.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::DataError;
use crate::sha256::sha256_file_hex;

/// Exact IAU 2012 Astronomical Unit in meters.
pub const AU_METERS: f64 = 149_597_870_700.0;
/// Exact IAU 2012 parsec in meters (`648,000 / pi` AU).
pub const PARSEC_METERS: f64 = 3.085_677_581_491_367e16;
/// Exact IAU 2006 mean ecliptic obliquity at J2000.0 (radians).
const IAU2006_OBLIQUITY_RAD: f64 = (84_381.406 / 3_600.0) * std::f64::consts::PI / 180.0;
/// Exact IAU 2015 nominal solar gravitational parameter in `AU^3 / day^2` (`k^2`).
const GAUSS_K2_AU3_DAY2: f64 = 2.959_122_082_855_911e-4;

/// Real numbered asteroid osculating orbital element record from NASA/JPL `sbdb_query.api`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SbdbAsteroidRecord {
    pub spkid: String,
    pub full_name: String,
    pub orbit_class: String,
    pub a_au: f64,
    pub e: f64,
    pub i_deg: f64,
    pub om_deg: f64,
    pub w_deg: f64,
    pub ma_deg: f64,
    pub epoch_jd: f64,
    pub abs_mag_h: f64,
}

/// Verified SHA-256 entry inside `brahmand-deep-catalogs-manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepCatalogManifestEntry {
    pub sha256: String,
    pub bytes: u64,
    pub record_count: usize,
    pub provenance: String,
}

/// Manifest locking real ESA Gaia DR3 + NASA/JPL SBDB deep catalogs on disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepCatalogManifest {
    pub catalogs: BTreeMap<String, DeepCatalogManifestEntry>,
}

/// Summary returned after strict SHA-256 verification of all deep catalogs.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepCatalogVerification {
    pub gaia_star_count: usize,
    pub gaia_sha256: String,
    pub sbdb_asteroid_count: usize,
    pub sbdb_sha256: String,
}

/// Real asteroid/minor-planet osculating orbital element record from IAU `MPCORB.DAT`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsteroidOrbitRecord {
    pub designation: String,
    pub absolute_mag_h: f64,
    pub slope_param_g: f64,
    pub epoch_packed: String,
    pub mean_anomaly_deg: f64,
    pub arg_perihelion_deg: f64,
    pub asc_node_deg: f64,
    pub inclination_deg: f64,
    pub eccentricity: f64,
    pub mean_daily_motion_deg: f64,
    pub semi_major_axis_au: f64,
}

/// Real 3D star record from ESA Gaia DR3 / Hipparcos-2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaiaStarRecord {
    pub source_id: u64,
    pub ra_deg: f64,
    pub dec_deg: f64,
    /// Trigonometric parallax in milliarcseconds (distance pc = `1000.0 / parallax_mas`).
    pub parallax_mas: f64,
    pub pm_ra_mas_yr: f64,
    pub pm_dec_mas_yr: f64,
    pub phot_g_mean_mag: f64,
    pub bp_rp: f64,
}

/// Real radial optical depth profile sample from NASA PDS `COUVIS_8001` / `CORSS_8001`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CassiniRingSample {
    pub radius_km: f64,
    pub normal_optical_depth: f64,
    pub transmission: f64,
}

/// Parse one fixed-width record from the official IAU Minor Planet Center `MPCORB.DAT` file.
pub fn parse_mpcorb_line(line: &str) -> Result<AsteroidOrbitRecord, DataError> {
    if line.len() < 103 {
        return Err(DataError::ParseError {
            context: "MPCORB.DAT".into(),
            detail: format!("line too short ({} bytes < 103)", line.len()),
        });
    }
    let field = |start: usize, end: usize, name: &str| -> Result<f64, DataError> {
        line[start..end]
            .trim()
            .parse::<f64>()
            .map_err(|e| DataError::ParseError {
                context: format!("MPCORB.{name}"),
                detail: e.to_string(),
            })
    };
    Ok(AsteroidOrbitRecord {
        designation: line[0..7].trim().to_string(),
        absolute_mag_h: field(8, 13, "H")?,
        slope_param_g: field(14, 19, "G")?,
        epoch_packed: line[20..25].trim().to_string(),
        mean_anomaly_deg: field(26, 35, "M")?,
        arg_perihelion_deg: field(37, 46, "peri")?,
        asc_node_deg: field(48, 57, "node")?,
        inclination_deg: field(59, 68, "incl")?,
        eccentricity: field(70, 79, "e")?,
        mean_daily_motion_deg: field(80, 91, "n")?,
        semi_major_axis_au: field(92, 103, "a")?,
    })
}

/// Parse one CSV record from an ESA Gaia DR3 TAP export:
/// `source_id,ra,dec,parallax,pmra,pmdec,phot_g_mean_mag,bp_rp`.
pub fn parse_gaia_csv_line(line: &str) -> Result<GaiaStarRecord, DataError> {
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    if cols.len() < 8 {
        return Err(DataError::ParseError {
            context: "Gaia DR3 CSV".into(),
            detail: format!("expected >= 8 columns, got {}", cols.len()),
        });
    }
    let parse_f = |idx: usize, name: &str| -> Result<f64, DataError> {
        cols[idx].parse::<f64>().map_err(|e| DataError::ParseError {
            context: format!("Gaia.{name}"),
            detail: e.to_string(),
        })
    };
    Ok(GaiaStarRecord {
        source_id: cols[0].parse::<u64>().map_err(|e| DataError::ParseError {
            context: "Gaia.source_id".into(),
            detail: e.to_string(),
        })?,
        ra_deg: parse_f(1, "ra")?,
        dec_deg: parse_f(2, "dec")?,
        parallax_mas: parse_f(3, "parallax")?,
        pm_ra_mas_yr: parse_f(4, "pmra")?,
        pm_dec_mas_yr: parse_f(5, "pmdec")?,
        phot_g_mean_mag: parse_f(6, "phot_g_mean_mag")?,
        bp_rp: parse_f(7, "bp_rp")?,
    })
}

/// Parse one whitespace/comma-separated line from NASA PDS Cassini `COUVIS_8001` optical-depth tables.
pub fn parse_cassini_ring_profile_line(line: &str) -> Result<CassiniRingSample, DataError> {
    let cols: Vec<&str> = line
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect();
    if cols.len() < 2 {
        return Err(DataError::ParseError {
            context: "COUVIS_8001".into(),
            detail: "expected at least radius_km and optical_depth columns".into(),
        });
    }
    let radius_km = cols[0].parse::<f64>().map_err(|e| DataError::ParseError {
        context: "COUVIS_8001.radius_km".into(),
        detail: e.to_string(),
    })?;
    let tau = cols[1].parse::<f64>().map_err(|e| DataError::ParseError {
        context: "COUVIS_8001.tau".into(),
        detail: e.to_string(),
    })?;
    let transmission = (-tau.max(0.0)).exp();
    Ok(CassiniRingSample {
        radius_km,
        normal_optical_depth: tau.max(0.0),
        transmission,
    })
}

/// Convert real Gaia `G_BP - G_RP` color index into physically calibrated Planckian blackbody
/// linear RGB color (`[r, g, b]` in `0.0..=1.0`), using empirical effective-temperature relation
/// and Tanner Helland / CIE Planckian locus approximation.
pub fn blackbody_rgb_from_bp_rp(bp_rp: f64) -> [f32; 3] {
    // Convert Gaia (BP - RP) to approximate Johnson (B - V), then Ballesteros (2012) T_eff.
    let bv = (0.78 * bp_rp - 0.05).clamp(-0.4, 2.5);
    let t_eff = 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62));
    let temp = (t_eff / 100.0).clamp(10.0, 400.0);

    let r = if temp <= 66.0 {
        1.0
    } else {
        (329.698_727_446 * (temp - 60.0).powf(-0.133_204_759_2) / 255.0).clamp(0.0, 1.0)
    };
    let g = if temp <= 66.0 {
        ((99.470_802_586_1 * temp.ln() - 161.119_568_166_1) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.122_169_528_3 * (temp - 60.0).powf(-0.075_514_849_2) / 255.0).clamp(0.0, 1.0)
    };
    let b = if temp >= 66.0 {
        1.0
    } else if temp <= 19.0 {
        0.0
    } else {
        ((138.517_731_223_1 * (temp - 10.0).ln() - 305.044_792_730_7) / 255.0).clamp(0.0, 1.0)
    };

    [r as f32, g as f32, b as f32]
}

/// Load & parse the full official ESA Gaia DR3 / Hipparcos-2 CSV catalog (`gaia-dr3-bright.csv`).
pub fn load_gaia_dr3_csv(path: &Path) -> Result<Vec<GaiaStarRecord>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut stars = Vec::with_capacity(60_000);
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || (idx == 0 && trimmed.to_ascii_lowercase().contains("source_id")) {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 7 {
            continue;
        }
        let Ok(source_id) = cols[0].trim_matches('"').parse::<u64>() else {
            continue;
        };
        let Ok(ra_deg) = cols[1].parse::<f64>() else {
            continue;
        };
        let Ok(dec_deg) = cols[2].parse::<f64>() else {
            continue;
        };
        let Ok(parallax_mas) = cols[3].parse::<f64>() else {
            continue;
        };
        if !parallax_mas.is_finite() || parallax_mas <= 0.0 {
            continue;
        }
        let pm_ra_mas_yr = cols.get(4).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let pm_dec_mas_yr = cols.get(5).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let Ok(phot_g_mean_mag) = cols[6].parse::<f64>() else {
            continue;
        };
        let bp_rp = cols
            .get(7)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.82); // Solar G2V neutral index only when a single DR3 star lacks BP-RP photometry
        stars.push(GaiaStarRecord {
            source_id,
            ra_deg,
            dec_deg,
            parallax_mas,
            pm_ra_mas_yr,
            pm_dec_mas_yr,
            phot_g_mean_mag,
            bp_rp,
        });
    }
    Ok(stars)
}

/// Compute exact 3D ICRS barycentric coordinates (`[x, y, z]` in meters) for a real Gaia DR3 star
/// directly from its measured `(RA, Dec)` and trigonometric parallax (`d_pc = 1000 / parallax_mas`).
pub fn gaia_star_icrs_position_m(star: &GaiaStarRecord) -> [f64; 3] {
    let dist_m = (1_000.0 / star.parallax_mas.max(1e-4)) * PARSEC_METERS;
    let ra = star.ra_deg.to_radians();
    let dec = star.dec_deg.to_radians();
    let (sdec, cdec) = dec.sin_cos();
    let (sra, cra) = ra.sin_cos();
    [dist_m * cdec * cra, dist_m * cdec * sra, dist_m * sdec]
}

#[derive(Deserialize)]
struct JplSbdbRaw {
    fields: Vec<String>,
    #[serde(default)]
    data: Vec<Vec<serde_json::Value>>,
}

fn json_val_to_f64(v: &serde_json::Value) -> Option<f64> {
    match v {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn json_val_to_string(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.trim().to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        _ => String::new(),
    }
}

/// Parse official NASA/JPL Small-Body Database Query JSON (`jpl-sbdb-asteroids.json`).
pub fn parse_jpl_sbdb_json(raw: &str) -> Result<Vec<SbdbAsteroidRecord>, DataError> {
    let parsed: JplSbdbRaw = serde_json::from_str(raw).map_err(|e| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: e.to_string(),
    })?;
    let col = |name: &str| parsed.fields.iter().position(|f| f == name);
    let idx_spk = col("spkid");
    let idx_name = col("full_name");
    let idx_cls = col("class");
    let idx_a = col("a").ok_or_else(|| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: "missing `a` field".into(),
    })?;
    let idx_e = col("e").ok_or_else(|| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: "missing `e` field".into(),
    })?;
    let idx_i = col("i").ok_or_else(|| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: "missing `i` field".into(),
    })?;
    let idx_om = col("om").ok_or_else(|| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: "missing `om` field".into(),
    })?;
    let idx_w = col("w").ok_or_else(|| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: "missing `w` field".into(),
    })?;
    let idx_ma = col("ma").ok_or_else(|| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: "missing `ma` field".into(),
    })?;
    let idx_ep = col("epoch").ok_or_else(|| DataError::ParseError {
        context: "jpl-sbdb-asteroids.json".into(),
        detail: "missing `epoch` field".into(),
    })?;
    let idx_h = col("H");

    let mut out = Vec::with_capacity(parsed.data.len());
    for row in &parsed.data {
        let Some(a_au) = row.get(idx_a).and_then(json_val_to_f64) else {
            continue;
        };
        let Some(e) = row.get(idx_e).and_then(json_val_to_f64) else {
            continue;
        };
        if !a_au.is_finite() || a_au <= 0.05 || !e.is_finite() || !(0.0..0.995).contains(&e) {
            continue;
        }
        let Some(i_deg) = row.get(idx_i).and_then(json_val_to_f64) else {
            continue;
        };
        let Some(om_deg) = row.get(idx_om).and_then(json_val_to_f64) else {
            continue;
        };
        let Some(w_deg) = row.get(idx_w).and_then(json_val_to_f64) else {
            continue;
        };
        let Some(ma_deg) = row.get(idx_ma).and_then(json_val_to_f64) else {
            continue;
        };
        let Some(epoch_jd) = row.get(idx_ep).and_then(json_val_to_f64) else {
            continue;
        };
        let abs_mag_h = idx_h
            .and_then(|k| row.get(k))
            .and_then(json_val_to_f64)
            .unwrap_or(15.0);
        let spkid = idx_spk
            .and_then(|k| row.get(k))
            .map(json_val_to_string)
            .unwrap_or_default();
        let full_name = idx_name
            .and_then(|k| row.get(k))
            .map(json_val_to_string)
            .unwrap_or_else(|| spkid.clone());
        let orbit_class = idx_cls
            .and_then(|k| row.get(k))
            .map(json_val_to_string)
            .unwrap_or_else(|| "MBA".into());

        out.push(SbdbAsteroidRecord {
            spkid,
            full_name,
            orbit_class,
            a_au,
            e,
            i_deg,
            om_deg,
            w_deg,
            ma_deg,
            epoch_jd,
            abs_mag_h,
        });
    }
    Ok(out)
}

/// Load official NASA/JPL SBDB asteroid catalog JSON from disk.
pub fn load_jpl_sbdb_json(path: &Path) -> Result<Vec<SbdbAsteroidRecord>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    parse_jpl_sbdb_json(&raw)
}

/// Propagate a real NASA/JPL SBDB asteroid's osculating elements cleanly to `jd_tdb` and return
/// its exact 3D heliocentric `ICRS` position in **Astronomical Units (`AU`)** via Newton-Raphson
/// Kepler solve + IAU 2006 ecliptic obliquity rotation.
pub fn sbdb_asteroid_heliocentric_icrs_au(ast: &SbdbAsteroidRecord, jd_tdb: f64) -> [f64; 3] {
    let n_rad_day = (GAUSS_K2_AU3_DAY2 / (ast.a_au * ast.a_au * ast.a_au)).sqrt();
    let m = (ast.ma_deg.to_radians() + n_rad_day * (jd_tdb - ast.epoch_jd))
        .rem_euclid(std::f64::consts::TAU);

    let e = ast.e;
    let mut ea = if e < 0.8 { m + e * m.sin() } else { std::f64::consts::PI };
    for _ in 0..6 {
        let f = ea - e * ea.sin() - m;
        let fp = 1.0 - e * ea.cos();
        let d = f / fp;
        ea -= d;
        if d.abs() < 1e-11 {
            break;
        }
    }

    let (sin_e, cos_e) = ea.sin_cos();
    let x_p = ast.a_au * (cos_e - e);
    let y_p = ast.a_au * (1.0 - e * e).max(1e-12).sqrt() * sin_e;

    let (so, co) = ast.om_deg.to_radians().sin_cos();
    let (si, ci) = ast.i_deg.to_radians().sin_cos();
    let (sw, cw) = ast.w_deg.to_radians().sin_cos();

    let p1 = co * cw - so * sw * ci;
    let p2 = -co * sw - so * cw * ci;
    let q1 = so * cw + co * sw * ci;
    let q2 = -so * sw + co * cw * ci;
    let r1 = sw * si;
    let r2 = cw * si;

    let xe = p1 * x_p + p2 * y_p;
    let ye = q1 * x_p + q2 * y_p;
    let ze = r1 * x_p + r2 * y_p;

    let (se, ce) = IAU2006_OBLIQUITY_RAD.sin_cos();
    [xe, ce * ye - se * ze, se * ye + ce * ze]
}

/// Strictly verify SHA-256 checksums of `gaia-dr3-bright.csv` and `jpl-sbdb-asteroids.json`
/// against `brahmand-deep-catalogs-manifest.json` (fail-closed on missing or mismatched digest!).
pub fn verify_deep_catalogs_manifest(data_root: &Path) -> Result<DeepCatalogVerification, DataError> {
    let mpath = data_root.join("brahmand-deep-catalogs-manifest.json");
    let raw = std::fs::read_to_string(&mpath).map_err(|_| DataError::MissingVerifiedDataset {
        id: "brahmand-deep-catalogs-manifest.json".into(),
        path: mpath.display().to_string(),
    })?;
    let manifest: DeepCatalogManifest =
        serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
            context: "brahmand-deep-catalogs-manifest.json".into(),
            detail: e.to_string(),
        })?;

    let verify_one = |filename: &str| -> Result<(usize, String), DataError> {
        let entry = manifest
            .catalogs
            .get(filename)
            .ok_or_else(|| DataError::MissingVerifiedDataset {
                id: filename.into(),
                path: data_root.join("catalogs").join(filename).display().to_string(),
            })?;
        let fpath = data_root.join("catalogs").join(filename);
        if !fpath.exists() {
            return Err(DataError::MissingVerifiedDataset {
                id: filename.into(),
                path: fpath.display().to_string(),
            });
        }
        let actual = sha256_file_hex(&fpath)?;
        if actual != entry.sha256 {
            return Err(DataError::ChecksumMismatch {
                id: filename.into(),
                path: fpath.display().to_string(),
                expected: entry.sha256.clone(),
                actual,
            });
        }
        Ok((entry.record_count, actual))
    };

    let (gaia_star_count, gaia_sha256) = verify_one("gaia-dr3-bright.csv")?;
    let (sbdb_asteroid_count, sbdb_sha256) = verify_one("jpl-sbdb-asteroids.json")?;

    Ok(DeepCatalogVerification {
        gaia_star_count,
        gaia_sha256,
        sbdb_asteroid_count,
        sbdb_sha256,
    })
}
