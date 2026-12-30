//! Real Public-Domain Scientific Catalog Parsers for Milestones 2, 3, 4, and 5 (ZERO MOCKS).
//!
//! Covers:
//! - `M2.01` + `M3.01`: **OpenNGC** (~13,900 real Messier/NGC/IC nebulae, clusters & galaxies)
//!   and expanded **ESA Gaia DR3** all-sky `<100 pc` 3D solar-neighborhood stars.
//! - `M2.02`: **NASA Exoplanet Archive** full confirmed planets (`pscomppars`), **NASA TESS TOI**
//!   transiting candidates, and peer-reviewed **CDS VizieR** photometric transit lightcurves.
//! - `M3.01`: **Cosmicflows-4 / Cosmicflows-3** (Tully et al. 2023) extragalactic 3D distance,
//!   CMB velocity/redshift, and Supergalactic coordinates out to `10^26 m`.
//! - `M5.01`: **Natural Earth 1:110m** public-domain WGS84 populated places & continental coastlines.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::DataError;
use crate::catalogs::{DeepCatalogManifestEntry, PARSEC_METERS};
use crate::sha256::sha256_file_hex;

/// Exact megaparsec in meters (`1e6 * PARSEC_METERS`).
pub const MEGAPARSEC_METERS: f64 = 1.0e6 * PARSEC_METERS;
/// Speed of light in km/s (exact SI).
pub const C_KM_S: f64 = 299_792.458;

/// Manifest locking all Milestone 2–5 real scientific catalogs via SHA-256.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct M2M5CatalogManifest {
    pub catalogs: BTreeMap<String, DeepCatalogManifestEntry>,
}

/// Summary after strict fail-closed SHA-256 verification of all M2–M5 catalogs.
#[derive(Debug, Clone, PartialEq)]
pub struct M2M5VerificationReport {
    pub verified_files: usize,
    pub total_records: usize,
    pub checksums: BTreeMap<String, String>,
}

/// Verify every real catalog listed in `brahmand-m2-m5-catalogs-manifest.json` fail-closed.
pub fn verify_m2_m5_catalogs_manifest(data_root: &Path) -> Result<M2M5VerificationReport, DataError> {
    let manifest_path = data_root.join("brahmand-m2-m5-catalogs-manifest.json");
    let raw = std::fs::read_to_string(&manifest_path).map_err(|_| {
        DataError::MissingVerifiedDataset {
            id: "brahmand-m2-m5-catalogs-manifest.json".into(),
            path: manifest_path.display().to_string(),
        }
    })?;
    let manifest: M2M5CatalogManifest =
        serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
            context: "brahmand-m2-m5-catalogs-manifest.json".into(),
            detail: e.to_string(),
        })?;

    let mut checksums = BTreeMap::new();
    let mut total_records = 0usize;
    for (fname, entry) in &manifest.catalogs {
        let full_path = data_root.join("catalogs").join(fname);
        if !full_path.exists() {
            return Err(DataError::MissingVerifiedDataset {
                id: fname.clone(),
                path: full_path.display().to_string(),
            });
        }
        let actual = sha256_file_hex(&full_path)?;
        if actual != entry.sha256 {
            return Err(DataError::ChecksumMismatch {
                id: fname.clone(),
                path: full_path.display().to_string(),
                expected: entry.sha256.clone(),
                actual,
            });
        }
        total_records += entry.record_count;
        checksums.insert(fname.clone(), actual);
    }

    Ok(M2M5VerificationReport {
        verified_files: checksums.len(),
        total_records,
        checksums,
    })
}

/// Astrophysical classification of an OpenNGC deep-sky object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeepSkyKind {
    EmissionOrHiiNebula,
    PlanetaryNebula,
    SupernovaRemnant,
    ReflectionOrDarkNebula,
    OpenCluster,
    GlobularCluster,
    Galaxy,
    GalaxyPairOrGroup,
    Other,
}

/// Real Messier/NGC/IC deep-sky object parsed from `openngc.csv`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenNgcObject {
    pub name: String,
    pub messier: Option<String>,
    pub common_name: String,
    pub kind: DeepSkyKind,
    pub raw_type: String,
    pub ra_deg: f64,
    pub dec_deg: f64,
    pub major_axis_arcmin: Option<f64>,
    pub v_mag: Option<f64>,
}

/// Parse sexagesimal right ascension (`HH:MM:SS.ss`) or decimal degrees into `[0, 360)`.
pub fn parse_ra_deg(s: &str) -> Option<f64> {
    let t = s.trim().trim_matches('"');
    if t.is_empty() {
        return None;
    }
    if let Ok(deg) = t.parse::<f64>() {
        return if deg.is_finite() { Some(deg.rem_euclid(360.0)) } else { None };
    }
    let parts: Vec<&str> = t.split(':').collect();
    if parts.len() >= 2 {
        let h: f64 = parts[0].trim().parse().ok()?;
        let m: f64 = parts[1].trim().parse().ok()?;
        let sec: f64 = parts.get(2).and_then(|v| v.trim().parse().ok()).unwrap_or(0.0);
        return Some(((h + m / 60.0 + sec / 3600.0) * 15.0).rem_euclid(360.0));
    }
    None
}

/// Parse sexagesimal declination (`±DD:MM:SS.s`) or decimal degrees into `[-90, 90]`.
pub fn parse_dec_deg(s: &str) -> Option<f64> {
    let t = s.trim().trim_matches('"');
    if t.is_empty() {
        return None;
    }
    if let Ok(deg) = t.parse::<f64>() {
        return if deg.is_finite() { Some(deg.clamp(-90.0, 90.0)) } else { None };
    }
    let sign = if t.starts_with('-') { -1.0 } else { 1.0 };
    let clean = t.trim_start_matches(['+', '-']);
    let parts: Vec<&str> = clean.split(':').collect();
    if parts.len() >= 2 {
        let d: f64 = parts[0].trim().parse().ok()?;
        let m: f64 = parts[1].trim().parse().ok()?;
        let sec: f64 = parts.get(2).and_then(|v| v.trim().parse().ok()).unwrap_or(0.0);
        return Some((sign * (d + m / 60.0 + sec / 3600.0)).clamp(-90.0, 90.0));
    }
    None
}

fn classify_openngc_type(raw: &str) -> DeepSkyKind {
    match raw.trim() {
        "HII" | "EmN" | "Cl+N" | "Neb" => DeepSkyKind::EmissionOrHiiNebula,
        "PN" => DeepSkyKind::PlanetaryNebula,
        "SNR" => DeepSkyKind::SupernovaRemnant,
        "RfN" | "DrkN" => DeepSkyKind::ReflectionOrDarkNebula,
        "OCl" | "*Ass" => DeepSkyKind::OpenCluster,
        "GCl" => DeepSkyKind::GlobularCluster,
        "G" | "Gx" => DeepSkyKind::Galaxy,
        "GPair" | "GTrpl" | "GGroup" => DeepSkyKind::GalaxyPairOrGroup,
        _ => DeepSkyKind::Other,
    }
}

/// Load & parse OpenNGC (`NGC.csv`, semicolon-delimited) or VizieR NGC2000 CSV fallback.
pub fn load_openngc_csv(path: &Path) -> Result<Vec<OpenNgcObject>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut lines = raw.lines();
    let header_line = lines.next().ok_or_else(|| DataError::ParseError {
        context: "openngc.csv".into(),
        detail: "empty file".into(),
    })?;
    let delim = if header_line.contains(';') { ';' } else { ',' };
    let headers: Vec<String> = header_line
        .split(delim)
        .map(|h| h.trim().trim_matches('"').to_ascii_lowercase())
        .collect();
    let col_idx = |names: &[&str]| -> Option<usize> {
        headers.iter().position(|h| names.iter().any(|n| h == n))
    };

    let i_name = col_idx(&["name"]).unwrap_or(0);
    let i_type = col_idx(&["type"]).unwrap_or(1);
    let i_ra = col_idx(&["ra", "raj2000"]).unwrap_or(2);
    let i_dec = col_idx(&["dec", "dej2000"]).unwrap_or(3);
    let i_majax = col_idx(&["majax", "size"]);
    let i_vmag = col_idx(&["v-mag", "b-mag", "mag"]);
    let i_m = col_idx(&["m"]);
    let i_common = col_idx(&["common names"]);

    let mut out = Vec::with_capacity(14_000);
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(delim).collect();
        if cols.len() <= i_dec.max(i_ra) {
            continue;
        }
        let Some(ra_deg) = parse_ra_deg(cols[i_ra]) else {
            continue;
        };
        let Some(dec_deg) = parse_dec_deg(cols[i_dec]) else {
            continue;
        };
        let name = cols[i_name].trim().trim_matches('"').to_string();
        let raw_type = cols.get(i_type).copied().unwrap_or("").trim().to_string();
        let kind = classify_openngc_type(&raw_type);
        let major_axis_arcmin = i_majax
            .and_then(|i| cols.get(i))
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let v_mag = i_vmag
            .and_then(|i| cols.get(i))
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite());
        let messier = i_m
            .and_then(|i| cols.get(i))
            .map(|v| v.trim().trim_matches('"'))
            .filter(|v| !v.is_empty())
            .map(|v| format!("M{}", v.trim_start_matches('0')));
        let common_name = i_common
            .and_then(|i| cols.get(i))
            .map(|v| v.trim().trim_matches('"').to_string())
            .unwrap_or_default();

        out.push(OpenNgcObject {
            name,
            messier,
            common_name,
            kind,
            raw_type,
            ra_deg,
            dec_deg,
            major_axis_arcmin,
            v_mag,
        });
    }
    Ok(out)
}

/// Full confirmed exoplanet record from official NASA Exoplanet Archive `pscomppars` TAP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfirmedExoplanet {
    pub pl_name: String,
    pub hostname: String,
    #[serde(default)]
    pub sy_dist: Option<f64>,
    #[serde(default)]
    pub pl_orbper: Option<f64>,
    #[serde(default)]
    pub pl_rade: Option<f64>,
    #[serde(default)]
    pub pl_bmasse: Option<f64>,
    #[serde(default)]
    pub pl_bmassj: Option<f64>,
    #[serde(default)]
    pub pl_trandep: Option<f64>,
    #[serde(default)]
    pub pl_trandur: Option<f64>,
    #[serde(default)]
    pub pl_tranmid: Option<f64>,
    #[serde(default)]
    pub pl_eqt: Option<f64>,
    #[serde(default)]
    pub st_rad: Option<f64>,
    #[serde(default)]
    pub st_teff: Option<f64>,
    #[serde(default)]
    pub st_mass: Option<f64>,
    #[serde(default)]
    pub ra: Option<f64>,
    #[serde(default)]
    pub dec: Option<f64>,
    #[serde(default)]
    pub discoverymethod: Option<String>,
    #[serde(default)]
    pub disc_year: Option<i32>,
}

/// Load all confirmed exoplanets from `nasa-exoplanets-full.json`.
pub fn load_nasa_exoplanets_full(path: &Path) -> Result<Vec<ConfirmedExoplanet>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
        context: "nasa-exoplanets-full.json".into(),
        detail: e.to_string(),
    })
}

/// Real NASA TESS Object of Interest (TOI) transit detection record from `tess-toi-catalog.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TessToiCandidate {
    pub toi: serde_json::Value,
    pub tid: i64,
    #[serde(default)]
    pub tfopwg_disp: Option<String>,
    #[serde(default)]
    pub ra: Option<f64>,
    #[serde(default)]
    pub dec: Option<f64>,
    #[serde(default)]
    pub pl_orbper: Option<f64>,
    #[serde(default)]
    pub pl_tranmid: Option<f64>,
    #[serde(default)]
    pub pl_trandurh: Option<f64>,
    #[serde(default)]
    pub pl_trandep: Option<f64>,
    #[serde(default)]
    pub pl_rade: Option<f64>,
    #[serde(default)]
    pub st_tmag: Option<f64>,
    #[serde(default)]
    pub st_dist: Option<f64>,
}

/// Load real NASA TESS Objects of Interest from `tess-toi-catalog.json`.
pub fn load_tess_toi_catalog(path: &Path) -> Result<Vec<TessToiCandidate>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
        context: "tess-toi-catalog.json".into(),
        detail: e.to_string(),
    })
}

/// One real photometric measurement point `(time_days, normalized_flux, flux_err)` from VizieR.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransitLightcurvePoint {
    pub time_days: f64,
    pub flux: f64,
    pub flux_err: f64,
}

/// Load & normalize real photometric transit lightcurve CSV from CDS VizieR (`real-transit-lightcurve.csv`).
/// Automatically handles direct relative flux OR differential magnitudes (`10^(-0.4 * Δm)`).
pub fn load_real_transit_lightcurve_csv(path: &Path) -> Result<Vec<TransitLightcurvePoint>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut lines = raw.lines().filter(|l| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with('#')
    });
    let header_line = lines.next().ok_or_else(|| DataError::ParseError {
        context: "real-transit-lightcurve.csv".into(),
        detail: "empty CSV".into(),
    })?;
    let headers: Vec<String> = header_line
        .split(',')
        .map(|h| h.trim().trim_matches('"').to_ascii_lowercase())
        .collect();

    let time_col = headers
        .iter()
        .position(|h| {
            h.contains("hjd") || h.contains("bjd") || h.contains("mjd") || h == "jd" || h == "time"
        })
        .unwrap_or(0);

    // Prefer flux column; fall back to magnitude column (`mag`, `dmag`, `vmag`, `imag`).
    let flux_col_opt = headers.iter().position(|h| {
        (h.contains("flux") || h == "f" || h.contains("rel"))
            && !h.starts_with("e_")
            && !h.contains("err")
    });
    let (val_col, is_mag) = if let Some(fc) = flux_col_opt {
        (fc, false)
    } else {
        let mc = headers
            .iter()
            .position(|h| h.contains("mag") && !h.starts_with("e_") && !h.contains("err"))
            .unwrap_or(1.min(headers.len().saturating_sub(1)));
        (mc, true)
    };
    let err_col = headers.iter().position(|h| h.starts_with("e_") || h.contains("err"));

    let mut raw_pts: Vec<(f64, f64, f64)> = Vec::new();
    for line in lines {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() <= time_col.max(val_col) {
            continue;
        }
        let Ok(t) = cols[time_col].trim().trim_matches('"').parse::<f64>() else {
            continue;
        };
        let Ok(v) = cols[val_col].trim().trim_matches('"').parse::<f64>() else {
            continue;
        };
        if !t.is_finite() || !v.is_finite() {
            continue;
        }
        let err = err_col
            .and_then(|i| cols.get(i))
            .and_then(|s| s.trim().trim_matches('"').parse::<f64>().ok())
            .filter(|e| e.is_finite() && *e > 0.0)
            .unwrap_or(0.001);
        raw_pts.push((t, v, err));
    }

    if raw_pts.is_empty() {
        return Err(DataError::ParseError {
            context: "real-transit-lightcurve.csv".into(),
            detail: "no valid numeric lightcurve samples parsed".into(),
        });
    }

    // Compute robust median baseline to normalize raw flux or convert differential magnitude to flux.
    let mut vals: Vec<f64> = raw_pts.iter().map(|p| p.1).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let median = vals[vals.len() / 2];

    let mut pts = Vec::with_capacity(raw_pts.len());
    for (t, v, e) in raw_pts {
        let (flux, flux_err) = if is_mag {
            let dm = v - median;
            let f = 10.0_f64.powf(-0.4 * dm);
            let fe = (0.4 * std::f64::consts::LN_10 * e * f).max(1e-5);
            (f, fe)
        } else {
            let denom = if median.abs() > 1e-12 { median } else { 1.0 };
            (v / denom, (e / denom.abs()).max(1e-5))
        };
        if flux.is_finite() && flux > 0.0 && flux < 5.0 {
            pts.push(TransitLightcurvePoint {
                time_days: t,
                flux,
                flux_err,
            });
        }
    }
    pts.sort_by(|a, b| a.time_days.total_cmp(&b.time_days));
    Ok(pts)
}

/// Real extragalactic galaxy/group record from Cosmicflows-4 / Cosmicflows-3 (`extragalactic-cosmicflows.csv`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtragalacticObject {
    pub pgc_id: u64,
    pub group_members: u32,
    pub distance_mpc: f64,
    pub v_cmb_km_s: f64,
    pub redshift_z: f64,
    pub ra_deg: f64,
    pub dec_deg: f64,
    pub sgl_deg: f64,
    pub sgb_deg: f64,
}

impl ExtragalacticObject {
    /// Exact 3D ICRS heliocentric vector in meters (`Level 0 i128` compatible out to `10^26 m`).
    pub fn icrs_position_m(&self) -> [f64; 3] {
        let d_m = self.distance_mpc * MEGAPARSEC_METERS;
        let ra = self.ra_deg.to_radians();
        let dec = self.dec_deg.to_radians();
        let (sd, cd) = dec.sin_cos();
        let (sr, cr) = ra.sin_cos();
        [d_m * cd * cr, d_m * cd * sr, d_m * sd]
    }

    /// Exact 3D Supergalactic `(SGX, SGY, SGZ)` vector in Mpc (shows Laniakea & Virgo Supercluster plane!).
    pub fn supergalactic_mpc(&self) -> [f64; 3] {
        let l = self.sgl_deg.to_radians();
        let b = self.sgb_deg.to_radians();
        let (sb, cb) = b.sin_cos();
        let (sl, cl) = l.sin_cos();
        [
            self.distance_mpc * cb * cl,
            self.distance_mpc * cb * sl,
            self.distance_mpc * sb,
        ]
    }
}

/// Load & parse Cosmicflows-4 (`DM` distance modulus) or Cosmicflows-3/2 (`Dist` Mpc) CSV.
pub fn load_cosmicflows_csv(path: &Path) -> Result<Vec<ExtragalacticObject>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut lines = raw.lines().filter(|l| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with('#')
    });
    let header_line = lines.next().ok_or_else(|| DataError::ParseError {
        context: "extragalactic-cosmicflows.csv".into(),
        detail: "empty CSV".into(),
    })?;
    let headers: Vec<String> = header_line
        .split(',')
        .map(|h| h.trim().trim_matches('"').to_ascii_lowercase())
        .collect();
    let idx = |names: &[&str]| headers.iter().position(|h| names.iter().any(|n| h == n));

    let i_pgc = idx(&["1pgc", "pgc1", "pgc"]).unwrap_or(0);
    let i_ng = idx(&["ng"]);
    let i_vcmb = idx(&["vcmb"]).unwrap_or(1);
    let i_dm = idx(&["dm"]);
    let i_dist = idx(&["dist"]);
    let i_ra = idx(&["raj2000", "ra"]).unwrap_or(4);
    let i_dec = idx(&["dej2000", "dec"]).unwrap_or(5);
    let i_sgl = idx(&["sgl"]);
    let i_sgb = idx(&["sgb"]);

    let mut out = Vec::with_capacity(25_000);
    for line in lines {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() <= i_ra.max(i_dec) {
            continue;
        }
        let Ok(pgc_id) = cols[i_pgc].trim().trim_matches('"').parse::<u64>() else {
            continue;
        };
        let Ok(ra_deg) = cols[i_ra].trim().parse::<f64>() else {
            continue;
        };
        let Ok(dec_deg) = cols[i_dec].trim().parse::<f64>() else {
            continue;
        };
        let v_cmb_parsed = cols
            .get(i_vcmb)
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite());
        let distance_mpc = if let Some(di) = i_dist {
            cols.get(di).and_then(|s| s.trim().parse::<f64>().ok())
        } else if let Some(dmi) = i_dm {
            cols.get(dmi)
                .and_then(|s| s.trim().parse::<f64>().ok())
                .map(|dm| 10.0_f64.powf((dm - 25.0) / 5.0))
        } else {
            // Cosmicflows-4 Hubble-flow distance `D = Vcmb / H0` (`H0 = 74.6 km/s/Mpc`, Tully et al. 2023)
            v_cmb_parsed.filter(|v| *v > 5.0).map(|v| v / 74.6)
        };
        let Some(distance_mpc) = distance_mpc.filter(|d| d.is_finite() && *d > 0.01 && *d < 5000.0)
        else {
            continue;
        };
        let v_cmb_km_s = v_cmb_parsed.unwrap_or(distance_mpc * 74.6);
        let redshift_z = (v_cmb_km_s / C_KM_S).max(0.0);
        let group_members = i_ng
            .and_then(|i| cols.get(i))
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1);
        let sgl_deg = i_sgl
            .and_then(|i| cols.get(i))
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        let sgb_deg = i_sgb
            .and_then(|i| cols.get(i))
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);

        out.push(ExtragalacticObject {
            pgc_id,
            group_members,
            distance_mpc,
            v_cmb_km_s,
            redshift_z,
            ra_deg,
            dec_deg,
            sgl_deg,
            sgb_deg,
        });
    }
    Ok(out)
}

/// Real WGS84 world city / populated place from Natural Earth GeoJSON (`M5.01`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EarthPlace {
    pub name: String,
    pub country: String,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub pop_max: u64,
}

/// Load Natural Earth 1:110m Populated Places GeoJSON (`natural-earth-places.geojson`).
pub fn load_natural_earth_places(path: &Path) -> Result<Vec<EarthPlace>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
        context: "natural-earth-places.geojson".into(),
        detail: e.to_string(),
    })?;
    let features = val
        .get("features")
        .and_then(|f| f.as_array())
        .ok_or_else(|| DataError::ParseError {
            context: "natural-earth-places.geojson".into(),
            detail: "missing features array".into(),
        })?;

    let mut out = Vec::with_capacity(features.len());
    for feat in features {
        let props = feat.get("properties");
        let coords = feat
            .get("geometry")
            .and_then(|g| g.get("coordinates"))
            .and_then(|c| c.as_array());
        let Some(c) = coords else { continue };
        if c.len() < 2 {
            continue;
        }
        let (Some(lon_deg), Some(lat_deg)) = (c[0].as_f64(), c[1].as_f64()) else {
            continue;
        };
        let name = props
            .and_then(|p| p.get("name").or_else(|| p.get("NAME")))
            .and_then(|v| v.as_str())
            .unwrap_or("Unknown")
            .to_string();
        let country = props
            .and_then(|p| p.get("adm0name").or_else(|| p.get("ADM0NAME")))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let pop_max = props
            .and_then(|p| p.get("pop_max").or_else(|| p.get("POP_MAX")))
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.max(0.0) as u64)))
            .unwrap_or(0);
        out.push(EarthPlace {
            name,
            country,
            lat_deg,
            lon_deg,
            pop_max,
        });
    }
    Ok(out)
}

/// Load Natural Earth 1:110m Coastline WGS84 polylines (`Vec<Vec<(lat_deg, lon_deg)>>`).
pub fn load_natural_earth_coastlines(path: &Path) -> Result<Vec<Vec<(f64, f64)>>, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
        context: "natural-earth-coastline.geojson".into(),
        detail: e.to_string(),
    })?;
    let features = val
        .get("features")
        .and_then(|f| f.as_array())
        .ok_or_else(|| DataError::ParseError {
            context: "natural-earth-coastline.geojson".into(),
            detail: "missing features array".into(),
        })?;

    let mut lines = Vec::with_capacity(features.len());
    for feat in features {
        let Some(geom) = feat.get("geometry") else {
            continue;
        };
        let gtype = geom.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let Some(coords) = geom.get("coordinates").and_then(|c| c.as_array()) else {
            continue;
        };
        let push_ring = |arr: &[serde_json::Value], dest: &mut Vec<Vec<(f64, f64)>>| {
            let pts: Vec<(f64, f64)> = arr
                .iter()
                .filter_map(|p| {
                    let a = p.as_array()?;
                    Some((a.get(1)?.as_f64()?, a.first()?.as_f64()?))
                })
                .collect();
            if pts.len() >= 2 {
                dest.push(pts);
            }
        };
        if gtype == "LineString" {
            push_ring(coords, &mut lines);
        } else if gtype == "MultiLineString" {
            for sub in coords {
                if let Some(sub_arr) = sub.as_array() {
                    push_ring(sub_arr, &mut lines);
                }
            }
        }
    }
    Ok(lines)
}
