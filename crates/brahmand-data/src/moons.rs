//! Authoritative NASA/JPL Planetary Satellite Orbital Elements Catalog (`35` Moons).
//!
//! Loads `data/catalogs/jpl-planetary-moons.json` fetched from NASA/JPL Horizons REST API
//! (`REF_PLANE=FRAME` ICRF J2000 equatorial, `OUT_UNITS=KM-S`) combined with JPL SSD secular
//! nodal/apsidal precession rates and geometric albedos across Mars, Jupiter, Saturn, Uranus,
//! Neptune, and Pluto (zero synthetic or mock orbits!).

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::DataError;

/// One authoritative planetary moon record from NASA/JPL Horizons + JPL SSD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanetaryMoonRecord {
    pub naif_id: i32,
    pub name: String,
    /// Parent planet NAIF barycenter ID (`4=Mars`, `5=Jupiter`, `6=Saturn`, `7=Uranus`, `8=Neptune`, `9=Pluto`).
    pub parent_barycenter_id: i32,
    pub horizons_center: String,
    pub ref_plane: String,
    /// Osculating epoch Julian Date (`TDB`).
    pub epoch_jd: f64,
    /// Semi-major axis in kilometers (`km`).
    pub a_km: f64,
    /// Orbital eccentricity (`0 <= e < 1`).
    pub e: f64,
    /// Inclination to ICRF J2000 equatorial plane (`deg`).
    pub i_deg: f64,
    /// Longitude of ascending node in ICRF J2000 (`deg`).
    pub om_deg: f64,
    /// Argument of periapsis (`deg`).
    pub w_deg: f64,
    /// Mean anomaly at `epoch_jd` (`deg`).
    pub ma_deg: f64,
    /// Sidereal mean motion (`deg/day`).
    pub n_deg_day: f64,
    /// Sidereal orbital period (`days`).
    pub period_days: f64,
    /// Secular ascending-node precession rate (`deg/yr`, JPL SSD).
    #[serde(default)]
    pub d_om_deg_yr: f64,
    /// Secular periapsis precession rate (`deg/yr`, JPL SSD).
    #[serde(default)]
    pub d_w_deg_yr: f64,
    /// True for retrograde irregular/captured satellites (`Triton 801`, `Phoebe 609`).
    #[serde(default)]
    pub retrograde: bool,
    #[serde(default)]
    pub geometric_albedo: f64,
    #[serde(default = "default_moon_rgb")]
    pub surface_rgb: [f32; 3],
    #[serde(default)]
    pub texture_rel_path: Option<String>,
    #[serde(default)]
    pub gm_km3_s2: Option<f64>,
    #[serde(default)]
    pub mean_radius_km: Option<f64>,
    /// Authoritative New Horizons / JPL SSD triaxial radii fallback ONLY for moons absent from `pck00011.tpc` (`902..905`).
    #[serde(default)]
    pub radii_fallback_km: Option<[f64; 3]>,
}

fn default_moon_rgb() -> [f32; 3] {
    [0.72, 0.72, 0.72]
}

/// Complete verified planetary moon catalog (`jpl-planetary-moons.json`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlanetaryMoonCatalog {
    pub schema_version: u32,
    pub generated_utc: String,
    pub provenance: String,
    pub license: String,
    pub moons: Vec<PlanetaryMoonRecord>,
}

impl PlanetaryMoonCatalog {
    pub fn by_naif_id(&self, naif_id: i32) -> Option<&PlanetaryMoonRecord> {
        self.moons.iter().find(|m| m.naif_id == naif_id)
    }

    pub fn moons_of_parent(&self, parent_barycenter_id: i32) -> Vec<&PlanetaryMoonRecord> {
        self.moons
            .iter()
            .filter(|m| m.parent_barycenter_id == parent_barycenter_id)
            .collect()
    }
}

/// Load & parse `data/catalogs/jpl-planetary-moons.json`.
pub fn load_jpl_planetary_moons_json(path: &Path) -> Result<PlanetaryMoonCatalog, DataError> {
    let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.display().to_string(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
        context: "jpl-planetary-moons.json".into(),
        detail: e.to_string(),
    })
}
