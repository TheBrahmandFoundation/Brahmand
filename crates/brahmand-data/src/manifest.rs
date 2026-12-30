//! Official NASA/JPL/IAU/USGS/ESA Dataset Manifest & SHA-256 Verification Gate.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::{DataError, sha256_file_hex};

/// Authoritative scientific data domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetDomain {
    PlanetaryEphemerisSpk,
    SatelliteEphemerisSpk,
    PlanetaryConstantsPck,
    GravitationalParametersGm,
    SmallBodyCatalogMpcorb,
    StarfieldCatalogGaia,
    RingOpticalDepthPds,
    PlanetaryTextureDem,
}

/// Single authoritative public-domain / open-access scientific dataset entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetEntry {
    pub id: String,
    pub domain: DatasetDomain,
    pub relative_path: String,
    pub source_agency: String,
    pub source_url: String,
    pub license: String,
    /// Required for Milestone 1 core offline startup (`true`) vs optional deep-time/high-res pack (`false`).
    pub required_for_m1_core: bool,
    /// Lowercase 64-hex SHA-256 digest locked upon host fetch verification (`None` only prior to initial host lock).
    pub sha256: Option<String>,
    pub min_bytes: u64,
}

/// Manifest locking all real scientific data files consumed by Brahmand.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfficialDatasetManifest {
    pub schema_version: u32,
    pub milestone: String,
    pub entries: Vec<DatasetEntry>,
}

/// Result of verifying a data directory against an `OfficialDatasetManifest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub verified_required: usize,
    pub verified_optional: usize,
    pub missing_optional: Vec<String>,
}

impl OfficialDatasetManifest {
    /// Load manifest JSON locked by `scripts/fetch-m1-real-datasets-and-crates.sh`.
    pub fn load_from_file(path: &Path) -> Result<Self, DataError> {
        let raw = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.display().to_string(),
            source,
        })?;
        serde_json::from_str(&raw).map_err(|e| DataError::ParseError {
            context: path.display().to_string(),
            detail: e.to_string(),
        })
    }

    /// Resolve an entry's verified file path on disk (fail-closed: refuses missing or tampered files).
    pub fn resolve_verified(&self, data_root: &Path, id: &str) -> Result<PathBuf, DataError> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.id == id)
            .ok_or_else(|| DataError::ParseError {
                context: "manifest".into(),
                detail: format!("unknown dataset id `{id}`"),
            })?;
        let full = data_root.join(&entry.relative_path);
        let meta = std::fs::metadata(&full).map_err(|_| DataError::MissingVerifiedDataset {
            id: entry.id.clone(),
            path: full.display().to_string(),
        })?;
        if meta.len() < entry.min_bytes {
            return Err(DataError::ParseError {
                context: full.display().to_string(),
                detail: format!(
                    "truncated official dataset `{}`: {} B < min {} B",
                    entry.id,
                    meta.len(),
                    entry.min_bytes
                ),
            });
        }
        if let Some(expected) = &entry.sha256 {
            let actual = sha256_file_hex(&full)?;
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(DataError::ChecksumMismatch {
                    id: entry.id.clone(),
                    path: full.display().to_string(),
                    expected: expected.clone(),
                    actual,
                });
            }
        }
        Ok(full)
    }

    /// Verify every required Milestone 1 dataset exists and passes byte-length + SHA-256 verification.
    pub fn verify_directory(&self, data_root: &Path) -> Result<VerificationReport, DataError> {
        let mut verified_required = 0usize;
        let mut verified_optional = 0usize;
        let mut missing_optional = Vec::new();

        for entry in &self.entries {
            match self.resolve_verified(data_root, &entry.id) {
                Ok(_) => {
                    if entry.required_for_m1_core {
                        verified_required += 1;
                    } else {
                        verified_optional += 1;
                    }
                }
                Err(DataError::MissingVerifiedDataset { .. }) if !entry.required_for_m1_core => {
                    missing_optional.push(entry.id.clone());
                }
                Err(err) => return Err(err),
            }
        }

        Ok(VerificationReport {
            verified_required,
            verified_optional,
            missing_optional,
        })
    }
}

/// Canonical Milestone 1 Real-Physics Solar System dataset manifest (official public URLs).
pub fn default_m1_dataset_manifest() -> OfficialDatasetManifest {
    OfficialDatasetManifest {
        schema_version: 1,
        milestone: "M1-Real-Solar-System".into(),
        entries: vec![
            DatasetEntry {
                id: "naif-de440s".into(),
                domain: DatasetDomain::PlanetaryEphemerisSpk,
                relative_path: "naif/de440s.bsp".into(),
                source_agency: "NASA/JPL NAIF".into(),
                source_url: "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp".into(),
                license: "Public Domain (US Gov)".into(),
                required_for_m1_core: true,
                sha256: None,
                min_bytes: 30_000_000,
            },
            DatasetEntry {
                id: "naif-pck00011".into(),
                domain: DatasetDomain::PlanetaryConstantsPck,
                relative_path: "naif/pck00011.tpc".into(),
                source_agency: "NASA/JPL NAIF + IAU WGCCRE".into(),
                source_url: "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc".into(),
                license: "Public Domain (US Gov)".into(),
                required_for_m1_core: true,
                sha256: None,
                min_bytes: 100_000,
            },
            DatasetEntry {
                id: "naif-gm-de440".into(),
                domain: DatasetDomain::GravitationalParametersGm,
                relative_path: "naif/gm_de440.tpc".into(),
                source_agency: "NASA/JPL NAIF".into(),
                source_url: "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc".into(),
                license: "Public Domain (US Gov)".into(),
                required_for_m1_core: true,
                sha256: None,
                min_bytes: 8_000,
            },
            DatasetEntry {
                id: "naif-mar099s".into(),
                domain: DatasetDomain::SatelliteEphemerisSpk,
                relative_path: "naif/satellites/mar099s.bsp".into(),
                source_agency: "NASA/JPL NAIF".into(),
                source_url: "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/mar099s.bsp".into(),
                license: "Public Domain (US Gov)".into(),
                required_for_m1_core: false,
                sha256: None,
                min_bytes: 1_000_000,
            },
            DatasetEntry {
                id: "naif-jup365".into(),
                domain: DatasetDomain::SatelliteEphemerisSpk,
                relative_path: "naif/satellites/jup365.bsp".into(),
                source_agency: "NASA/JPL NAIF".into(),
                source_url: "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/jup365.bsp".into(),
                license: "Public Domain (US Gov)".into(),
                required_for_m1_core: false,
                sha256: None,
                min_bytes: 10_000_000,
            },
            DatasetEntry {
                id: "naif-sat441".into(),
                domain: DatasetDomain::SatelliteEphemerisSpk,
                relative_path: "naif/satellites/sat441.bsp".into(),
                source_agency: "NASA/JPL NAIF".into(),
                source_url: "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/sat441.bsp".into(),
                license: "Public Domain (US Gov)".into(),
                required_for_m1_core: false,
                sha256: None,
                min_bytes: 10_000_000,
            },
            DatasetEntry {
                id: "mpc-mpcorb".into(),
                domain: DatasetDomain::SmallBodyCatalogMpcorb,
                relative_path: "catalogs/MPCORB.DAT.gz".into(),
                source_agency: "IAU Minor Planet Center".into(),
                source_url: "https://minorplanetcenter.net/iau/MPCORB/MPCORB.DAT.gz".into(),
                license: "Open Scientific Data (IAU MPC)".into(),
                required_for_m1_core: false,
                sha256: None,
                min_bytes: 10_000_000,
            },
            DatasetEntry {
                id: "cds-bsc5".into(),
                domain: DatasetDomain::StarfieldCatalogGaia,
                relative_path: "catalogs/bsc5.dat.gz".into(),
                source_agency: "Yale / CDS Strasbourg (Bright Star Catalog 5)".into(),
                source_url: "https://cdsarc.cds.unistra.fr/ftp/V/50/catalog.gz".into(),
                license: "Public Domain Scientific Catalog".into(),
                required_for_m1_core: false,
                sha256: None,
                min_bytes: 100_000,
            },
            DatasetEntry {
                id: "pds-cassini-uvis-ring-tau".into(),
                domain: DatasetDomain::RingOpticalDepthPds,
                relative_path: "rings/cassini_uvis_ring_tau_10km.tab".into(),
                source_agency: "NASA PDS Ring-Moon Systems Node (COUVIS_8001)".into(),
                source_url: "https://pds-rings.seti.org/holdings/volumes/COUVIS_8xxx/COUVIS_8001/data/UVIS_HSP_2005_123_BETCEN_I_TAU10KM.TAB".into(),
                license: "Public Domain (NASA PDS)".into(),
                required_for_m1_core: false,
                sha256: None,
                min_bytes: 10_000,
            },
        ],
    }
}
