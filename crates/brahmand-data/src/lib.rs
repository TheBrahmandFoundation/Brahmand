#![forbid(unsafe_code)]

//! Authoritative Scientific Data Layer for Brahmand (ZERO MOCKS).
//!
//! Enforces strict cryptographic SHA-256 verification for every NASA/JPL NAIF SPK/PCK kernel,
//! IAU Minor Planet Center (`MPCORB.DAT`) asteroid catalog, ESA Gaia DR3 / Hipparcos-2 starfield,
//! NASA PDS Cassini ring optical-depth profile, and NASA/USGS planetary DEM/albedo asset.

pub mod catalogs;
pub mod cosmic_catalogs;
pub mod deep_universe;
pub mod feeds;
pub mod manifest;
pub mod moons;
pub mod pck;
pub mod pqc;
pub mod sha256;
pub mod stars;

pub use catalogs::{
    AsteroidOrbitRecord, CassiniRingSample, DeepCatalogManifest, DeepCatalogManifestEntry,
    DeepCatalogVerification, GaiaStarRecord, PARSEC_METERS, SbdbAsteroidRecord,
    blackbody_rgb_from_bp_rp, gaia_star_icrs_position_m, load_gaia_dr3_csv, load_jpl_sbdb_json,
    parse_cassini_ring_profile_line, parse_gaia_csv_line, parse_jpl_sbdb_json, parse_mpcorb_line,
    sbdb_asteroid_heliocentric_icrs_au, verify_deep_catalogs_manifest,
};
pub use cosmic_catalogs::{
    BlackHoleCatalog, BlackHoleRecord, Build209CatalogManifest, Build209CatalogVerification,
    DeepSpaceMissionCatalog, DeepSpaceMissionRecord, LiveDeepSpaceMissionState, MissionMeshKind,
    MissionOrbitFrame, NamedExtragalacticCatalog, NamedExtragalacticRecord, NebulaCatalog,
    NebulaKind, NebulaRecord, SgrAStarOrbit, load_jpl_deep_space_missions_json,
    load_real_black_holes_json, load_real_nebulae_dust_json, pc_to_m,
    propagate_deep_space_mission_ssb, sample_deep_space_mission_orbit_ssb,
    universal_kepler_propagate, verify_build209_catalogs_manifest,
};
pub use deep_universe::{
    ConfirmedExoplanet, DeepSkyKind, EarthPlace, ExoplanetFilterPreset, ExoplanetHostSystem,
    ExoplanetSystemCatalog, ExtragalacticObject, LY_PER_PARSEC, M2M5CatalogManifest,
    M2M5VerificationReport, MEGAPARSEC_METERS, OpenNgcObject, TessToiCandidate,
    TransitLightcurvePoint, blackbody_rgb_from_teff, exoplanet_kepler_state_at_jd,
    exoplanet_semi_major_axis_au, exoplanet_vis_viva_speed_m_s, load_cosmicflows_csv,
    load_nasa_exoplanets_full, load_natural_earth_coastlines, load_natural_earth_places,
    load_openngc_csv, load_real_transit_lightcurve_csv, load_tess_toi_catalog, parse_dec_deg,
    parse_ra_deg, verify_m2_m5_catalogs_manifest,
};
pub use feeds::{
    AdsbProviderKind, ExoplanetRecord, LiveAircraftRecord, NeoCloseApproachRecord,
    NoaaSolarRegionRecord, RealismLeapVerification, SatelliteOmmRecord, SolarActiveRegionSnapshot,
    latest_solar_disk_regions, parse_celestrak_omm_json, parse_exoplanet_tap_json,
    parse_jpl_cad_json, parse_noaa_solar_regions_json, parse_opensky_states_json,
    parse_readsb_adsb_json, read_cached_feed_file, snodgrass_ulrich_omega_deg_per_day,
    verify_realism_leap_manifest, verify_textures_and_feeds_manifest,
};
pub use manifest::{
    DatasetDomain, DatasetEntry, OfficialDatasetManifest, VerificationReport,
    default_m1_dataset_manifest,
};
pub use moons::{PlanetaryMoonCatalog, PlanetaryMoonRecord, load_jpl_planetary_moons_json};
pub use serde_json;
pub use pck::{
    BodyPhysicalConstants, IauRotationModel, PckDatabase, SurfaceGravityProfile,
    parse_gm_kernel_text, parse_pck_kernel_text,
};
pub use stars::{
    IdentifiedStarCatalog, IdentifiedStarRecord, PC_PER_YR_TO_KM_S, load_hyg_identified_csv,
    teff_from_bv,
};
pub use pqc::{
    AES_256_GCM_KEY_BYTES, AES_256_GCM_NONCE_BYTES, AES_256_GCM_TAG_BYTES,
    BRAHMAND_BACKUP_ENVELOPE_AAD, BRAHMAND_CATALOG_SIG_CONTEXT,
    COMPOSITE_EXPANDED_PRIVATE_KEY_BYTES, COMPOSITE_PUBLIC_KEY_BYTES,
    COMPOSITE_SEED_PRIVATE_KEY_BYTES, COMPOSITE_SIGNATURE_BYTES, COMPOSITE_TRANSCRIPT_PREFIX,
    CompositeEd25519MlDsa87KeyPair, ED25519_PRIVATE_KEY_BYTES, ED25519_PUBLIC_KEY_BYTES,
    ED25519_SIGNATURE_BYTES, HYBRID_ENVELOPE_HEADER_BYTES, HYBRID_ENVELOPE_MAGIC,
    HYBRID_HKDF_INFO_PREFIX, MAX_SIGNATURE_CONTEXT_BYTES, ML_DSA_87_PRIVATE_KEY_BYTES,
    ML_DSA_87_PUBLIC_KEY_BYTES, ML_DSA_87_SEED_BYTES, ML_DSA_87_SIGNATURE_BYTES,
    ML_KEM_1024_CIPHERTEXT_BYTES, ML_KEM_1024_PRIVATE_KEY_BYTES, ML_KEM_1024_PUBLIC_KEY_BYTES,
    ML_KEM_1024_SEED_BYTES, ML_KEM_1024_SHARED_SECRET_BYTES, MlDsa87KeyPair, MlKem1024KeyPair,
    PqcError, build_composite_transcript, build_hybrid_gcm_aad, build_hybrid_hkdf_info,
    constant_time_eq, decapsulate_ml_kem_1024, encapsulate_ml_kem_1024,
    generate_composite_keypair, generate_ml_dsa_87_keypair, generate_ml_dsa_87_seed32,
    generate_ml_kem_1024_keypair, generate_ml_kem_1024_seed64, keygen_composite_from_seed64,
    keygen_ml_dsa_87_from_seed, keygen_ml_kem_1024_from_seed, open_brahmand_backup_envelope,
    open_hybrid_envelope, seal_brahmand_backup_envelope, seal_hybrid_envelope, sha512_bytes,
    sign_catalog_manifest_composite, sign_composite, sign_ml_dsa_87,
    verify_catalog_manifest_composite, verify_composite, verify_ed25519_strict, verify_ml_dsa_87,
};
pub use sha256::{sha256_bytes, sha256_file_hex, sha256_hex};

use thiserror::Error;

/// Typed fail-closed errors for official scientific dataset verification and parsing.
#[derive(Debug, Error)]
pub enum DataError {
    #[error(
        "missing verified official dataset `{id}` at `{path}` — run scripts/fetch-m1-real-datasets-and-crates.sh on host network (zero mock fallbacks permitted)"
    )]
    MissingVerifiedDataset { id: String, path: String },

    #[error(
        "SHA-256 mismatch for official dataset `{id}` at `{path}`: expected `{expected}`, got `{actual}`"
    )]
    ChecksumMismatch {
        id: String,
        path: String,
        expected: String,
        actual: String,
    },

    #[error("failed to parse official scientific data ({context}): {detail}")]
    ParseError { context: String, detail: String },

    #[error("missing required body NAIF ID `{naif_id}` in loaded PCK/GM kernel")]
    MissingBody { naif_id: i32 },

    #[error("I/O error accessing `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}
