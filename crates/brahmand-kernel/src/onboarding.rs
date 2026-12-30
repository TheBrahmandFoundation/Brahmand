//! Wave 33 Visual-First Startup Gate, WhatsApp-Style CNSA 2.0 Encrypted Backup Choice & "What's New"
//! (`brahmand-kernel::onboarding`, `#![forbid(unsafe_code)]`).
//!
//! Shared cross-platform state machine powering macOS, Windows, Linux/Omega OS, iOS, Android,
//! Apple Vision Pro (`visionOS`), Android XR, and Meta Quest with 100% behavioral parity:
//! - **Zero-Flash 3-State Startup Gate:** `FirstRun` (persistent — NEVER auto-dismisses) ->
//!   `UpdateWhatsNew` (shown once per version bump) -> `Ready` (direct to live 1:1 Solar System).
//! - **WhatsApp-Style CNSA 2.0 PQC Backup:** Encrypts observation logs, saved sky locations, custom
//!   time bookmarks, and preferences via `brahmand-data::pqc` (`ML-KEM-1024` + `HKDF-SHA-512` +
//!   `AES-256-GCM` `INNVTKE1` envelope + detached FIPS 204 `ML-DSA-87` signature + `SHA-512`).
//! - **Innvt One Boundary (`2026-12-30`):** `InnvtOneCloudSyncComingSoon` is strictly disabled and
//!   badged `"Coming Soon — Paid Subscription"`. Cross-product `SharedServices` is delivered
//!   exclusively through the `Framework` shared gateway — Brahmand client code NEVER calls
//!   `SharedServices` directly.

use std::path::{Path, PathBuf};

use brahmand_data::pqc::{
    ML_DSA_87_PUBLIC_KEY_BYTES, ML_DSA_87_SEED_BYTES, ML_KEM_1024_PUBLIC_KEY_BYTES,
    ML_KEM_1024_SEED_BYTES, PqcError, constant_time_eq, generate_ml_dsa_87_keypair,
    generate_ml_kem_1024_keypair, keygen_ml_dsa_87_from_seed, keygen_ml_kem_1024_from_seed,
    open_brahmand_backup_envelope, seal_brahmand_backup_envelope, sha512_bytes, sign_ml_dsa_87,
    verify_ml_dsa_87,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current Brahmand application release version string (`Cargo.toml`).
pub const BRAHMAND_APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Canonical FIPS 204 `ML-DSA-87` signature context for Brahmand encrypted user backup bundles.
pub const BRAHMAND_BACKUP_SIG_CONTEXT: &[u8] = b"brahmand-backup-v1";

/// Cipher suite descriptor stamped into every signed CNSA 2.0 backup bundle.
pub const BRAHMAND_BACKUP_CIPHER_SUITE: &str =
    "CNSA-2.0: ML-KEM-1024 + HKDF-SHA-512 + AES-256-GCM (INNVTKE1) + ML-DSA-87";

/// Zero-flash 3-state startup gate resolved synchronously before the first interactive frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StartupGateState {
    /// First launch: persistent visual-first Welcome + WhatsApp-style backup choice (NEVER auto-dismisses).
    FirstRun,
    /// Returning user on a new app version: shown once per version bump.
    UpdateWhatsNew,
    /// Ready: opens directly into the live 1:1 true-scale Solar System.
    Ready,
}

/// Active step inside the persistent First-Run glass overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstRunStep {
    /// Calm visual welcome with 3 crisp highlights and collapsed-by-default Terms/Attribution.
    Welcome,
    /// WhatsApp-style CNSA 2.0 backup destination selector.
    BackupChoice,
}

/// Concise visual highlight card shown in First-Run Welcome and "What's New".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnboardingHighlight {
    pub badge: &'static str,
    pub title: &'static str,
    pub detail: &'static str,
}

/// Three crisp visual highlights for Brahmand's First-Run Welcome card (zero walls of text).
pub const FIRST_RUN_HIGHLIGHTS: &[OnboardingHighlight] = &[
    OnboardingHighlight {
        badge: "1:1 LIVE",
        title: "Live True-Scale Sky & Earth Rotation",
        detail: "IAU 2006/2000A Earth rotation synced to your real location at 1x live UTC.",
    },
    OnboardingHighlight {
        badge: "DEEP TIME",
        title: "Deep-Time Navigation",
        detail: "Scrub from 1919/2024 eclipses across millennia with 3D Gaia proper motion.",
    },
    OnboardingHighlight {
        badge: "LOCAL AI",
        title: "Local-First Ava Astronomy Guide",
        detail: "Grounded in verified [T] real-physics telemetry on-device — zero cloud required.",
    },
];

/// Versioned "What's New" release card shown once per version bump and re-openable from Settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhatsNewRelease {
    pub version: &'static str,
    pub headline: &'static str,
    pub items: &'static [OnboardingHighlight],
}

/// Current release notes displayed in the "What's New" gate and Settings re-entry modal.
pub const CURRENT_WHATS_NEW: WhatsNewRelease = WhatsNewRelease {
    version: BRAHMAND_APP_VERSION,
    headline: "Real-Time Earth Rotation, Quantum-Safe Backups & Standalone Precision",
    items: &[
        OnboardingHighlight {
            badge: "LIVE SKY",
            title: "Exact Live Earth Rotation & Local Sky",
            detail: "Centers Earth on your live location with IAU 2006/2000A day/night lighting and 1x UTC.",
        },
        OnboardingHighlight {
            badge: "CNSA 2.0",
            title: "Quantum-Safe Encrypted Backup Vaults",
            detail: "Protect observation logs, saved sky locations & time bookmarks with ML-KEM-1024 + AES-256-GCM + ML-DSA-87.",
        },
        OnboardingHighlight {
            badge: "APACHE-2.0",
            title: "100% Local-First Scientific Truth",
            detail: "NASA JPL DE440s ephemerides, 40k Gaia DR3 stars & 60k JPL SBDB asteroids run locally on your GPU.",
        },
    ],
};

/// Collapsed-by-default expandable Terms, Privacy & Open Scientific Data Attribution text.
pub const TERMS_PRIVACY_ATTRIBUTION_SUMMARY: &str = "\
License: Brahmand is open-source software under the Apache License 2.0 (TheBrahmandFoundation/Brahmand).\n\
Privacy: 100% local-first. Your live location, observation logs, saved sky sites, and time bookmarks remain strictly on your device or in your chosen CNSA 2.0 encrypted backup destination — zero analytics or background telemetry.\n\
Open Scientific Data Attribution: NASA/JPL NAIF (DE440s, PCK00011, GM_DE440 — Public Domain), NASA/JPL SBDB & CNEOS, NASA Exoplanet Archive & TESS, NASA/USGS planetary maps & PDS Cassini rings, IAU / Minor Planet Center, ESA Gaia DR3 (CC BY-SA 3.0 IGO), OpenNGC, Cosmicflows-4, Natural Earth, and NIST/CODATA 2022.";

/// WhatsApp-style user backup destination choice for CNSA 2.0 encrypted user data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BackupDestinationKind {
    #[default]
    ThisDeviceLocal,
    ICloudDrive,
    GoogleDrive,
    OneDrive,
    CustomFolder,
    /// Clearly badged & disabled until Innvt One launches (delivered strictly via Framework shared gateway).
    InnvtOneCloudSyncComingSoon,
}

impl BackupDestinationKind {
    /// All choices in display order for both First-Run Backup Choice and Settings.
    pub const ALL: &'static [Self] = &[
        Self::ThisDeviceLocal,
        Self::ICloudDrive,
        Self::GoogleDrive,
        Self::OneDrive,
        Self::CustomFolder,
        Self::InnvtOneCloudSyncComingSoon,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::ThisDeviceLocal => "This Device (Local)",
            Self::ICloudDrive => "iCloud Drive",
            Self::GoogleDrive => "Google Drive",
            Self::OneDrive => "OneDrive",
            Self::CustomFolder => "Custom Folder",
            Self::InnvtOneCloudSyncComingSoon => "Innvt One Cloud Sync",
        }
    }

    pub const fn badge(self) -> &'static str {
        match self {
            Self::ThisDeviceLocal => "Local Vault",
            Self::ICloudDrive => "Apple Cloud",
            Self::GoogleDrive => "Google Cloud",
            Self::OneDrive => "Microsoft Cloud",
            Self::CustomFolder => "Custom Path",
            Self::InnvtOneCloudSyncComingSoon => "Coming Soon — Paid Subscription",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::ThisDeviceLocal => "Encrypted CNSA 2.0 vault stored inside your local Brahmand app folder.",
            Self::ICloudDrive => "Saves your encrypted .brahmand-pqc vault inside your iCloud Drive folder.",
            Self::GoogleDrive => "Saves your encrypted .brahmand-pqc vault inside your local Google Drive sync folder.",
            Self::OneDrive => "Saves your encrypted .brahmand-pqc vault inside your local OneDrive folder.",
            Self::CustomFolder => "Choose any local, external SSD, NAS, or synced directory you control.",
            Self::InnvtOneCloudSyncComingSoon => {
                "Optional cross-device Innvt One encrypted sync via Framework gateway (not active yet)."
            }
        }
    }

    /// Fail-closed selectability check: `InnvtOneCloudSyncComingSoon` is strictly disabled.
    pub const fn is_selectable(self) -> bool {
        !matches!(self, Self::InnvtOneCloudSyncComingSoon)
    }

    /// Resolve cross-platform target backup folder on disk (returns `None` for disabled Innvt One).
    pub fn resolve_directory(self, custom_folder: Option<&str>) -> Option<PathBuf> {
        if !self.is_selectable() {
            return None;
        }
        match self {
            Self::ThisDeviceLocal => brahmand_config_dir().map(|d| d.join("backups")),
            Self::ICloudDrive => {
                let home = user_home_dir()?;
                #[cfg(target_os = "macos")]
                {
                    Some(
                        home.join("Library/Mobile Documents/com~apple~CloudDocs/Brahmand Backups"),
                    )
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Some(home.join("iCloudDrive").join("Brahmand Backups"))
                }
            }
            Self::GoogleDrive => {
                let home = user_home_dir()?;
                #[cfg(target_os = "macos")]
                {
                    Some(home.join("Library/CloudStorage/GoogleDrive/My Drive/Brahmand Backups"))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Some(home.join("Google Drive").join("Brahmand Backups"))
                }
            }
            Self::OneDrive => {
                let home = user_home_dir()?;
                #[cfg(target_os = "macos")]
                {
                    Some(home.join("Library/CloudStorage/OneDrive-Personal/Brahmand Backups"))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Some(home.join("OneDrive").join("Brahmand Backups"))
                }
            }
            Self::CustomFolder => custom_folder
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            Self::InnvtOneCloudSyncComingSoon => None,
        }
    }
}

/// User observation log entry protected inside CNSA 2.0 encrypted backups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationLogEntry {
    pub timestamp_utc: String,
    pub body_name: String,
    pub naif_id: i32,
    pub location_name: String,
    pub note: String,
}

/// User saved sky observation location protected inside CNSA 2.0 encrypted backups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedSkyLocation {
    pub name: String,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub elevation_m: f64,
    pub iana_timezone: String,
}

/// User custom astronomical time bookmark protected inside CNSA 2.0 encrypted backups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeBookmark {
    pub label: String,
    pub epoch_utc: String,
    pub target_naif_id: i32,
}

/// Persisted Brahmand Wave 33 onboarding, backup destination, and user observation preferences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrahmandUserPreferences {
    pub schema_version: u32,
    pub onboarding_completed: bool,
    pub terms_acknowledged: bool,
    pub last_seen_whats_new_version: Option<String>,
    pub backup_destination: BackupDestinationKind,
    pub custom_backup_folder: Option<String>,
    pub prefer_dark_theme: bool,
    pub observation_logs: Vec<ObservationLogEntry>,
    pub saved_locations: Vec<SavedSkyLocation>,
    pub time_bookmarks: Vec<TimeBookmark>,
    pub last_backup_utc: Option<String>,
    pub last_backup_sha512_prefix: Option<String>,
}

impl Default for BrahmandUserPreferences {
    fn default() -> Self {
        Self {
            schema_version: 1,
            onboarding_completed: false,
            terms_acknowledged: false,
            last_seen_whats_new_version: None,
            backup_destination: BackupDestinationKind::ThisDeviceLocal,
            custom_backup_folder: None,
            prefer_dark_theme: true,
            observation_logs: Vec::new(),
            saved_locations: Vec::new(),
            time_bookmarks: vec![
                TimeBookmark {
                    label: "2024 Great American Solar Eclipse".into(),
                    epoch_utc: "2024-04-08T18:17:21 UTC".into(),
                    target_naif_id: 399,
                },
                TimeBookmark {
                    label: "1919 Eddington GR Solar Eclipse".into(),
                    epoch_utc: "1919-05-29T13:08:55 UTC".into(),
                    target_naif_id: 399,
                },
            ],
            last_backup_utc: None,
            last_backup_sha512_prefix: None,
        }
    }
}

impl BrahmandUserPreferences {
    /// Resolve the Zero-Flash 3-State Startup Gate deterministically from persisted preferences.
    pub fn resolve_startup_gate(&self, current_version: &str) -> StartupGateState {
        if !self.onboarding_completed {
            StartupGateState::FirstRun
        } else if self.last_seen_whats_new_version.as_deref() != Some(current_version) {
            StartupGateState::UpdateWhatsNew
        } else {
            StartupGateState::Ready
        }
    }

    /// Safely apply a user-selected backup destination, rejecting disabled choices fail-closed.
    pub fn set_backup_destination(
        &mut self,
        destination: BackupDestinationKind,
        custom_folder: Option<String>,
    ) -> Result<(), BackupError> {
        if !destination.is_selectable() {
            return Err(BackupError::DestinationDisabled(destination.label()));
        }
        if destination == BackupDestinationKind::CustomFolder {
            let valid = custom_folder
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            if !valid {
                return Err(BackupError::MissingCustomFolder);
            }
            self.custom_backup_folder = custom_folder.map(|s| s.trim().to_string());
        }
        self.backup_destination = destination;
        Ok(())
    }

    /// Complete the persistent First-Run flow atomically (records version so "What's New" won't
    /// double-prompt on the exact same launch version!).
    pub fn complete_first_run(
        &mut self,
        destination: BackupDestinationKind,
        custom_folder: Option<String>,
        current_version: &str,
    ) -> Result<(), BackupError> {
        self.set_backup_destination(destination, custom_folder)?;
        self.onboarding_completed = true;
        self.terms_acknowledged = true;
        self.last_seen_whats_new_version = Some(current_version.to_string());
        Ok(())
    }

    /// Acknowledge the current version's "What's New" screen so subsequent launches go straight to `Ready`.
    pub fn acknowledge_whats_new(&mut self, current_version: &str) {
        self.last_seen_whats_new_version = Some(current_version.to_string());
    }
}

/// Typed errors for CNSA 2.0 encrypted backup creation, persistence, and verification.
#[derive(Debug, Error)]
pub enum BackupError {
    #[error("backup destination `{0}` is currently disabled (Coming Soon)")]
    DestinationDisabled(&'static str),

    #[error("custom backup folder path must not be empty")]
    MissingCustomFolder,

    #[error("could not resolve target backup directory for destination `{0}`")]
    UnavailableDirectory(&'static str),

    #[error("CNSA 2.0 PQC error: {0}")]
    Pqc(#[from] PqcError),

    #[error("backup integrity failed: SHA-512 digest mismatch")]
    DigestMismatch,

    #[error("backup signature failed: FIPS 204 ML-DSA-87 verification rejected bundle")]
    SignatureInvalid,

    #[error("hex decoding failed: {0}")]
    InvalidHex(&'static str),

    #[error("JSON serialization error: {0}")]
    Json(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Self-contained CNSA 2.0 encrypted + ML-DSA-87 signed user backup vault file (`.brahmand-pqc.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedPqcBackupBundle {
    pub schema_version: u32,
    pub app_version: String,
    pub cipher_suite: String,
    pub destination: BackupDestinationKind,
    pub created_utc: String,
    /// Hex-encoded `INNVTKE1` hybrid envelope (`ML-KEM-1024 + HKDF-SHA-512 + AES-256-GCM`).
    pub envelope_hex: String,
    /// Hex-encoded `SHA-512` digest over raw `INNVTKE1` envelope bytes.
    pub envelope_sha512_hex: String,
    /// Hex-encoded detached FIPS 204 `ML-DSA-87` signature over raw `INNVTKE1` envelope bytes
    /// under context `b"brahmand-backup-v1"`.
    pub ml_dsa_87_sig_hex: String,
}

/// Device-local CNSA 2.0 backup key seeds (`ML-KEM-1024` 64-byte seed + `ML-DSA-87` 32-byte seed)
/// persisted exclusively inside the local OS user config directory (NEVER inside any repository).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalPqcBackupIdentity {
    pub schema_version: u32,
    pub ml_kem_1024_public_key_hex: String,
    pub ml_kem_1024_seed_hex: String,
    pub ml_dsa_87_public_key_hex: String,
    pub ml_dsa_87_seed_hex: String,
}

impl LocalPqcBackupIdentity {
    /// Generate a fresh device-local CNSA 2.0 (`ML-KEM-1024` + `ML-DSA-87`) identity.
    pub fn generate() -> Result<Self, BackupError> {
        let kem = generate_ml_kem_1024_keypair()?;
        let dsa = generate_ml_dsa_87_keypair()?;
        let kem_seed = kem.seed().ok_or(PqcError::KeyOperationFailed("missing ML-KEM seed"))?;
        let dsa_seed = dsa.seed().ok_or(PqcError::KeyOperationFailed("missing ML-DSA seed"))?;
        Ok(Self {
            schema_version: 1,
            ml_kem_1024_public_key_hex: encode_hex(kem.public_key()),
            ml_kem_1024_seed_hex: encode_hex(kem_seed),
            ml_dsa_87_public_key_hex: encode_hex(dsa.public_key()),
            ml_dsa_87_seed_hex: encode_hex(dsa_seed),
        })
    }

    pub fn kem_public_key(&self) -> Result<Vec<u8>, BackupError> {
        let bytes = decode_hex(&self.ml_kem_1024_public_key_hex)?;
        if bytes.len() != ML_KEM_1024_PUBLIC_KEY_BYTES {
            return Err(BackupError::Pqc(PqcError::InvalidKeyLength {
                expected: "1568",
                actual: bytes.len(),
            }));
        }
        Ok(bytes)
    }

    pub fn kem_seed(&self) -> Result<Vec<u8>, BackupError> {
        let bytes = decode_hex(&self.ml_kem_1024_seed_hex)?;
        if bytes.len() != ML_KEM_1024_SEED_BYTES {
            return Err(BackupError::Pqc(PqcError::InvalidKeyLength {
                expected: "64",
                actual: bytes.len(),
            }));
        }
        let _ = keygen_ml_kem_1024_from_seed(&bytes)?;
        Ok(bytes)
    }

    pub fn dsa_public_key(&self) -> Result<Vec<u8>, BackupError> {
        let bytes = decode_hex(&self.ml_dsa_87_public_key_hex)?;
        if bytes.len() != ML_DSA_87_PUBLIC_KEY_BYTES {
            return Err(BackupError::Pqc(PqcError::InvalidKeyLength {
                expected: "2592",
                actual: bytes.len(),
            }));
        }
        Ok(bytes)
    }

    pub fn dsa_seed(&self) -> Result<Vec<u8>, BackupError> {
        let bytes = decode_hex(&self.ml_dsa_87_seed_hex)?;
        if bytes.len() != ML_DSA_87_SEED_BYTES {
            return Err(BackupError::Pqc(PqcError::InvalidKeyLength {
                expected: "32",
                actual: bytes.len(),
            }));
        }
        let _ = keygen_ml_dsa_87_from_seed(&bytes)?;
        Ok(bytes)
    }
}

/// Seal and sign `prefs` into a self-contained CNSA 2.0 (`ML-KEM-1024` + `AES-256-GCM` + `ML-DSA-87`)
/// backup bundle.
pub fn create_pqc_encrypted_backup(
    prefs: &BrahmandUserPreferences,
    kem_public_key: &[u8],
    dsa_private_key: &[u8],
    created_utc: impl Into<String>,
) -> Result<SignedPqcBackupBundle, BackupError> {
    if !prefs.backup_destination.is_selectable() {
        return Err(BackupError::DestinationDisabled(
            prefs.backup_destination.label(),
        ));
    }
    let plaintext = brahmand_data::serde_json::to_vec(prefs)
        .map_err(|e| BackupError::Json(e.to_string()))?;
    let envelope = seal_brahmand_backup_envelope(kem_public_key, &plaintext)?;
    let digest = sha512_bytes(&envelope);
    let sig = sign_ml_dsa_87(dsa_private_key, &envelope, BRAHMAND_BACKUP_SIG_CONTEXT)?;

    Ok(SignedPqcBackupBundle {
        schema_version: 1,
        app_version: BRAHMAND_APP_VERSION.to_string(),
        cipher_suite: BRAHMAND_BACKUP_CIPHER_SUITE.to_string(),
        destination: prefs.backup_destination,
        created_utc: created_utc.into(),
        envelope_hex: encode_hex(&envelope),
        envelope_sha512_hex: encode_hex(&digest),
        ml_dsa_87_sig_hex: encode_hex(&sig),
    })
}

/// Fail-closed verify (`SHA-512` + FIPS 204 `ML-DSA-87`) and decrypt (`INNVTKE1` `ML-KEM-1024` +
/// `AES-256-GCM`) a [`SignedPqcBackupBundle`] back into [`BrahmandUserPreferences`].
pub fn verify_and_restore_pqc_backup(
    bundle: &SignedPqcBackupBundle,
    kem_private_key: &[u8],
    dsa_public_key: &[u8],
) -> Result<BrahmandUserPreferences, BackupError> {
    let envelope = decode_hex(&bundle.envelope_hex)?;
    let expected_digest = decode_hex(&bundle.envelope_sha512_hex)?;
    let actual_digest = sha512_bytes(&envelope);
    if !constant_time_eq(&actual_digest, &expected_digest) {
        return Err(BackupError::DigestMismatch);
    }

    let sig = decode_hex(&bundle.ml_dsa_87_sig_hex)?;
    if !verify_ml_dsa_87(dsa_public_key, &envelope, &sig, BRAHMAND_BACKUP_SIG_CONTEXT) {
        return Err(BackupError::SignatureInvalid);
    }

    let plaintext = open_brahmand_backup_envelope(kem_private_key, &envelope)?;
    brahmand_data::serde_json::from_slice(&plaintext).map_err(|e| BackupError::Json(e.to_string()))
}

/// Cross-platform Brahmand user config directory (respects `BRAHMAND_CONFIG_DIR` for hermetic tests).
pub fn brahmand_config_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("BRAHMAND_CONFIG_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return Some(PathBuf::from(home).join("Library/Application Support/Brahmand"));
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return Some(PathBuf::from(appdata).join("Brahmand"));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("brahmand"));
    }
    user_home_dir().map(|h| h.join(".config/brahmand"))
}

fn user_home_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("USERPROFILE")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
}

/// Path to persisted Wave 33 preferences (`preferences.json`).
pub fn brahmand_preferences_path() -> Option<PathBuf> {
    brahmand_config_dir().map(|d| d.join("preferences.json"))
}

/// Load persisted preferences synchronously before frame 1 (returns default `FirstRun` if absent).
pub fn load_user_preferences() -> BrahmandUserPreferences {
    let Some(path) = brahmand_preferences_path() else {
        return BrahmandUserPreferences::default();
    };
    load_user_preferences_from(&path).unwrap_or_default()
}

pub fn load_user_preferences_from(path: &Path) -> Option<BrahmandUserPreferences> {
    let raw = std::fs::read_to_string(path).ok()?;
    brahmand_data::serde_json::from_str(&raw).ok()
}

pub fn save_user_preferences(prefs: &BrahmandUserPreferences) -> Result<(), BackupError> {
    let Some(path) = brahmand_preferences_path() else {
        return Ok(());
    };
    save_user_preferences_to(&path, prefs)
}

pub fn save_user_preferences_to(
    path: &Path,
    prefs: &BrahmandUserPreferences,
) -> Result<(), BackupError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = brahmand_data::serde_json::to_string_pretty(prefs)
        .map_err(|e| BackupError::Json(e.to_string()))?;
    std::fs::write(path, json)?;
    Ok(())
}

/// Load or generate the local device's CNSA 2.0 backup identity (`0600` on Unix) inside config dir.
pub fn load_or_create_local_backup_identity() -> Result<LocalPqcBackupIdentity, BackupError> {
    let dir = brahmand_config_dir().ok_or(BackupError::UnavailableDirectory("config dir"))?;
    let path = dir.join("pqc-backup-keys.json");
    if let Ok(raw) = std::fs::read_to_string(&path)
        && let Ok(id) = brahmand_data::serde_json::from_str::<LocalPqcBackupIdentity>(&raw)
    {
        return Ok(id);
    }
    std::fs::create_dir_all(&dir)?;
    let id = LocalPqcBackupIdentity::generate()?;
    let json = brahmand_data::serde_json::to_string_pretty(&id)
        .map_err(|e| BackupError::Json(e.to_string()))?;
    std::fs::write(&path, json)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(id)
}

/// Write an encrypted & ML-DSA-87 signed CNSA 2.0 backup snapshot to the user's selected destination.
/// Returns `(written_file_path, sha512_prefix_16_hex)`.
pub fn write_encrypted_backup_to_destination(
    prefs: &BrahmandUserPreferences,
    created_utc: &str,
) -> Result<(PathBuf, String), BackupError> {
    let target_dir = prefs
        .backup_destination
        .resolve_directory(prefs.custom_backup_folder.as_deref())
        .ok_or(BackupError::UnavailableDirectory(
            prefs.backup_destination.label(),
        ))?;
    std::fs::create_dir_all(&target_dir)?;

    let identity = load_or_create_local_backup_identity()?;
    let kem_pk = identity.kem_public_key()?;
    let dsa_seed = identity.dsa_seed()?;
    let bundle = create_pqc_encrypted_backup(prefs, &kem_pk, &dsa_seed, created_utc)?;
    let sha_prefix: String = bundle.envelope_sha512_hex.chars().take(16).collect();
    let out_path = target_dir.join("brahmand-vault-latest.brahmand-pqc.json");
    let json = brahmand_data::serde_json::to_string_pretty(&bundle)
        .map_err(|e| BackupError::Json(e.to_string()))?;
    std::fs::write(&out_path, json)?;
    Ok((out_path, sha_prefix))
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn decode_hex(hex: &str) -> Result<Vec<u8>, BackupError> {
    let s = hex.trim();
    if (s.len() & 1) != 0 {
        return Err(BackupError::InvalidHex("odd hex string length"));
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, BackupError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(BackupError::InvalidHex("non-hex character")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_flash_three_state_startup_gate_is_persistent_and_version_aware() {
        let mut prefs = BrahmandUserPreferences::default();

        // 1. Fresh install ALWAYS resolves to persistent FirstRun (never auto-dismisses).
        assert_eq!(prefs.resolve_startup_gate("0.1.0"), StartupGateState::FirstRun);
        assert_eq!(prefs.resolve_startup_gate("0.1.0"), StartupGateState::FirstRun);

        // 2. Completing FirstRun cannot select disabled Innvt One Coming Soon destination.
        assert!(matches!(
            prefs.complete_first_run(
                BackupDestinationKind::InnvtOneCloudSyncComingSoon,
                None,
                "0.1.0"
            ),
            Err(BackupError::DestinationDisabled(_))
        ));
        assert_eq!(prefs.resolve_startup_gate("0.1.0"), StartupGateState::FirstRun);

        // 3. Selecting CustomFolder without a path fails closed.
        assert!(matches!(
            prefs.complete_first_run(BackupDestinationKind::CustomFolder, Some("  ".into()), "0.1.0"),
            Err(BackupError::MissingCustomFolder)
        ));

        // 4. Valid backup destination transitions cleanly to Ready on the same version.
        prefs
            .complete_first_run(BackupDestinationKind::ICloudDrive, None, "0.1.0")
            .expect("complete first run with iCloud Drive");
        assert!(prefs.onboarding_completed);
        assert!(prefs.terms_acknowledged);
        assert_eq!(prefs.resolve_startup_gate("0.1.0"), StartupGateState::Ready);

        // 5. Version bump triggers UpdateWhatsNew ONCE, then returns to Ready.
        assert_eq!(
            prefs.resolve_startup_gate("0.2.0"),
            StartupGateState::UpdateWhatsNew
        );
        prefs.acknowledge_whats_new("0.2.0");
        assert_eq!(prefs.resolve_startup_gate("0.2.0"), StartupGateState::Ready);
    }

    #[test]
    fn whatsapp_style_backup_pqc_roundtrip_and_tamper_rejection() {
        let mut prefs = BrahmandUserPreferences::default();
        prefs
            .complete_first_run(
                BackupDestinationKind::CustomFolder,
                Some("/tmp/brahmand-test-vault".into()),
                "0.1.0",
            )
            .expect("complete first run");
        prefs.observation_logs.push(ObservationLogEntry {
            timestamp_utc: "2026-12-30T14:40:00 UTC".into(),
            body_name: "Saturn".into(),
            naif_id: 699,
            location_name: "Kochi, Kerala, India".into(),
            note: "Observed Cassini ring shadow cleanly at 1:1 true scale.".into(),
        });
        prefs.saved_locations.push(SavedSkyLocation {
            name: "Kochi Observatory".into(),
            lat_deg: 9.9312,
            lon_deg: 76.2673,
            elevation_m: 12.0,
            iana_timezone: "Asia/Kolkata".into(),
        });

        let id = LocalPqcBackupIdentity::generate().expect("generate local PQC backup identity");
        let kem_pk = id.kem_public_key().expect("kem pk");
        let kem_seed = id.kem_seed().expect("kem seed");
        let dsa_pk = id.dsa_public_key().expect("dsa pk");
        let dsa_seed = id.dsa_seed().expect("dsa seed");

        let bundle = create_pqc_encrypted_backup(&prefs, &kem_pk, &dsa_seed, "2026-12-30T14:45:00 UTC")
            .expect("seal + sign CNSA 2.0 backup");
        assert_eq!(bundle.destination, BackupDestinationKind::CustomFolder);
        assert!(bundle.cipher_suite.contains("ML-KEM-1024"));
        assert!(bundle.cipher_suite.contains("ML-DSA-87"));

        let restored = verify_and_restore_pqc_backup(&bundle, &kem_seed, &dsa_pk)
            .expect("verify + decrypt CNSA 2.0 backup");
        assert_eq!(restored, prefs);

        // 1. Tamper digest -> DigestMismatch
        let mut bad_digest = bundle.clone();
        bad_digest.envelope_sha512_hex.replace_range(0..2, "00");
        if bad_digest.envelope_sha512_hex == bundle.envelope_sha512_hex {
            bad_digest.envelope_sha512_hex.replace_range(0..2, "ff");
        }
        assert!(matches!(
            verify_and_restore_pqc_backup(&bad_digest, &kem_seed, &dsa_pk),
            Err(BackupError::DigestMismatch)
        ));

        // 2. Tamper ML-DSA-87 signature -> SignatureInvalid
        let mut bad_sig = bundle.clone();
        bad_sig.ml_dsa_87_sig_hex.replace_range(0..2, "00");
        if bad_sig.ml_dsa_87_sig_hex == bundle.ml_dsa_87_sig_hex {
            bad_sig.ml_dsa_87_sig_hex.replace_range(0..2, "ff");
        }
        assert!(matches!(
            verify_and_restore_pqc_backup(&bad_sig, &kem_seed, &dsa_pk),
            Err(BackupError::SignatureInvalid)
        ));

        // 3. Wrong recipient ML-KEM-1024 key -> Pqc(AuthenticationFailed)
        let other = LocalPqcBackupIdentity::generate().expect("other identity");
        let other_kem_seed = other.kem_seed().expect("other kem seed");
        assert!(matches!(
            verify_and_restore_pqc_backup(&bundle, &other_kem_seed, &dsa_pk),
            Err(BackupError::Pqc(PqcError::AuthenticationFailed))
        ));
    }

    #[test]
    fn innvt_one_cloud_sync_is_strictly_disabled_and_never_resolves_path() {
        assert!(!BackupDestinationKind::InnvtOneCloudSyncComingSoon.is_selectable());
        assert!(
            BackupDestinationKind::InnvtOneCloudSyncComingSoon
                .resolve_directory(Some("/tmp/any"))
                .is_none()
        );
        assert!(
            BackupDestinationKind::InnvtOneCloudSyncComingSoon
                .badge()
                .contains("Coming Soon")
        );
        assert_eq!(FIRST_RUN_HIGHLIGHTS.len(), 3);
        assert_eq!(CURRENT_WHATS_NEW.items.len(), 3);
    }
}
