//! Open `AiProvider` Trait, Deterministic Offline Telemetry Fallback, BYOK Configuration &
//! External Innvt Official `ava.h` C-ABI Bridge Contract.
//!
//! Public OSS builds of `TheBrahmandFoundation/Brahmand` require zero private models or server
//! credentials: users can run 100% offline with `OfflineTelemetryProvider`, plug in their own
//! OpenAI-compatible / local Ollama endpoint via `ByokEndpointConfig` + custom `AiProvider`, or
//! (in official Innvt signed builds) attach the private Ava engine strictly via an external
//! private build overlay / `ava.h` C-ABI bridge outside the public OSS repository.

use crate::GroundedOmniverseBrief;
use crate::memory::{LanguageTrack, TrustRing};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Classification of the active AI synthesis backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AiProviderKind {
    /// Zero-network deterministic telemetry synthesis strictly from `[T]` & `[U]` rings.
    OfflineTelemetryOnly,
    /// Public Bring-Your-Own-Key (BYOK) OpenAI-compatible or local inference server.
    ByokOpenAiCompatible,
    /// Official Innvt signed build attaching private Ava via external `ava.h` C-ABI overlay.
    InnvtOfficialAvaBridge,
}

/// Errors emitted by `AiProvider` implementations or BYOK validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AiProviderError {
    #[error("ai provider configuration invalid: {0}")]
    Unconfigured(String),

    #[error("ai provider transport failure: {0}")]
    Transport(String),

    #[error("ai provider protocol failure: {0}")]
    Protocol(String),
}

/// Trust-ring-grounded request handed to an `AiProvider`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiPromptRequest {
    pub query: String,
    pub grounded_brief: GroundedOmniverseBrief,
    pub language_track: LanguageTrack,
}

/// Grounded synthesis reply returned by an `AiProvider`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiProviderResponse {
    pub provider_id: String,
    pub provider_kind: AiProviderKind,
    pub text: String,
    pub grounded_rings_used: Vec<TrustRing>,
}

/// Open Apache-2.0 inference provider trait for Brahmand's Omniverse tutor.
pub trait AiProvider: Send + Sync {
    fn provider_id(&self) -> &str;
    fn provider_kind(&self) -> AiProviderKind;
    fn synthesize(&self, request: &AiPromptRequest) -> Result<AiProviderResponse, AiProviderError>;
}

/// Default zero-network, zero-hallucination deterministic provider grounded strictly in
/// `[T]` verified real-physics telemetry and `[U]` user constraints.
#[derive(Debug, Default, Clone, Copy)]
pub struct OfflineTelemetryProvider;

impl AiProvider for OfflineTelemetryProvider {
    fn provider_id(&self) -> &str {
        "brahmand-offline-telemetry-v1"
    }

    fn provider_kind(&self) -> AiProviderKind {
        AiProviderKind::OfflineTelemetryOnly
    }

    fn synthesize(&self, request: &AiPromptRequest) -> Result<AiProviderResponse, AiProviderError> {
        let mut rings = Vec::new();
        if !request.grounded_brief.user_constraints.is_empty() {
            rings.push(TrustRing::User);
        }
        let text = if let Some(hit) = request.grounded_brief.verified_telemetry_and_sources.first()
        {
            rings.push(TrustRing::ToolSystem);
            let u_note = if request.grounded_brief.user_constraints.is_empty() {
                String::new()
            } else {
                format!(
                    " ({} [U] user constraints active)",
                    request.grounded_brief.user_constraints.len()
                )
            };
            format!("[T Offline Telemetry]{u_note} {}", hit.content)
        } else if let Some(user_hit) = request.grounded_brief.user_constraints.first() {
            format!(
                "[U Constraint Only] No [T] telemetry recorded yet for `{}`. Active rule: {}",
                request.query, user_hit.content
            )
        } else {
            format!(
                "[Offline Telemetry] No verified [T] telemetry recorded yet for query: {}",
                request.query
            )
        };

        Ok(AiProviderResponse {
            provider_id: self.provider_id().to_string(),
            provider_kind: self.provider_kind(),
            text,
            grounded_rings_used: rings,
        })
    }
}

/// Bring-Your-Own-Key (BYOK) / local OpenAI-compatible endpoint descriptor for public OSS users.
///
/// Security invariant: stores ONLY the environment variable name holding an API token
/// (`api_key_env_var`), never raw credentials.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByokEndpointConfig {
    pub endpoint_url: String,
    pub model: String,
    pub api_key_env_var: Option<String>,
}

impl ByokEndpointConfig {
    /// Validate endpoint scheme (`https://` or local loopback `http://127.0.0.1` / `http://localhost`),
    /// non-empty model name, and env-var naming hygiene (rejects accidental raw secrets).
    pub fn validate(&self) -> Result<(), AiProviderError> {
        let url = self.endpoint_url.trim();
        let allowed_scheme = url.starts_with("https://")
            || url.starts_with("http://127.0.0.1")
            || url.starts_with("http://localhost")
            || url.starts_with("http://[::1]");
        if !allowed_scheme {
            return Err(AiProviderError::Unconfigured(
                "BYOK endpoint_url must use https:// or local loopback http://localhost".into(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(AiProviderError::Unconfigured(
                "BYOK model identifier must not be empty".into(),
            ));
        }
        if let Some(env_name) = &self.api_key_env_var {
            let trimmed = env_name.trim();
            if trimmed.is_empty()
                || trimmed.starts_with("sk-")
                || trimmed.starts_with("AIza")
                || !trimmed
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
            {
                return Err(AiProviderError::Unconfigured(
                    "api_key_env_var must be an UPPER_SNAKE_CASE environment variable name, never a raw secret"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

/// Pure-data contract describing how external private Innvt Official builds attach the private
/// Ava engine via an `ava.h` C-ABI dynamic bridge or external private Rust adapter crate without
/// ever introducing private relative paths into public OSS `Cargo.toml` / `Cargo.lock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct InnvtOfficialBridgeSpec {
    pub abi_header: &'static str,
    pub abi_version: u32,
    pub dynamic_library_stem: &'static str,
    pub cargo_feature_flag: &'static str,
    pub public_oss_requires_private_repo: bool,
}

impl InnvtOfficialBridgeSpec {
    /// Canonical C-ABI / external-overlay specification for official Innvt builds.
    pub const fn official_contract() -> Self {
        Self {
            abi_header: "ava.h",
            abi_version: 1,
            dynamic_library_stem: "ava_mobile_ffi",
            cargo_feature_flag: "innvt-official-abi",
            public_oss_requires_private_repo: false,
        }
    }
}
