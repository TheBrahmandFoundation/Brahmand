#![forbid(unsafe_code)]

//! Standalone Apache-2.0 Omniverse Intelligence & 5-Zone `[U] > [T] > [A]` Memory Bridge for Brahmand.
//!
//! Zero private dependencies and zero private workspace paths (`SnV P0-5`):
//! - **Default (`default = ["oss-standalone"]`):** uses the clean-room pure-Rust 5-zone
//!   [`PortableMemKernel`] (`[U] > [T] > [A]`) plus the open [`AiProvider`] trait
//!   ([`OfflineTelemetryProvider`] deterministic fallback & [`ByokEndpointConfig`] for user-supplied
//!   local/cloud endpoints).
//! - **Official Innvt Signed Builds (`innvt-official-abi` / external overlay):** plug a private
//!   [`OmniverseMemoryEngine`] or `ava.h` C-ABI [`AiProvider`] adapter at build/runtime strictly
//!   outside the public `TheBrahmandFoundation/Brahmand` repository via
//!   [`BrahmandAvaCompanion::with_engine`] and [`InnvtOfficialBridgeSpec`].
//!
//! Trust-Ring Provenance Law enforced fail-closed:
//! - `[U]` (`TrustRing::User`): Human user preferences, accessibility rules, Indic/Global language
//!   track, and educational depth settings.
//! - `[T]` (`TrustRing::ToolSystem`): Verified real-physics telemetry (`DE440` ephemeris, live
//!   `IAS15 + 1PN` conservation diagnostics, NASA/USGS provenance, and Milestone 3 verified primary
//!   historical archives). `[A]` can NEVER overwrite or evict `[T]` or `[U]`.
//! - `[A]` (`TrustRing::AssistantExternal`): Conversational hypotheses, interactive tour notes, and
//!   exploratory dialogue (lowest ring; automatically evicted first under budget pressure).

pub mod memory;
pub mod provider;

pub use memory::{
    DEFAULT_BUDGET_BYTES, LanguageTrack, MAX_BUDGET_BYTES, MIN_BUDGET_BYTES, MemKernel,
    MemKernelConfig, MemKernelError, MemoryWriteRequest, OmniverseMemoryEngine, PortableMemKernel,
    RecallHit, TrustRing, WriteReceipt, ZONE0_SUPERBLOCK_BYTES, ZoneUsage,
};
pub use provider::{
    AiPromptRequest, AiProvider, AiProviderError, AiProviderKind, AiProviderResponse,
    ByokEndpointConfig, InnvtOfficialBridgeSpec, OfflineTelemetryProvider,
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OmniverseAiError {
    #[error("memkernel provenance/budget failure: {0}")]
    MemKernel(#[from] MemKernelError),

    #[error("ai provider failure: {0}")]
    Provider(#[from] AiProviderError),
}

/// Live telemetry snapshot recorded into `[T]` (`TrustRing::ToolSystem`) so tutors and
/// historical personas stay strictly grounded in real physics and authoritative archives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniverseTelemetryContext {
    pub epoch_utc: String,
    pub julian_date_tdb: f64,
    pub active_body_name: String,
    pub active_body_naif_id: i32,
    pub physics_mode: String,
    pub heliocentric_distance_au: f64,
    pub orbital_speed_km_s: f64,
    pub equatorial_gravity_m_s2: Option<f64>,
    pub provenance_note: String,
}

/// Grounded recall bundle returned for Omniverse Tutor prompt assembly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedOmniverseBrief {
    pub language_track: String,
    pub user_constraints: Vec<RecallHit>,
    pub verified_telemetry_and_sources: Vec<RecallHit>,
    pub assistant_working_notes: Vec<RecallHit>,
    pub zone_usage: ZoneUsage,
}

/// Pure-Rust in-process Omniverse Companion backed by any [`OmniverseMemoryEngine`]
/// (defaults to the standalone Apache-2.0 5-zone [`PortableMemKernel`]).
pub struct BrahmandAvaCompanion {
    kernel: Box<dyn OmniverseMemoryEngine>,
    language_track: LanguageTrack,
}

impl BrahmandAvaCompanion {
    /// Initialize with the default 128 KiB 5-zone standalone [`PortableMemKernel`].
    pub fn new(language_track: LanguageTrack) -> Self {
        Self {
            kernel: Box::new(PortableMemKernel::with_default_128kb()),
            language_track,
        }
    }

    /// Initialize with an explicit physical byte budget (`32 KiB ..= 4 MiB`).
    pub fn with_budget_bytes(
        total_bytes: usize,
        language_track: LanguageTrack,
    ) -> Result<Self, OmniverseAiError> {
        let cfg = MemKernelConfig::with_total_bytes(total_bytes)?;
        Ok(Self {
            kernel: Box::new(PortableMemKernel::new(cfg)?),
            language_track,
        })
    }

    /// Initialize with a custom [`OmniverseMemoryEngine`] implementation (e.g., BYOK persistence
    /// store or external private Innvt Official `ava.h` bridge adapter).
    pub fn with_engine(
        engine: Box<dyn OmniverseMemoryEngine>,
        language_track: LanguageTrack,
    ) -> Self {
        Self {
            kernel: engine,
            language_track,
        }
    }

    pub fn memory_engine_id(&self) -> &'static str {
        self.kernel.engine_id()
    }

    pub fn language_track(&self) -> LanguageTrack {
        self.language_track
    }

    pub fn set_language_track(&mut self, track: LanguageTrack) {
        self.language_track = track;
    }

    pub fn zone_usage(&self) -> ZoneUsage {
        self.kernel.zone_usage()
    }

    /// Store a pinned `[U]` user preference or accessibility rule (protected from `[T]` & `[A]` overwrite).
    pub fn record_user_rule(
        &mut self,
        key: impl Into<String>,
        rule_text: impl Into<String>,
        pinned: bool,
    ) -> Result<WriteReceipt, OmniverseAiError> {
        Ok(self.kernel.write(MemoryWriteRequest {
            key: Some(key.into()),
            content: rule_text.into(),
            trust_ring: TrustRing::User,
            embedding: None,
            tags: vec!["brahmand".into(), "user_rule".into()],
            pinned,
            relations: Vec::new(),
        })?)
    }

    /// Record verified live simulation telemetry into `[T]` (`TrustRing::ToolSystem`).
    pub fn record_verified_telemetry(
        &mut self,
        telemetry: &OmniverseTelemetryContext,
    ) -> Result<WriteReceipt, OmniverseAiError> {
        let key = format!("telemetry.body.{}", telemetry.active_body_naif_id);
        let g_str = telemetry
            .equatorial_gravity_m_s2
            .map(|g| format!("{g:.4} m/s^2"))
            .unwrap_or_else(|| "n/a".into());
        let content = format!(
            "Verified Brahmand Telemetry [{} | JD {:.6} TDB | Mode={}]: Body {} (NAIF {}) at r={:.6} AU, v={:.4} km/s, g_eq={}. Source: {}",
            telemetry.epoch_utc,
            telemetry.julian_date_tdb,
            telemetry.physics_mode,
            telemetry.active_body_name,
            telemetry.active_body_naif_id,
            telemetry.heliocentric_distance_au,
            telemetry.orbital_speed_km_s,
            g_str,
            telemetry.provenance_note
        );
        Ok(self.kernel.write(MemoryWriteRequest {
            key: Some(key),
            content,
            trust_ring: TrustRing::ToolSystem,
            embedding: None,
            tags: vec![
                "brahmand".into(),
                "telemetry".into(),
                telemetry.active_body_name.to_lowercase(),
            ],
            pinned: true,
            relations: vec![(
                telemetry.active_body_name.clone(),
                "provenance_source".into(),
                telemetry.provenance_note.clone(),
            )],
        })?)
    }

    /// Attempt to write an assistant synthesis note at `[A]` (`TrustRing::AssistantExternal`).
    /// Fail-closed: attempting to overwrite any `[U]` or `[T]` logical key returns `TrustRingViolation`.
    pub fn record_assistant_note(
        &mut self,
        key: Option<String>,
        note_text: impl Into<String>,
    ) -> Result<WriteReceipt, OmniverseAiError> {
        Ok(self.kernel.write(MemoryWriteRequest {
            key,
            content: note_text.into(),
            trust_ring: TrustRing::AssistantExternal,
            embedding: None,
            tags: vec!["brahmand".into(), "assistant_note".into()],
            pinned: false,
            relations: Vec::new(),
        })?)
    }

    /// Retrieve trust-ring-stratified context (`[U]`, `[T]`, `[A]`) for an Omniverse query.
    pub fn build_grounded_brief(&mut self, query: &str, top_k: usize) -> GroundedOmniverseBrief {
        let hits = self.kernel.retrieve(query, None, top_k, None);
        let mut user_constraints = Vec::new();
        let mut verified_telemetry_and_sources = Vec::new();
        let mut assistant_working_notes = Vec::new();

        for hit in hits {
            match hit.trust_ring {
                TrustRing::User => user_constraints.push(hit),
                TrustRing::ToolSystem => verified_telemetry_and_sources.push(hit),
                TrustRing::AssistantExternal => assistant_working_notes.push(hit),
            }
        }

        GroundedOmniverseBrief {
            language_track: format!("{:?}", self.language_track),
            user_constraints,
            verified_telemetry_and_sources,
            assistant_working_notes,
            zone_usage: self.kernel.zone_usage(),
        }
    }

    /// Build a trust-ring-grounded brief and synthesize a reply via any open [`AiProvider`]
    /// (such as [`OfflineTelemetryProvider`] or a user-supplied BYOK provider).
    pub fn answer_with_provider(
        &mut self,
        query: &str,
        top_k: usize,
        provider: &dyn AiProvider,
    ) -> Result<AiProviderResponse, OmniverseAiError> {
        let brief = self.build_grounded_brief(query, top_k);
        let req = AiPromptRequest {
            query: query.to_string(),
            grounded_brief: brief,
            language_track: self.language_track,
        };
        Ok(provider.synthesize(&req)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_earth_telemetry() -> OmniverseTelemetryContext {
        OmniverseTelemetryContext {
            epoch_utc: "2026-12-30T07:45:00 UTC".into(),
            julian_date_tdb: 2_461_404.823_717,
            active_body_name: "Earth".into(),
            active_body_naif_id: 399,
            physics_mode: "AuthoritativeEphemeris".into(),
            heliocentric_distance_au: 0.983_32,
            orbital_speed_km_s: 30.287,
            equatorial_gravity_m_s2: Some(9.7803),
            provenance_note: "naif/de440s.bsp + pck00011.tpc".into(),
        }
    }

    #[test]
    fn trust_ring_hierarchy_is_fail_closed() {
        let mut comp = BrahmandAvaCompanion::new(LanguageTrack::Indic);
        comp.record_user_rule("user.units", "Show SI meters and AU.", true)
            .expect("[U] write must succeed");
        comp.record_verified_telemetry(&sample_earth_telemetry())
            .expect("[T] write must succeed");

        // [A] cannot overwrite [T] or [U]
        assert!(
            comp.record_assistant_note(Some("telemetry.body.399".into()), "forged")
                .is_err()
        );
        assert!(
            comp.record_assistant_note(Some("user.units".into()), "forged")
                .is_err()
        );

        // [T] cannot overwrite [U]
        let mut raw = PortableMemKernel::with_default_128kb();
        raw.write(MemoryWriteRequest {
            key: Some("user.lang".into()),
            content: "Malayalam + English".into(),
            trust_ring: TrustRing::User,
            embedding: None,
            tags: vec!["lang".into()],
            pinned: true,
            relations: Vec::new(),
        })
        .expect("[U] write");
        let err = raw
            .write(MemoryWriteRequest {
                key: Some("user.lang".into()),
                content: "Tool attempt".into(),
                trust_ring: TrustRing::ToolSystem,
                embedding: None,
                tags: Vec::new(),
                pinned: false,
                relations: Vec::new(),
            })
            .expect_err("[T] must not overwrite [U]");
        assert!(matches!(
            err,
            MemKernelError::TrustRingViolation {
                existing: TrustRing::User,
                attempted: TrustRing::ToolSystem,
                ..
            }
        ));
    }

    #[test]
    fn five_zone_accounting_and_eviction_protect_pinned_truth() {
        let mut mk = PortableMemKernel::new(
            MemKernelConfig::with_total_bytes(MIN_BUDGET_BYTES).expect("32 KiB valid"),
        )
        .expect("init 32 KiB kernel");

        // Pin one [U] rule and one [T] telemetry record
        mk.write(MemoryWriteRequest {
            key: Some("user.pinned".into()),
            content: "Pinned user safety constraint.".into(),
            trust_ring: TrustRing::User,
            embedding: Some(vec![1.0, 0.0, 0.0, 0.0]),
            tags: vec!["pinned".into()],
            pinned: true,
            relations: vec![("User".into(), "requires".into(), "SI".into())],
        })
        .expect("pinned [U]");

        let u = mk.zone_usage();
        assert_eq!(
            u.used_bytes,
            u.zone0_superblock_bytes
                + u.zone1_compressed_pages_bytes
                + u.zone2_int8_vectors_bytes
                + u.zone3_metadata_bytes
                + u.zone4_graph_bytes
        );
        assert_eq!(u.used_bytes + u.free_bytes, u.total_budget_bytes);
        assert_eq!(u.zone2_int8_vectors_bytes, 8); // 4-byte scale + 4 i8 components
        assert_eq!(u.edge_count, 1);

        // Fill remaining space with unpinned [A] notes until eviction triggers
        let filler = "a".repeat(8_000);
        let mut total_evicted = 0usize;
        for i in 0..8 {
            let receipt = mk
                .write(MemoryWriteRequest {
                    key: Some(format!("assistant.note.{i}")),
                    content: filler.clone(),
                    trust_ring: TrustRing::AssistantExternal,
                    embedding: None,
                    tags: vec!["note".into()],
                    pinned: false,
                    relations: Vec::new(),
                })
                .expect("[A] write should evict older [A] notes");
            total_evicted += receipt.evicted_pages;
        }
        assert!(total_evicted >= 4, "expected [A] eviction under 32 KiB budget");

        // Verify pinned [U] entry survived every eviction intact
        let user_hits = mk.retrieve("safety constraint", Some(&[1.0, 0.0, 0.0, 0.0]), 4, Some(TrustRing::User));
        assert_eq!(user_hits.len(), 1);
        assert_eq!(user_hits[0].key.as_deref(), Some("user.pinned"));
    }

    #[test]
    fn offline_provider_byok_hygiene_and_official_abi_contract() {
        let mut comp = BrahmandAvaCompanion::new(LanguageTrack::Global);
        assert_eq!(comp.memory_engine_id(), "brahmand-oss-portable-memkernel-v1");
        comp.record_user_rule("user.units", "SI meters", true).unwrap();
        comp.record_verified_telemetry(&sample_earth_telemetry()).unwrap();

        let resp = comp
            .answer_with_provider("Earth gravity telemetry", 6, &OfflineTelemetryProvider)
            .expect("offline provider succeeds");
        assert_eq!(resp.provider_kind, AiProviderKind::OfflineTelemetryOnly);
        assert!(resp.text.contains("Verified Brahmand Telemetry"));
        assert!(resp.grounded_rings_used.contains(&TrustRing::ToolSystem));

        let good_byok = ByokEndpointConfig {
            endpoint_url: "http://127.0.0.1:11434/v1".into(),
            model: "qwen2.5:7b".into(),
            api_key_env_var: Some("OLLAMA_API_KEY".into()),
        };
        assert!(good_byok.validate().is_ok());

        let leaked_secret_byok = ByokEndpointConfig {
            endpoint_url: "https://api.example.com/v1".into(),
            model: "model-x".into(),
            api_key_env_var: Some("sk-live-secret-should-fail".into()),
        };
        assert!(leaked_secret_byok.validate().is_err());

        let contract = InnvtOfficialBridgeSpec::official_contract();
        assert!(!contract.public_oss_requires_private_repo);
        assert_eq!(contract.abi_header, "ava.h");
    }
}
