//! Pure-OSS 5-Zone Portable `[U] > [T] > [A]` Memory Engine (`OmniverseMemoryEngine`).
//!
//! Clean-room Apache-2.0 implementation enforcing deterministic byte budgets (`32 KiB ..= 4 MiB`),
//! fail-closed trust-ring authority (`[U] User > [T] Tool/Physics > [A] Assistant`), optional
//! symmetric Int8 vector quantization (Zone 2), knowledge-graph triple accounting (Zone 4), and
//! zero-unsafe hybrid lexical + vector recall.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use thiserror::Error;

/// Fixed Zone 0 superblock header accounting (magic, budget bounds, logical write epoch).
pub const ZONE0_SUPERBLOCK_BYTES: usize = 256;

/// Minimum allowed total byte budget (`32 KiB`).
pub const MIN_BUDGET_BYTES: usize = 32 * 1024;

/// Default total byte budget (`128 KiB`).
pub const DEFAULT_BUDGET_BYTES: usize = 128 * 1024;

/// Maximum allowed total byte budget (`4 MiB`).
pub const MAX_BUDGET_BYTES: usize = 4 * 1024 * 1024;

/// Active linguistic / pedagogical grounding track for Omniverse explanations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LanguageTrack {
    #[default]
    Global,
    Indic,
}

/// Fail-closed provenance authority ring (`User > ToolSystem > AssistantExternal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrustRing {
    /// `[U]` Highest authority: user constraints, accessibility preferences, language track.
    User,
    /// `[T]` Verified authoritative telemetry: NASA/JPL `DE440`, `IAS15+1PN`, primary archives.
    ToolSystem,
    /// `[A]` Lowest authority: assistant synthesis notes and exploratory tour hypotheses.
    AssistantExternal,
}

impl TrustRing {
    /// Strict authority rank (`3 = [U] > 2 = [T] > 1 = [A]`).
    pub const fn authority_rank(self) -> u8 {
        match self {
            Self::User => 3,
            Self::ToolSystem => 2,
            Self::AssistantExternal => 1,
        }
    }

    /// Canonical bracketed provenance badge.
    pub const fn badge(self) -> &'static str {
        match self {
            Self::User => "[U]",
            Self::ToolSystem => "[T]",
            Self::AssistantExternal => "[A]",
        }
    }
}

/// Errors returned by `OmniverseMemoryEngine` implementations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MemKernelError {
    #[error("invalid memory budget {requested_bytes} B (allowed: {min_bytes}..={max_bytes} B)")]
    InvalidBudget {
        requested_bytes: usize,
        min_bytes: usize,
        max_bytes: usize,
    },

    #[error("trust-ring violation on key `{key}`: {attempted:?} cannot overwrite {existing:?}")]
    TrustRingViolation {
        key: String,
        existing: TrustRing,
        attempted: TrustRing,
    },

    #[error(
        "memory budget exhausted: write requires {required_bytes} B, only {available_bytes} B reclaimable"
    )]
    BudgetExhausted {
        required_bytes: usize,
        available_bytes: usize,
    },

    #[error("memory write rejected: content must not be empty")]
    EmptyContent,
}

/// Fixed byte-budget configuration for a 5-zone `PortableMemKernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemKernelConfig {
    pub total_budget_bytes: usize,
}

impl MemKernelConfig {
    /// Construct a validated byte-budget configuration within `32 KiB ..= 4 MiB`.
    pub fn with_total_bytes(total_bytes: usize) -> Result<Self, MemKernelError> {
        if !(MIN_BUDGET_BYTES..=MAX_BUDGET_BYTES).contains(&total_bytes) {
            return Err(MemKernelError::InvalidBudget {
                requested_bytes: total_bytes,
                min_bytes: MIN_BUDGET_BYTES,
                max_bytes: MAX_BUDGET_BYTES,
            });
        }
        Ok(Self {
            total_budget_bytes: total_bytes,
        })
    }
}

impl Default for MemKernelConfig {
    fn default() -> Self {
        Self {
            total_budget_bytes: DEFAULT_BUDGET_BYTES,
        }
    }
}

/// Input payload for writing a trust-ring-tagged page into `OmniverseMemoryEngine`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryWriteRequest {
    pub key: Option<String>,
    pub content: String,
    pub trust_ring: TrustRing,
    pub embedding: Option<Vec<f32>>,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub relations: Vec<(String, String, String)>,
}

/// Deterministic receipt returned after a verified page write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteReceipt {
    pub page_id: u64,
    pub key: Option<String>,
    pub trust_ring: TrustRing,
    pub epoch: u64,
    pub stored_bytes: usize,
    pub evicted_pages: usize,
}

/// Single retrieved memory page ranked by hybrid lexical/vector relevance and trust authority.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallHit {
    pub page_id: u64,
    pub key: Option<String>,
    pub content: String,
    pub trust_ring: TrustRing,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub score: f32,
    pub epoch: u64,
}

/// Exact 5-zone physical byte accounting snapshot (`Z0 + Z1 + Z2 + Z3 + Z4 == used_bytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZoneUsage {
    pub total_budget_bytes: usize,
    pub used_bytes: usize,
    pub free_bytes: usize,
    pub page_count: usize,
    pub edge_count: usize,
    pub epoch: u64,
    pub zone0_superblock_bytes: usize,
    pub zone1_compressed_pages_bytes: usize,
    pub zone2_int8_vectors_bytes: usize,
    pub zone3_metadata_bytes: usize,
    pub zone4_graph_bytes: usize,
}

/// Open trait implemented by both the default pure-OSS `PortableMemKernel` and any external
/// engine adapter (e.g., official Innvt signed builds attached via an external overlay).
pub trait OmniverseMemoryEngine: Send + Sync {
    /// Human-readable identifier of the active memory backend.
    fn engine_id(&self) -> &'static str;

    /// Write a trust-ring-tagged entry, failing closed on authority violations or full pinned zones.
    fn write(&mut self, request: MemoryWriteRequest) -> Result<WriteReceipt, MemKernelError>;

    /// Retrieve top-`k` pages stratified by lexical/vector match and provenance priority.
    fn retrieve(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
        ring_filter: Option<TrustRing>,
    ) -> Vec<RecallHit>;

    /// Inspect live 5-zone byte usage and page/edge counters.
    fn zone_usage(&self) -> ZoneUsage;
}

#[derive(Debug, Clone)]
struct Int8Vector {
    scale: f32,
    values: Vec<i8>,
}

impl Int8Vector {
    fn quantize(embedding: &[f32]) -> Option<Self> {
        if embedding.is_empty() {
            return None;
        }
        let max_abs = embedding
            .iter()
            .map(|&v| if v.is_finite() { v.abs() } else { 0.0 })
            .fold(0.0_f32, f32::max);
        let scale = if max_abs > 1e-12 {
            max_abs / 127.0
        } else {
            1.0
        };
        let values = embedding
            .iter()
            .map(|&v| {
                let clean = if v.is_finite() { v } else { 0.0 };
                (clean / scale).round().clamp(-127.0, 127.0) as i8
            })
            .collect();
        Some(Self { scale, values })
    }

    fn byte_len(&self) -> usize {
        4 + self.values.len()
    }

    fn cosine_similarity(&self, query: &[f32]) -> f32 {
        if query.len() != self.values.len() || self.values.is_empty() {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        let mut norm_a = 0.0_f64;
        let mut norm_b = 0.0_f64;
        for (&q, &v_i8) in query.iter().zip(self.values.iter()) {
            let q_clean = if q.is_finite() { f64::from(q) } else { 0.0 };
            let v_clean = f64::from(v_i8) * f64::from(self.scale);
            dot += q_clean * v_clean;
            norm_a += q_clean * q_clean;
            norm_b += v_clean * v_clean;
        }
        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom <= 1e-12 {
            return 0.0;
        }
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

#[derive(Debug, Clone)]
struct StoredPage {
    page_id: u64,
    key: Option<String>,
    content: String,
    trust_ring: TrustRing,
    int8_vector: Option<Int8Vector>,
    tags: Vec<String>,
    pinned: bool,
    relations: Vec<(String, String, String)>,
    epoch: u64,
}

impl StoredPage {
    fn zone1_bytes(&self) -> usize {
        self.content.len()
    }

    fn zone2_bytes(&self) -> usize {
        self.int8_vector.as_ref().map_or(0, Int8Vector::byte_len)
    }

    fn zone3_bytes(&self) -> usize {
        32 + self.key.as_ref().map_or(0, String::len)
            + self.tags.iter().map(String::len).sum::<usize>()
    }

    fn zone4_bytes(&self) -> usize {
        self.relations
            .iter()
            .map(|(s, p, o)| 12 + s.len() + p.len() + o.len())
            .sum::<usize>()
    }

    fn total_bytes(&self) -> usize {
        self.zone1_bytes() + self.zone2_bytes() + self.zone3_bytes() + self.zone4_bytes()
    }
}

/// Standalone Apache-2.0 5-zone portable `[U] > [T] > [A]` memory kernel.
#[derive(Debug, Clone)]
pub struct PortableMemKernel {
    config: MemKernelConfig,
    epoch: u64,
    next_page_id: u64,
    pages: Vec<StoredPage>,
}

/// Public OSS default alias matching `MemKernel` ergonomics across Brahmand crates.
pub type MemKernel = PortableMemKernel;

impl PortableMemKernel {
    /// Construct a `PortableMemKernel` with an explicit validated byte budget (`32 KiB ..= 4 MiB`).
    pub fn new(config: MemKernelConfig) -> Result<Self, MemKernelError> {
        let validated = MemKernelConfig::with_total_bytes(config.total_budget_bytes)?;
        Ok(Self {
            config: validated,
            epoch: 0,
            next_page_id: 1,
            pages: Vec::new(),
        })
    }

    /// Construct a `PortableMemKernel` with the canonical 128 KiB 5-zone budget.
    pub fn with_default_128kb() -> Self {
        Self {
            config: MemKernelConfig::default(),
            epoch: 0,
            next_page_id: 1,
            pages: Vec::new(),
        }
    }

    /// Backend identifier reported in diagnostics and inspector views.
    pub fn engine_id(&self) -> &'static str {
        "brahmand-oss-portable-memkernel-v1"
    }

    /// Write a trust-ring-tagged page with atomic fail-closed authority and budget checks.
    pub fn write(&mut self, request: MemoryWriteRequest) -> Result<WriteReceipt, MemKernelError> {
        if request.content.trim().is_empty() {
            return Err(MemKernelError::EmptyContent);
        }

        // 1. Fail-closed trust-ring overwrite guard on logical keys.
        let existing_idx = request
            .key
            .as_deref()
            .and_then(|k| self.pages.iter().position(|p| p.key.as_deref() == Some(k)));

        let existing_page_id = if let Some(idx) = existing_idx {
            let existing = &self.pages[idx];
            if request.trust_ring.authority_rank() < existing.trust_ring.authority_rank() {
                return Err(MemKernelError::TrustRingViolation {
                    key: request.key.unwrap_or_default(),
                    existing: existing.trust_ring,
                    attempted: request.trust_ring,
                });
            }
            Some(existing.page_id)
        } else {
            None
        };

        let next_epoch = self.epoch + 1;
        let assigned_page_id = existing_page_id.unwrap_or(self.next_page_id);
        let int8_vector = request
            .embedding
            .as_deref()
            .and_then(Int8Vector::quantize);

        let candidate = StoredPage {
            page_id: assigned_page_id,
            key: request.key.clone(),
            content: request.content,
            trust_ring: request.trust_ring,
            int8_vector,
            tags: request.tags,
            pinned: request.pinned,
            relations: request.relations,
            epoch: next_epoch,
        };
        let required_bytes = candidate.total_bytes();

        // 2. Plan deterministic eviction BEFORE mutating state (transactional fail-closed).
        let replaced_bytes = existing_idx.map_or(0, |idx| self.pages[idx].total_bytes());
        let current_used = self.zone_usage().used_bytes;
        let projected_used = current_used
            .saturating_sub(replaced_bytes)
            .saturating_add(required_bytes);

        let mut victim_ids = BTreeSet::new();
        if projected_used > self.config.total_budget_bytes {
            let deficit = projected_used - self.config.total_budget_bytes;
            let mut evictables: Vec<(u8, u64, u64, usize)> = self
                .pages
                .iter()
                .filter(|p| {
                    Some(p.page_id) != existing_page_id
                        && !p.pinned
                        && p.trust_ring.authority_rank() <= request.trust_ring.authority_rank()
                })
                .map(|p| (p.trust_ring.authority_rank(), p.epoch, p.page_id, p.total_bytes()))
                .collect();
            // Evict lowest trust authority first (`[A]` before `[T]`), oldest epoch first.
            evictables.sort_by_key(|&(rank, ep, pid, _)| (rank, ep, pid));

            let mut reclaimed = 0usize;
            for (_, _, pid, bytes) in evictables {
                victim_ids.insert(pid);
                reclaimed = reclaimed.saturating_add(bytes);
                if reclaimed >= deficit {
                    break;
                }
            }
            if reclaimed < deficit {
                let reclaimable_total = self
                    .config
                    .total_budget_bytes
                    .saturating_sub(current_used.saturating_sub(replaced_bytes))
                    .saturating_add(reclaimed);
                return Err(MemKernelError::BudgetExhausted {
                    required_bytes,
                    available_bytes: reclaimable_total,
                });
            }
        }

        // 3. Commit planned evictions and store/replace page atomically.
        let evicted_pages = victim_ids.len();
        if !victim_ids.is_empty() {
            self.pages.retain(|p| !victim_ids.contains(&p.page_id));
        }

        if let Some(pid) = existing_page_id {
            if let Some(slot) = self.pages.iter_mut().find(|p| p.page_id == pid) {
                *slot = candidate;
            } else {
                self.pages.push(candidate);
            }
        } else {
            self.next_page_id += 1;
            self.pages.push(candidate);
        }
        self.epoch = next_epoch;

        Ok(WriteReceipt {
            page_id: assigned_page_id,
            key: request.key,
            trust_ring: request.trust_ring,
            epoch: next_epoch,
            stored_bytes: required_bytes,
            evicted_pages,
        })
    }

    /// Retrieve up to `top_k` pages ranked by lexical + optional Int8 vector similarity & trust ring.
    pub fn retrieve(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
        ring_filter: Option<TrustRing>,
    ) -> Vec<RecallHit> {
        if top_k == 0 || self.pages.is_empty() {
            return Vec::new();
        }
        let query_tokens = tokenize(query);
        let mut scored: Vec<RecallHit> = self
            .pages
            .iter()
            .filter(|p| ring_filter.is_none_or(|r| p.trust_ring == r))
            .map(|p| {
                let lexical = lexical_relevance(&query_tokens, p);
                let vec_sim = match (query_embedding, p.int8_vector.as_ref()) {
                    (Some(q), Some(v)) => v.cosine_similarity(q).max(0.0),
                    _ => 0.0,
                };
                let semantic = if query_embedding.is_some() && p.int8_vector.is_some() {
                    if query_tokens.is_empty() {
                        vec_sim
                    } else {
                        0.65 * vec_sim + 0.35 * lexical
                    }
                } else {
                    lexical
                };
                let ring_prior = match p.trust_ring {
                    TrustRing::User => 0.06,
                    TrustRing::ToolSystem => 0.04,
                    TrustRing::AssistantExternal => 0.01,
                };
                let pin_prior = if p.pinned { 0.02 } else { 0.0 };
                RecallHit {
                    page_id: p.page_id,
                    key: p.key.clone(),
                    content: p.content.clone(),
                    trust_ring: p.trust_ring,
                    tags: p.tags.clone(),
                    pinned: p.pinned,
                    score: semantic + ring_prior + pin_prior,
                    epoch: p.epoch,
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.trust_ring.authority_rank().cmp(&a.trust_ring.authority_rank()))
                .then_with(|| b.epoch.cmp(&a.epoch))
                .then_with(|| a.page_id.cmp(&b.page_id))
        });
        scored.truncate(top_k);
        scored
    }

    /// Compute exact 5-zone byte accounting across all live pages.
    pub fn zone_usage(&self) -> ZoneUsage {
        let z0 = ZONE0_SUPERBLOCK_BYTES;
        let z1: usize = self.pages.iter().map(StoredPage::zone1_bytes).sum();
        let z2: usize = self.pages.iter().map(StoredPage::zone2_bytes).sum();
        let z3: usize = self.pages.iter().map(StoredPage::zone3_bytes).sum();
        let z4: usize = self.pages.iter().map(StoredPage::zone4_bytes).sum();
        let edge_count: usize = self.pages.iter().map(|p| p.relations.len()).sum();
        let used_bytes = z0 + z1 + z2 + z3 + z4;
        ZoneUsage {
            total_budget_bytes: self.config.total_budget_bytes,
            used_bytes,
            free_bytes: self.config.total_budget_bytes.saturating_sub(used_bytes),
            page_count: self.pages.len(),
            edge_count,
            epoch: self.epoch,
            zone0_superblock_bytes: z0,
            zone1_compressed_pages_bytes: z1,
            zone2_int8_vectors_bytes: z2,
            zone3_metadata_bytes: z3,
            zone4_graph_bytes: z4,
        }
    }
}

impl OmniverseMemoryEngine for PortableMemKernel {
    fn engine_id(&self) -> &'static str {
        PortableMemKernel::engine_id(self)
    }

    fn write(&mut self, request: MemoryWriteRequest) -> Result<WriteReceipt, MemKernelError> {
        PortableMemKernel::write(self, request)
    }

    fn retrieve(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
        ring_filter: Option<TrustRing>,
    ) -> Vec<RecallHit> {
        PortableMemKernel::retrieve(self, query, query_embedding, top_k, ring_filter)
    }

    fn zone_usage(&self) -> ZoneUsage {
        PortableMemKernel::zone_usage(self)
    }
}

fn tokenize(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| tok.len() >= 2)
        .map(str::to_lowercase)
        .collect()
}

fn lexical_relevance(query_tokens: &BTreeSet<String>, page: &StoredPage) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }
    let mut doc_tokens = tokenize(&page.content);
    if let Some(key) = &page.key {
        doc_tokens.extend(tokenize(key));
    }
    for tag in &page.tags {
        doc_tokens.extend(tokenize(tag));
    }
    for (s, p, o) in &page.relations {
        doc_tokens.extend(tokenize(s));
        doc_tokens.extend(tokenize(p));
        doc_tokens.extend(tokenize(o));
    }
    let hits = query_tokens
        .iter()
        .filter(|qt| doc_tokens.contains(qt.as_str()))
        .count();
    (hits as f32) / (query_tokens.len() as f32)
}
