#![forbid(unsafe_code)]

//! Pillar A & E — Asynchronous Non-Blocking Planetary Tile Streaming & Bounded LRU Cache.
//!
//! Zero extra Cargo dependencies (`--offline --locked` preserved!):
//! - Clean cross-platform `TileTransport` trait:
//!   - Desktop native `StrictAllowlistCurlTransport` (fail-closed HTTPS allowlist permitting ONLY
//!     the 6 verified public scientific hosts: Esri World Imagery, NASA GIBS, AWS Open Data
//!     Terrarium DEM, and NASA Trek Moon/Mars/Mercury).
//!   - `OfflineFixtureTransport` for deterministic zero-network unit & CI tests.
//!   - `CallbackTileTransport` hook for iOS/Android/visionOS/OpenXR native HTTP bridges.
//! - Non-blocking background worker thread pool + strict fixed-budget LRU RAM cache (`Tier 0 <= 64 MiB`)
//!   + optional bounded local disk cache + seamless parent-tile ancestor fallback with exact sub-UVs!

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use thiserror::Error;

use crate::efficiency::PerformanceTier;
use crate::quadtree::{TileKey, tile_url_for_key};

/// Verified HTTPS URL prefixes permitted by Brahmand's fail-closed planetary tile allowlist.
pub const ALLOWED_TILE_URL_PREFIXES: &[&str] = &[
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/",
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_ShadedRelief_Bathymetry/default/GoogleMapsCompatible_Level8/",
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/",
    "https://trek.nasa.gov/tiles/Moon/EQ/LRO_WAC_Mosaic_Global_303ppd_v02/",
    "https://trek.nasa.gov/tiles/Mars/EQ/Mars_Viking_MDIM21_ClrMosaic_global_232m/",
    "https://trek.nasa.gov/tiles/Mercury/EQ/Mercury_MESSENGER_MDIS_Basemap_EnhancedColor_Mosaic_Global_665m/",
];

/// Fail-closed check ensuring ONLY the 6 verified open scientific HTTPS tile endpoints can ever be fetched.
pub fn is_allowed_tile_url(url: &str) -> bool {
    if !url.starts_with("https://") || url.contains("..") || url.contains(char::is_whitespace) {
        return false;
    }
    ALLOWED_TILE_URL_PREFIXES
        .iter()
        .any(|prefix| url.starts_with(prefix))
}

#[derive(Debug, Error)]
pub enum TileError {
    #[error("tile URL rejected by strict scientific host allowlist: `{0}`")]
    DisallowedHost(String),

    #[error("no remote endpoint defined for tile `{0:?}`")]
    NoEndpoint(TileKey),

    #[error("tile transport error for `{url}`: {detail}")]
    Transport { url: String, detail: String },

    #[error("empty tile payload returned for `{0}`")]
    EmptyPayload(String),
}

/// Cross-platform tile byte fetcher trait (desktop curl worker, mobile/XR FFI hook, or offline test fixture).
pub trait TileTransport: Send + Sync + 'static {
    fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, TileError>;
}

/// Desktop native non-blocking `curl` transport enforcing `is_allowed_tile_url` fail-closed.
#[derive(Debug, Default, Clone, Copy)]
pub struct StrictAllowlistCurlTransport {
    pub timeout_secs: u64,
}

impl StrictAllowlistCurlTransport {
    pub fn new(timeout_secs: u64) -> Self {
        Self {
            timeout_secs: timeout_secs.clamp(2, 20),
        }
    }
}

impl TileTransport for StrictAllowlistCurlTransport {
    fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, TileError> {
        if !is_allowed_tile_url(url) {
            return Err(TileError::DisallowedHost(url.to_string()));
        }
        let timeout_arg = self.timeout_secs.to_string();
        let output = std::process::Command::new("curl")
            .args([
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--max-time",
                &timeout_arg,
                "--max-filesize",
                "4194304", // 4 MiB safety ceiling per 256x256 scientific tile
                url,
            ])
            .output()
            .map_err(|e| TileError::Transport {
                url: url.to_string(),
                detail: e.to_string(),
            })?;
        if !output.status.success() {
            return Err(TileError::Transport {
                url: url.to_string(),
                detail: String::from_utf8_lossy(&output.stderr).trim().to_string(),
            });
        }
        if output.stdout.is_empty() {
            return Err(TileError::EmptyPayload(url.to_string()));
        }
        Ok(output.stdout)
    }
}

/// Mobile/XR FFI callback transport hook (`NSURLSession` / `OkHttp` / custom embedded store).
pub struct CallbackTileTransport<F>
where
    F: Fn(&str) -> Result<Vec<u8>, TileError> + Send + Sync + 'static,
{
    callback: F,
}

impl<F> CallbackTileTransport<F>
where
    F: Fn(&str) -> Result<Vec<u8>, TileError> + Send + Sync + 'static,
{
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> TileTransport for CallbackTileTransport<F>
where
    F: Fn(&str) -> Result<Vec<u8>, TileError> + Send + Sync + 'static,
{
    fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, TileError> {
        if !is_allowed_tile_url(url) {
            return Err(TileError::DisallowedHost(url.to_string()));
        }
        (self.callback)(url)
    }
}

/// Deterministic zero-network local fixture transport used by unit & CI tests.
#[derive(Debug, Default)]
pub struct OfflineFixtureTransport {
    fixtures: HashMap<String, Vec<u8>>,
}

impl OfflineFixtureTransport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_tile(&mut self, key: &TileKey, bytes: Vec<u8>) {
        if let Some(url) = tile_url_for_key(key) {
            self.fixtures.insert(url, bytes);
        }
    }
}

impl TileTransport for OfflineFixtureTransport {
    fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, TileError> {
        if !is_allowed_tile_url(url) {
            return Err(TileError::DisallowedHost(url.to_string()));
        }
        self.fixtures
            .get(url)
            .cloned()
            .ok_or_else(|| TileError::Transport {
                url: url.to_string(),
                detail: "tile not present in offline test fixture".into(),
            })
    }
}

struct CachedTileEntry {
    bytes: Arc<[u8]>,
    last_access_tick: u64,
}

/// Resolved cached tile payload (exact match or ancestor fallback with exact sub-UV crop!).
#[derive(Debug, Clone)]
pub struct ResolvedTile {
    pub resolved_key: TileKey,
    pub bytes: Arc<[u8]>,
    /// Sub-tile UV rectangle `[u0, v0, u1, v1]` inside `resolved_key` corresponding to the requested key.
    pub uv_rect: [f32; 4],
    pub is_exact: bool,
}

/// Diagnostic stats for HUD telemetry & automated budget gates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TileCacheStats {
    pub cached_tiles: usize,
    pub used_bytes: usize,
    pub budget_bytes: usize,
    pub in_flight: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct TileQueueState {
    pending: VecDeque<TileKey>,
    pending_set: HashSet<TileKey>,
    shutdown: bool,
}

/// Asynchronous non-blocking planetary tile streamer & bounded LRU RAM (+ optional disk) cache.
/// Uses a priority-replaceable work queue (`set_frame_requests`) so flying to a new city, mountain,
/// or planet immediately cancels stale off-screen fetches and streams center-of-screen tiles first!
pub struct TileCacheManager {
    cache: HashMap<TileKey, CachedTileEntry>,
    used_bytes: usize,
    budget_bytes: usize,
    access_tick: u64,
    active_fetches: HashSet<TileKey>,
    failed_keys: HashSet<TileKey>,
    disk_cache_dir: Option<PathBuf>,
    queue: Arc<(Mutex<TileQueueState>, Condvar)>,
    resp_rx: mpsc::Receiver<(TileKey, Result<Vec<u8>, TileError>)>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Drop for TileCacheManager {
    fn drop(&mut self) {
        if let Ok(mut q) = self.queue.0.lock() {
            q.shutdown = true;
            q.pending.clear();
            q.pending_set.clear();
        }
        self.queue.1.notify_all();
    }
}

impl TileCacheManager {
    /// Launch a non-blocking tile cache manager with `worker_count` background fetch workers (`1..=8`).
    pub fn new(
        transport: Arc<dyn TileTransport>,
        tier: PerformanceTier,
        disk_cache_dir: Option<PathBuf>,
        worker_count: usize,
    ) -> Self {
        let workers = worker_count.clamp(1, 8);
        let queue = Arc::new((
            Mutex::new(TileQueueState {
                pending: VecDeque::with_capacity(256),
                pending_set: HashSet::with_capacity(256),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (resp_tx, resp_rx) = mpsc::channel::<(TileKey, Result<Vec<u8>, TileError>)>();

        for _ in 0..workers {
            let q = Arc::clone(&queue);
            let tx = resp_tx.clone();
            let tr = Arc::clone(&transport);
            let ddir = disk_cache_dir.clone();
            std::thread::spawn(move || {
                loop {
                    let key = {
                        let Ok(mut guard) = q.0.lock() else { break };
                        while guard.pending.is_empty() && !guard.shutdown {
                            guard = match q.1.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        if guard.shutdown {
                            break;
                        }
                        let Some(k) = guard.pending.pop_front() else {
                            continue;
                        };
                        guard.pending_set.remove(&k);
                        k
                    };
                    // 1. Check local persistent disk cache first (zero network latency!)
                    if let Some(ref root) = ddir {
                        let p = disk_tile_path(root, &key);
                        if let Ok(bytes) = std::fs::read(&p)
                            && !bytes.is_empty()
                        {
                            let _ = tx.send((key, Ok(bytes)));
                            continue;
                        }
                    }
                    // 2. Fetch over allowlisted scientific transport
                    let res = match tile_url_for_key(&key) {
                        Some(url) => tr.fetch_bytes(&url),
                        None => Err(TileError::NoEndpoint(key)),
                    };
                    if let Ok(ref bytes) = res
                        && let Some(ref root) = ddir
                    {
                        let p = disk_tile_path(root, &key);
                        if let Some(parent) = p.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        let _ = std::fs::write(&p, bytes);
                    }
                    if tx.send((key, res)).is_err() {
                        break;
                    }
                }
            });
        }

        Self {
            cache: HashMap::new(),
            used_bytes: 0,
            budget_bytes: tier.budget().tile_cache_budget_bytes,
            access_tick: 0,
            active_fetches: HashSet::new(),
            failed_keys: HashSet::new(),
            disk_cache_dir,
            queue,
            resp_rx,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Update active RAM cache budget when `PerformanceTier` changes (immediately evicts excess LRU tiles!).
    pub fn set_budget_bytes(&mut self, budget_bytes: usize) {
        self.budget_bytes = budget_bytes.max(1_024 * 1_024);
        self.evict_to_budget();
    }

    /// Directly insert a decoded/preloaded tile payload into the bounded LRU cache.
    pub fn insert_cached(&mut self, key: TileKey, bytes: Vec<u8>) {
        let len = bytes.len();
        if len > self.budget_bytes {
            return;
        }
        if let Some(prev) = self.cache.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.bytes.len());
        }
        self.access_tick += 1;
        self.cache.insert(
            key,
            CachedTileEntry {
                bytes: Arc::from(bytes.into_boxed_slice()),
                last_access_tick: self.access_tick,
            },
        );
        self.used_bytes += len;
        self.evict_to_budget();
    }

    /// Replace all stale queued off-screen fetch requests with the current frame's center-first
    /// prioritized keys (imagery before DEM!), immediately waking idle workers so panning or flying
    /// from Kochi to Everest or the Moon never gets starved behind stale queued tiles!
    pub fn set_frame_requests(&mut self, prioritized_keys: &[TileKey]) -> usize {
        let mut enqueued = 0usize;
        if let Ok(mut guard) = self.queue.0.lock() {
            // Remove any keys from `active_fetches` that were still sitting untouched in `pending`
            for old in guard.pending.drain(..) {
                self.active_fetches.remove(&old);
            }
            guard.pending_set.clear();
            for &key in prioritized_keys {
                if self.cache.contains_key(&key)
                    || self.active_fetches.contains(&key)
                    || self.failed_keys.contains(&key)
                    || tile_url_for_key(&key).is_none()
                    || guard.pending.len() >= 256
                {
                    continue;
                }
                if guard.pending_set.insert(key) {
                    guard.pending.push_back(key);
                    self.active_fetches.insert(key);
                    enqueued += 1;
                }
            }
        }
        if enqueued > 0 {
            self.queue.1.notify_all();
        }
        enqueued
    }

    /// Clear all pending (not yet started) queued requests immediately (e.g., on instant teleport).
    pub fn clear_pending_requests(&mut self) {
        if let Ok(mut guard) = self.queue.0.lock() {
            for old in guard.pending.drain(..) {
                self.active_fetches.remove(&old);
            }
            guard.pending_set.clear();
        }
    }

    /// Queue a non-blocking background fetch for `key` if not already cached or in flight.
    pub fn request_tile(&mut self, key: TileKey) -> bool {
        if self.cache.contains_key(&key)
            || self.active_fetches.contains(&key)
            || self.failed_keys.contains(&key)
            || tile_url_for_key(&key).is_none()
        {
            return false;
        }
        let pushed = if let Ok(mut guard) = self.queue.0.lock() {
            if guard.pending.len() < 256 && guard.pending_set.insert(key) {
                guard.pending.push_back(key);
                self.active_fetches.insert(key);
                true
            } else {
                false
            }
        } else {
            false
        };
        if pushed {
            self.queue.1.notify_one();
        }
        pushed
    }

    /// Drain all completed background fetches into the bounded LRU RAM cache (non-blocking!).
    pub fn poll_completed(&mut self) -> usize {
        let mut loaded = 0usize;
        while let Ok((key, result)) = self.resp_rx.try_recv() {
            self.active_fetches.remove(&key);
            match result {
                Ok(bytes) => {
                    self.insert_cached(key, bytes);
                    loaded += 1;
                }
                Err(_) => {
                    self.failed_keys.insert(key);
                }
            }
        }
        loaded
    }

    /// Resolve `key` immediately from RAM cache, falling back gracefully to the sharpest cached
    /// ancestor `(z', x', y')` with exact sub-UV rectangle `[u0, v0, u1, v1]` (zero blank patches!).
    pub fn resolve_with_fallback(&mut self, key: TileKey) -> Option<ResolvedTile> {
        self.access_tick += 1;
        let tick = self.access_tick;
        if let Some(entry) = self.cache.get_mut(&key) {
            entry.last_access_tick = tick;
            self.hits += 1;
            return Some(ResolvedTile {
                resolved_key: key,
                bytes: Arc::clone(&entry.bytes),
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                is_exact: true,
            });
        }
        self.misses += 1;

        // Walk up quadtree ancestors accumulating exact child sub-UV crop
        let mut cur = key;
        let mut u0 = 0.0_f32;
        let mut v0 = 0.0_f32;
        let mut scale = 1.0_f32;
        while let Some(parent) = cur.parent() {
            let qx = (cur.x & 1) as f32;
            let qy = (cur.y & 1) as f32;
            u0 = u0 * 0.5 + qx * 0.5;
            v0 = v0 * 0.5 + qy * 0.5;
            scale *= 0.5;
            if let Some(entry) = self.cache.get_mut(&parent) {
                entry.last_access_tick = tick;
                return Some(ResolvedTile {
                    resolved_key: parent,
                    bytes: Arc::clone(&entry.bytes),
                    uv_rect: [u0, v0, u0 + scale, v0 + scale],
                    is_exact: false,
                });
            }
            cur = parent;
        }
        None
    }

    pub fn stats(&self) -> TileCacheStats {
        TileCacheStats {
            cached_tiles: self.cache.len(),
            used_bytes: self.used_bytes,
            budget_bytes: self.budget_bytes,
            in_flight: self.active_fetches.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    pub fn disk_cache_dir(&self) -> Option<&Path> {
        self.disk_cache_dir.as_deref()
    }

    fn evict_to_budget(&mut self) {
        while self.used_bytes > self.budget_bytes && !self.cache.is_empty() {
            let oldest_key = self
                .cache
                .iter()
                .min_by_key(|(_, v)| v.last_access_tick)
                .map(|(&k, _)| k);
            if let Some(k) = oldest_key
                && let Some(removed) = self.cache.remove(&k)
            {
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes.len());
                self.evictions += 1;
            } else {
                break;
            }
        }
    }
}

fn disk_tile_path(root: &Path, key: &TileKey) -> PathBuf {
    root.join(format!("{:?}", key.layer))
        .join(key.z.to_string())
        .join(key.x.to_string())
        .join(format!("{}.{}", key.y, key.layer.file_ext()))
}
