#![forbid(unsafe_code)]

//! Pillar E — Adaptive 4-Tier Performance & Old-Device Efficiency Engine + `O(log N)` Spatial Octree.
//!
//! Guarantees smooth, responsive real-physics rendering across everything from legacy laptops &
//! older integrated-GPU phones (`Tier 0 <= 64 MiB` tile budget) up to Apple Silicon & XR headsets
//! (`Tier 3 <= 512 MiB`):
//! - 4 deterministic `PerformanceTier` presets with strict VRAM/RAM/patch/draw-call caps.
//! - Automatic rolling EMA `FrameTimeGovernor` with hysteresis to prevent frame-time oscillation.
//! - Cache-friendly flat-array `SpatialOctree` (`O(log N)` frustum & ray queries over `83,000+`
//!   Gaia DR3 stars, Exoplanet Host Systems, OpenNGC & Cosmicflows-4 galaxies with ZERO per-frame
//!   heap allocations!).

use serde::{Deserialize, Serialize};

/// Adaptive hardware performance tier (from old phones/integrated GPUs to Apple Silicon & XR).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PerformanceTier {
    /// Legacy / Old Phone & Old Integrated GPU (`<= 64 MiB` tile cache, lightweight single-pass WGSL).
    Tier0Legacy = 0,
    /// Balanced Laptop / Mid-Range Mobile (`<= 128 MiB` tile cache).
    Tier1Balanced = 1,
    /// High Desktop / Modern Tablet (`<= 256 MiB` tile cache).
    Tier2High = 2,
    /// Cinema / Apple Silicon Metal / Spatial XR (`<= 512 MiB` tile cache, full volumetric corona & DEM).
    Tier3Cinema = 3,
}

/// Hard resource & LOD budget enforced by each `PerformanceTier`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TierBudget {
    pub tier: PerformanceTier,
    pub short_label: &'static str,
    pub full_label: &'static str,
    /// Strict maximum RAM tile cache budget in bytes (`Tier 0 <= 64 MiB`).
    pub tile_cache_budget_bytes: usize,
    /// Maximum simultaneous GPU 2D texture-array atlas slots for planetary tiles.
    pub gpu_atlas_slots: u32,
    /// Maximum active CDLOD spherical quadtree patches drawn per frame.
    pub max_quadtree_patches: usize,
    /// Maximum WebMercator / Equirectangular quadtree refinement zoom level.
    pub max_quadtree_zoom: u8,
    /// Target Screen-Space Error threshold in pixels (smaller = sharper).
    pub sse_threshold_px: f64,
    /// Maximum instanced stars drawn in one batched draw call.
    pub max_stars: usize,
    /// Maximum instanced asteroids drawn in one batched draw call.
    pub max_asteroids: usize,
    /// Maximum instanced Earth-orbiting satellites propagated & drawn per frame.
    pub max_satellites: usize,
    /// Maximum instanced live ADS-B aircraft dead-reckoned & drawn per frame.
    pub max_flights: usize,
    /// Maximum instanced cosmic/galaxy points drawn in batched draw calls.
    pub max_cosmic_points: usize,
    /// Maximum combined instanced draw calls for all star + exoplanet + OpenNGC + Cosmicflows clouds.
    pub max_instanced_cosmic_draws: usize,
    /// WGSL shader LOD level (`0.0 = Legacy`, `1.0 = Balanced`, `2.0 = High`, `3.0 = Cinema`).
    pub shader_lod: f32,
    /// Target frame time budget in milliseconds.
    pub target_frame_ms: f64,
}

impl PerformanceTier {
    pub const ALL: [PerformanceTier; 4] = [
        PerformanceTier::Tier0Legacy,
        PerformanceTier::Tier1Balanced,
        PerformanceTier::Tier2High,
        PerformanceTier::Tier3Cinema,
    ];

    pub fn budget(self) -> TierBudget {
        match self {
            PerformanceTier::Tier0Legacy => TierBudget {
                tier: self,
                short_label: "T0 Legacy",
                full_label: "Tier 0 · Legacy / Old Phone (<=64 MiB)",
                tile_cache_budget_bytes: 64 * 1024 * 1024,
                gpu_atlas_slots: 32,
                max_quadtree_patches: 48,
                max_quadtree_zoom: 15,
                sse_threshold_px: 14.0,
                max_stars: 8_000,
                max_asteroids: 8_000,
                max_satellites: 500,
                max_flights: 500,
                max_cosmic_points: 12_000,
                max_instanced_cosmic_draws: 5,
                shader_lod: 0.0,
                target_frame_ms: 16.67,
            },
            PerformanceTier::Tier1Balanced => TierBudget {
                tier: self,
                short_label: "T1 Balanced",
                full_label: "Tier 1 · Balanced (<=128 MiB)",
                tile_cache_budget_bytes: 128 * 1024 * 1024,
                gpu_atlas_slots: 64,
                max_quadtree_patches: 96,
                max_quadtree_zoom: 17,
                sse_threshold_px: 10.0,
                max_stars: 30_000,
                max_asteroids: 25_000,
                max_satellites: 2_000,
                max_flights: 2_500,
                max_cosmic_points: 24_000,
                max_instanced_cosmic_draws: 5,
                shader_lod: 1.0,
                target_frame_ms: 16.67,
            },
            PerformanceTier::Tier2High => TierBudget {
                tier: self,
                short_label: "T2 High",
                full_label: "Tier 2 · High (<=256 MiB)",
                tile_cache_budget_bytes: 256 * 1024 * 1024,
                gpu_atlas_slots: 96,
                max_quadtree_patches: 160,
                max_quadtree_zoom: 18,
                sse_threshold_px: 7.5,
                max_stars: 75_000,
                max_asteroids: 60_000,
                max_satellites: 6_000,
                max_flights: 6_000,
                max_cosmic_points: 45_000,
                max_instanced_cosmic_draws: 5,
                shader_lod: 2.0,
                target_frame_ms: 16.67,
            },
            PerformanceTier::Tier3Cinema => TierBudget {
                tier: self,
                short_label: "T3 Cinema",
                full_label: "Tier 3 · Cinema / Apple Silicon / XR (<=512 MiB)",
                tile_cache_budget_bytes: 512 * 1024 * 1024,
                gpu_atlas_slots: 128,
                max_quadtree_patches: 256,
                max_quadtree_zoom: 18,
                sse_threshold_px: 5.5,
                max_stars: 150_000,
                max_asteroids: 60_000,
                max_satellites: 15_000,
                max_flights: 12_000,
                max_cosmic_points: 80_000,
                max_instanced_cosmic_draws: 5,
                shader_lod: 3.0,
                target_frame_ms: 8.33,
            },
        }
    }

    pub fn step_down(self) -> Self {
        match self {
            Self::Tier3Cinema => Self::Tier2High,
            Self::Tier2High => Self::Tier1Balanced,
            Self::Tier1Balanced | Self::Tier0Legacy => Self::Tier0Legacy,
        }
    }

    pub fn step_up(self) -> Self {
        match self {
            Self::Tier0Legacy => Self::Tier1Balanced,
            Self::Tier1Balanced => Self::Tier2High,
            Self::Tier2High | Self::Tier3Cinema => Self::Tier3Cinema,
        }
    }
}

/// Automatic rolling-EMA Frame-Time Governor that smoothly steps performance tiers down on
/// struggling/old devices and restores higher quality when sustained GPU headroom returns.
#[derive(Debug, Clone)]
pub struct FrameTimeGovernor {
    pub active_tier: PerformanceTier,
    pub auto_enabled: bool,
    pub ema_frame_ms: f64,
    pub target_frame_ms: f64,
    over_budget_streak: u32,
    under_budget_streak: u32,
}

impl FrameTimeGovernor {
    pub fn new(initial_tier: PerformanceTier, auto_enabled: bool) -> Self {
        let target = initial_tier.budget().target_frame_ms.max(16.67);
        Self {
            active_tier: initial_tier,
            auto_enabled,
            ema_frame_ms: target * 0.5,
            target_frame_ms: target,
            over_budget_streak: 0,
            under_budget_streak: 0,
        }
    }

    pub fn set_manual_tier(&mut self, tier: PerformanceTier) {
        self.active_tier = tier;
        self.auto_enabled = false;
        self.over_budget_streak = 0;
        self.under_budget_streak = 0;
    }

    /// Record one completed frame duration (`ms`). Returns `Some(new_tier)` if the tier changed.
    pub fn record_frame_ms(&mut self, frame_ms: f64) -> Option<PerformanceTier> {
        let clamped = frame_ms.clamp(0.1, 250.0);
        self.ema_frame_ms = self.ema_frame_ms * 0.88 + clamped * 0.12;
        if !self.auto_enabled {
            return None;
        }
        // Step down quickly after 24 sustained heavy frames (> 1.35x budget)
        if self.ema_frame_ms > self.target_frame_ms * 1.35 {
            self.over_budget_streak += 1;
            self.under_budget_streak = 0;
            if self.over_budget_streak >= 24 {
                self.over_budget_streak = 0;
                let next = self.active_tier.step_down();
                if next != self.active_tier {
                    self.active_tier = next;
                    return Some(next);
                }
            }
        } else if self.ema_frame_ms < self.target_frame_ms * 0.58 {
            // Step up conservatively after 90 smooth frames (< 58% budget) to avoid oscillation
            self.under_budget_streak += 1;
            self.over_budget_streak = 0;
            if self.under_budget_streak >= 90 {
                self.under_budget_streak = 0;
                let next = self.active_tier.step_up();
                if next != self.active_tier {
                    self.active_tier = next;
                    return Some(next);
                }
            }
        } else {
            self.over_budget_streak = self.over_budget_streak.saturating_sub(1);
            self.under_budget_streak = self.under_budget_streak.saturating_sub(1);
        }
        None
    }
}

/// Catalog domain tag inside the unified `SpatialOctree`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CelestialCatalogKind {
    GaiaStar,
    IdentifiedStar,
    ExoplanetHostSystem,
    OpenNgcObject,
    CosmicflowsGalaxy,
}

/// Compact 24-byte spatial index record for `80,000+` celestial objects (`O(log N)` frustum culling).
#[derive(Debug, Clone, Copy)]
pub struct OctreeItem {
    pub id: u32,
    pub kind: CelestialCatalogKind,
    pub pos: [f32; 3],
    pub importance: f32,
}

/// Six normalized inward-facing camera frustum planes (`n · p + d >= 0` is inside).
#[derive(Debug, Clone, Copy)]
pub struct FrustumPlanes {
    pub planes: [[f32; 4]; 6],
}

impl FrustumPlanes {
    /// Build 6 exact frustum planes from camera origin, orthonormal basis, vertical FOV, aspect & far clip.
    #[allow(clippy::too_many_arguments)]
    pub fn from_camera(
        origin: [f32; 3],
        forward: [f32; 3],
        right: [f32; 3],
        up: [f32; 3],
        fov_y_rad: f32,
        aspect: f32,
        near_d: f32,
        far_d: f32,
    ) -> Self {
        let half_v = (0.5 * fov_y_rad).tan();
        let half_h = half_v * aspect.max(0.1);
        let mk = |n: [f32; 3], pt: [f32; 3]| -> [f32; 4] {
            let nn = norm3_f32(n);
            [nn[0], nn[1], nn[2], -(nn[0] * pt[0] + nn[1] * pt[1] + nn[2] * pt[2])]
        };
        let near_pt = [
            origin[0] + forward[0] * near_d,
            origin[1] + forward[1] * near_d,
            origin[2] + forward[2] * near_d,
        ];
        let far_pt = [
            origin[0] + forward[0] * far_d,
            origin[1] + forward[1] * far_d,
            origin[2] + forward[2] * far_d,
        ];
        let n_left = [
            forward[0] * half_h + right[0],
            forward[1] * half_h + right[1],
            forward[2] * half_h + right[2],
        ];
        let n_right = [
            forward[0] * half_h - right[0],
            forward[1] * half_h - right[1],
            forward[2] * half_h - right[2],
        ];
        let n_bottom = [
            forward[0] * half_v + up[0],
            forward[1] * half_v + up[1],
            forward[2] * half_v + up[2],
        ];
        let n_top = [
            forward[0] * half_v - up[0],
            forward[1] * half_v - up[1],
            forward[2] * half_v - up[2],
        ];
        Self {
            planes: [
                mk(forward, near_pt),
                mk([-forward[0], -forward[1], -forward[2]], far_pt),
                mk(n_left, origin),
                mk(n_right, origin),
                mk(n_bottom, origin),
                mk(n_top, origin),
            ],
        }
    }

    #[inline]
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p[0] >= 0.0 { max[0] } else { min[0] };
            let py = if p[1] >= 0.0 { max[1] } else { min[1] };
            let pz = if p[2] >= 0.0 { max[2] } else { min[2] };
            if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
struct OctreeNode {
    min: [f32; 3],
    max: [f32; 3],
    item_start: u32,
    item_count: u32,
    /// `0` means leaf; otherwise index of first child (`children[0..8]` contiguous or sparse).
    child_start: u32,
    child_count: u8,
}

/// Cache-friendly flat-array hierarchical 3D Spatial Octree (`O(log N)` frustum & ray queries,
/// zero per-frame heap allocations when paired with a caller scratch buffer!).
#[derive(Debug, Clone)]
pub struct SpatialOctree {
    nodes: Vec<OctreeNode>,
    items: Vec<OctreeItem>,
}

impl SpatialOctree {
    /// Build a balanced flat-array spatial octree over arbitrary 3D celestial catalog items.
    pub fn build(mut items: Vec<OctreeItem>, max_leaf_items: usize, max_depth: u8) -> Self {
        if items.is_empty() {
            return Self {
                nodes: Vec::new(),
                items,
            };
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for it in &items {
            for k in 0..3 {
                min[k] = min[k].min(it.pos[k]);
                max[k] = max[k].max(it.pos[k]);
            }
        }
        // Pad slightly to avoid degenerate zero-volume planes
        for k in 0..3 {
            if (max[k] - min[k]).abs() < 1e-4 {
                min[k] -= 0.5;
                max[k] += 0.5;
            }
        }

        let mut nodes = Vec::with_capacity((items.len() / max_leaf_items.max(16)).max(64));
        nodes.push(OctreeNode {
            min,
            max,
            item_start: 0,
            item_count: items.len() as u32,
            child_start: 0,
            child_count: 0,
        });

        let mut build_stack: Vec<(usize, u8)> = vec![(0, 0)];
        let leaf_cap = max_leaf_items.max(16);

        while let Some((node_idx, depth)) = build_stack.pop() {
            let start = nodes[node_idx].item_start as usize;
            let count = nodes[node_idx].item_count as usize;
            if count <= leaf_cap || depth >= max_depth {
                // Sort leaf items descending by importance so capped queries get brightest stars/galaxies first
                items[start..start + count].sort_by(|a, b| b.importance.total_cmp(&a.importance));
                continue;
            }

            let nmin = nodes[node_idx].min;
            let nmax = nodes[node_idx].max;
            let mid = [
                0.5 * (nmin[0] + nmax[0]),
                0.5 * (nmin[1] + nmax[1]),
                0.5 * (nmin[2] + nmax[2]),
            ];

            // Partition items in-place into 8 octants via a small temporary bucket vector
            let mut buckets: [Vec<OctreeItem>; 8] = Default::default();
            for it in &items[start..start + count] {
                let oct = (usize::from(it.pos[0] >= mid[0]))
                    | (usize::from(it.pos[1] >= mid[1]) << 1)
                    | (usize::from(it.pos[2] >= mid[2]) << 2);
                buckets[oct].push(*it);
            }

            let non_empty = buckets.iter().filter(|b| !b.is_empty()).count();
            if non_empty <= 1 {
                items[start..start + count].sort_by(|a, b| b.importance.total_cmp(&a.importance));
                continue;
            }

            let child_start = nodes.len() as u32;
            let mut cursor = start;
            let mut created = 0u8;
            for (oct, bucket) in buckets.into_iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                let blen = bucket.len();
                let mut cmin = [f32::INFINITY; 3];
                let mut cmax = [f32::NEG_INFINITY; 3];
                for (offset, it) in bucket.into_iter().enumerate() {
                    for k in 0..3 {
                        cmin[k] = cmin[k].min(it.pos[k]);
                        cmax[k] = cmax[k].max(it.pos[k]);
                    }
                    items[cursor + offset] = it;
                }
                let _ = oct;
                let c_idx = nodes.len();
                nodes.push(OctreeNode {
                    min: cmin,
                    max: cmax,
                    item_start: cursor as u32,
                    item_count: blen as u32,
                    child_start: 0,
                    child_count: 0,
                });
                build_stack.push((c_idx, depth + 1));
                cursor += blen;
                created += 1;
            }
            nodes[node_idx].child_start = child_start;
            nodes[node_idx].child_count = created;
        }

        Self { nodes, items }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Frustum-cull the octree into caller-owned `out` using caller-owned `stack` (ZERO per-frame
    /// heap allocations!). Stops cleanly once `max_items` visible objects are gathered.
    /// Returns `(nodes_visited, visible_items_emitted)`.
    pub fn query_frustum_into(
        &self,
        frustum: &FrustumPlanes,
        max_items: usize,
        stack: &mut Vec<usize>,
        out: &mut Vec<u32>,
    ) -> (usize, usize) {
        out.clear();
        stack.clear();
        if self.nodes.is_empty() || max_items == 0 {
            return (0, 0);
        }
        stack.push(0);
        let mut visited = 0usize;

        while let Some(idx) = stack.pop() {
            visited += 1;
            let node = &self.nodes[idx];
            if !frustum.intersects_aabb(node.min, node.max) {
                continue;
            }
            if node.child_count == 0 {
                let start = node.item_start as usize;
                let end = start + node.item_count as usize;
                for it in &self.items[start..end] {
                    if out.len() >= max_items {
                        return (visited, out.len());
                    }
                    out.push(it.id);
                }
            } else {
                let cs = node.child_start as usize;
                for c in 0..(node.child_count as usize) {
                    stack.push(cs + c);
                }
            }
        }
        (visited, out.len())
    }

    /// Ray-cone click-to-lock pick: finds the closest catalog object within `max_angular_rad` of ray.
    pub fn pick_nearest_ray(
        &self,
        ray_origin: [f32; 3],
        ray_dir: [f32; 3],
        max_angular_rad: f32,
        stack: &mut Vec<usize>,
    ) -> Option<OctreeItem> {
        if self.nodes.is_empty() {
            return None;
        }
        let dir = norm3_f32(ray_dir);
        let min_cos = max_angular_rad.cos();
        stack.clear();
        stack.push(0);

        let mut best: Option<(f32, OctreeItem)> = None;
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx];
            // Conservative bounding-sphere cone check for fast pruning
            let center = [
                0.5 * (node.min[0] + node.max[0]),
                0.5 * (node.min[1] + node.max[1]),
                0.5 * (node.min[2] + node.max[2]),
            ];
            let ext = [
                0.5 * (node.max[0] - node.min[0]),
                0.5 * (node.max[1] - node.min[1]),
                0.5 * (node.max[2] - node.min[2]),
            ];
            let radius = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt();
            let to_c = [
                center[0] - ray_origin[0],
                center[1] - ray_origin[1],
                center[2] - ray_origin[2],
            ];
            let dist_c = (to_c[0] * to_c[0] + to_c[1] * to_c[1] + to_c[2] * to_c[2]).sqrt();
            if dist_c > radius {
                let along = to_c[0] * dir[0] + to_c[1] * dir[1] + to_c[2] * dir[2];
                if along + radius < 0.0 {
                    continue;
                }
                let perp_sq = (dist_c * dist_c - along * along).max(0.0);
                let cone_r = along.max(0.0) * max_angular_rad.tan() + radius;
                if perp_sq > cone_r * cone_r {
                    continue;
                }
            }

            if node.child_count == 0 {
                let start = node.item_start as usize;
                let end = start + node.item_count as usize;
                for &it in &self.items[start..end] {
                    let v = [
                        it.pos[0] - ray_origin[0],
                        it.pos[1] - ray_origin[1],
                        it.pos[2] - ray_origin[2],
                    ];
                    let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    if d < 1e-6 {
                        continue;
                    }
                    let cos_a = (v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2]) / d;
                    if cos_a >= min_cos {
                        let score = cos_a + it.importance * 1e-4;
                        if best.map(|(bs, _)| score > bs).unwrap_or(true) {
                            best = Some((score, it));
                        }
                    }
                }
            } else {
                let cs = node.child_start as usize;
                for c in 0..(node.child_count as usize) {
                    stack.push(cs + c);
                }
            }
        }
        best.map(|(_, it)| it)
    }
}

fn norm3_f32(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}
