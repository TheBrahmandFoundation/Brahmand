#![forbid(unsafe_code)]

//! Fixed-Budget GPU `Texture2DArray` Planetary Tile Atlas (`TileAtlasGpu`) for Pillar A & Pillar E.
//!
//! Stores decoded `256x256` RGBA8 satellite/NASA-Trek imagery tiles AND linear Terrarium RGB DEM
//! height tiles inside a single strictly bounded GPU texture array (`64` layers = `16 MiB` VRAM,
//! zero per-frame texture allocations, instant LRU slot reuse!).

use std::collections::HashMap;
use std::sync::Arc;

use brahmand_kernel::TileKey;

/// Fixed per-tile texture resolution (`256x256` matches Esri, NASA GIBS, AWS Terrarium & NASA Trek).
pub const TILE_ATLAS_DIM: u32 = 256;
/// Fixed bounded GPU atlas layer count (`256 * 256 * 256 * 4 = 64 MiB` strict VRAM ceiling:
/// comfortably holds 128 imagery + 128 Terrarium DEM tiles simultaneously with ZERO intra-frame eviction!).
pub const TILE_ATLAS_CAPACITY: u32 = 256;

struct AtlasSlot {
    key: TileKey,
    last_used_tick: u64,
}

/// Strictly bounded GPU `Texture2DArray` tile cache with LRU slot eviction.
pub struct TileAtlasGpu {
    texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    slots: Vec<Option<AtlasSlot>>,
    by_key: HashMap<TileKey, u32>,
    tick: u64,
}

impl TileAtlasGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let size = wgpu::Extent3d {
            width: TILE_ATLAS_DIM,
            height: TILE_ATLAS_DIM,
            depth_or_array_layers: TILE_ATLAS_CAPACITY,
        };
        // Linear `Rgba8Unorm` preserves exact Terrarium DEM bytes `(R*256 + G + B/256) - 32768`
        // while `patch_fs` converts sRGB satellite imagery via `pow(rgb, 2.2)`.
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("brahmand_planetary_tile_atlas"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Seed layer 0 with neutral sea-level Terrarium (`128, 0, 0, 255`) so unbound reads are deterministic
        let neutral: Vec<u8> = [128u8, 0, 0, 255]
            .into_iter()
            .cycle()
            .take((TILE_ATLAS_DIM * TILE_ATLAS_DIM * 4) as usize)
            .collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &neutral,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * TILE_ATLAS_DIM),
                rows_per_image: Some(TILE_ATLAS_DIM),
            },
            wgpu::Extent3d {
                width: TILE_ATLAS_DIM,
                height: TILE_ATLAS_DIM,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("brahmand_planetary_tile_atlas_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let mut slots = Vec::with_capacity(TILE_ATLAS_CAPACITY as usize);
        for _ in 0..TILE_ATLAS_CAPACITY {
            slots.push(None);
        }
        Self {
            texture,
            view,
            slots,
            by_key: HashMap::new(),
            tick: 0,
        }
    }

    /// Return existing GPU atlas layer for `key`, or decode `encoded_bytes` (`PNG`/`JPEG`) and upload
    /// into an available / LRU-evicted layer (strictly bounded VRAM!).
    pub fn get_or_upload(
        &mut self,
        queue: &wgpu::Queue,
        key: TileKey,
        encoded_bytes: &Arc<[u8]>,
    ) -> Option<u32> {
        self.tick += 1;
        if let Some(&layer) = self.by_key.get(&key) {
            if let Some(slot) = self.slots[layer as usize].as_mut() {
                slot.last_used_tick = self.tick;
            }
            return Some(layer);
        }

        let img = image::load_from_memory(encoded_bytes).ok()?;
        let rgba = if img.width() == TILE_ATLAS_DIM && img.height() == TILE_ATLAS_DIM {
            img.to_rgba8()
        } else {
            img.resize_exact(
                TILE_ATLAS_DIM,
                TILE_ATLAS_DIM,
                image::imageops::FilterType::Triangle,
            )
            .to_rgba8()
        };

        // Allocate first free layer (reserve layer 0 for fallback neutral) or evict LRU slot
        let layer = self
            .slots
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(i, s)| s.is_none().then_some(i as u32))
            .unwrap_or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .skip(1)
                    .min_by_key(|(_, s)| s.as_ref().map(|e| e.last_used_tick).unwrap_or(0))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(1)
            });

        if let Some(old) = self.slots[layer as usize].take() {
            self.by_key.remove(&old.key);
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            rgba.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * TILE_ATLAS_DIM),
                rows_per_image: Some(TILE_ATLAS_DIM),
            },
            wgpu::Extent3d {
                width: TILE_ATLAS_DIM,
                height: TILE_ATLAS_DIM,
                depth_or_array_layers: 1,
            },
        );

        self.slots[layer as usize] = Some(AtlasSlot {
            key,
            last_used_tick: self.tick,
        });
        self.by_key.insert(key, layer);
        Some(layer)
    }

    pub fn used_slots(&self) -> usize {
        self.by_key.len()
    }
}
