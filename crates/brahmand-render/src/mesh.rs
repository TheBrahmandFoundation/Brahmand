//! Procedural High-Tessellation Unit Ellipsoid, Saturn Ring Disk & Orbital Line GPU Meshes.

use bytemuck::{Pod, Zeroable};

/// Vertex for oblate/triaxial planetary globes & Saturn ring disks.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SphereVertex {
    /// Unit sphere position in body-fixed equatorial coordinates (`+Z = North Pole`, `+X = Prime Meridian`).
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl SphereVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// GPU-instanced point/billboard record for 60,000+ real 3D ESA Gaia DR3 stars & NASA/JPL SBDB asteroids.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PointInstance {
    /// Stars: unit ICRS direction (`xyz`), diameter_px (`w`).
    /// Asteroids: heliocentric ICRS position in AU (`xyz`), diameter_px (`w`).
    pub pos_size: [f32; 4],
    /// Planckian linear RGB color (`rgb`), intensity / opacity (`a`).
    pub color_alpha: [f32; 4],
}

impl PointInstance {
    pub const ATTRIBS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
        0 => Float32x4,
        1 => Float32x4
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Vertex for razor-thin real DE440 orbital trajectory lines & AU pinpoint glares.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

impl LineVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x4
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Build a high-resolution equirectangular UV unit sphere aligned with NASA/IAU body-fixed frames:
/// `+Z = North Pole (lat +90°)`, `+X = Prime Meridian (lon 0°, u = 0.5)`, `+Y = 90° East`.
pub fn build_unit_sphere(lon_segments: u32, lat_segments: u32) -> (Vec<SphereVertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(((lon_segments + 1) * (lat_segments + 1)) as usize);
    let mut indices = Vec::with_capacity((lon_segments * lat_segments * 6) as usize);

    for lat in 0..=lat_segments {
        let v = (lat as f32) / (lat_segments as f32);
        // v=0 -> North Pole (+Z), v=1 -> South Pole (-Z) matching standard NASA equirectangular maps
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = theta.sin_cos();

        for lon in 0..=lon_segments {
            let u = (lon as f32) / (lon_segments as f32);
            // u=0 -> -180° W, u=0.5 -> 0° Prime Meridian (+X), u=1 -> +180° E
            let phi = (u - 0.5) * std::f32::consts::TAU;
            let (sin_p, cos_p) = phi.sin_cos();

            let x = sin_t * cos_p;
            let y = sin_t * sin_p;
            let z = cos_t;

            verts.push(SphereVertex {
                position: [x, y, z],
                normal: [x, y, z],
                uv: [u, v],
            });
        }
    }

    let stride = lon_segments + 1;
    for lat in 0..lat_segments {
        for lon in 0..lon_segments {
            let a = lat * stride + lon;
            let b = a + 1;
            let c = (lat + 1) * stride + lon;
            let d = c + 1;

            // Outward-facing counter-clockwise winding
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    (verts, indices)
}

/// Build Saturn's physical annular ring disk in body-fixed equatorial plane (`z = 0`),
/// spanning exact normalized equatorial radii `inner_r = 1.110` (D-ring `66,900 km`) to
/// `outer_r = 2.327` (F-ring `140,220 km`). `uv.x` maps `0.0 -> inner`, `1.0 -> outer`.
pub fn build_saturn_ring_disk(segments: u32, inner_r: f32, outer_r: f32) -> (Vec<SphereVertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(((segments + 1) * 2) as usize);
    let mut indices = Vec::with_capacity((segments * 6) as usize);

    for i in 0..=segments {
        let t = (i as f32) / (segments as f32);
        let ang = t * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();

        verts.push(SphereVertex {
            position: [inner_r * c, inner_r * s, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, t],
        });
        verts.push(SphereVertex {
            position: [outer_r * c, outer_r * s, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [1.0, t],
        });
    }

    for i in 0..segments {
        let a = i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a, b, c, b, d, c]);
    }

    (verts, indices)
}
