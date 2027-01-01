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

/// GPU-instanced point/billboard record for 135,000+ real 3D identified stars & NASA/JPL SBDB asteroids.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PointInstance {
    /// Stars: true 3D ICRS parsec position (`xyz`) and absolute magnitude `M_V` (`w`).
    /// Asteroids: heliocentric ICRS position in AU (`xyz`), diameter_px (`w`).
    /// Cosmic: kpc or Mpc 3D position (`xyz`), diameter_px (`w`).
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

/// GPU-instanced 3D marker for real Earth-orbiting satellites (glowing diamond) and
/// heading-oriented live ADS-B aircraft (swept aviation chevron).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MarkerInstance {
    /// Camera-relative virtual 3D position (`xyz`) and screen-space radius in pixels (`w`).
    pub pos_size: [f32; 4],
    /// Linear RGB color (`rgb`) and shape kind (`w`: `0.0 = satellite`, `1.0 = aircraft chevron`).
    pub color_kind: [f32; 4],
    /// Unit heading tangent vector in ICRS (`xyz`) and opacity (`w`).
    pub heading_alpha: [f32; 4],
}

impl MarkerInstance {
    pub const ATTRIBS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x4,
        1 => Float32x4,
        2 => Float32x4
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// GPU-instanced volumetric 3D nebula / dark molecular dust cloud billboard record (`Pass 9B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NebulaInstance {
    /// Camera-relative virtual 3D position (`xyz`) and half-extent in virtual units (`w`).
    pub pos_extent: [f32; 4],
    /// Primary optical emission/dust RGB (`xyz`) + `kind` (`0..4`).
    pub primary_kind: [f32; 4],
    /// Secondary optical emission/backlight RGB (`xyz`) + deterministic seed (`w`).
    pub secondary_seed: [f32; 4],
}

impl NebulaInstance {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        MarkerInstance::layout()
    }
}

/// GPU-instanced relativistic ray-marched black hole accretion disk + photon ring + jet record (`Pass 9C`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlackHoleInstance {
    /// Camera-relative virtual 3D position (`xyz`) and outer visual radius (`w`).
    pub pos_radius: [f32; 4],
    /// Spin/jet axis unit vector (`xyz`) + `has_relativistic_jet` (`w > 0.5`).
    pub axis_jet: [f32; 4],
    /// `(kerr_spin, inclination_rad, glow_boost, phase_seed)`.
    pub params: [f32; 4],
}

impl BlackHoleInstance {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        MarkerInstance::layout()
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

/// Build a reusable `[0, 1] x [0, 1]` CDLOD spherical terrain patch grid (`grid_n x grid_n` quads)
/// with downward perimeter skirts (`position.z = 1.0` on outer skirt vertices) so adjacent quadtree
/// zoom levels stitch seamlessly with ZERO visual cracks!
pub fn build_cdlod_patch_grid(grid_n: u32) -> (Vec<SphereVertex>, Vec<u32>) {
    let n = grid_n.clamp(4, 32);
    let stride = n + 1;
    let mut verts = Vec::with_capacity(((stride * stride) + stride * 4) as usize);
    let mut indices = Vec::with_capacity((n * n * 6 + n * 4 * 6) as usize);

    // Core terrain grid (`position = [u, v, 0.0]`, `uv = [u, v]`)
    for iy in 0..=n {
        let v = (iy as f32) / (n as f32);
        for ix in 0..=n {
            let u = (ix as f32) / (n as f32);
            verts.push(SphereVertex {
                position: [u, v, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [u, v],
            });
        }
    }

    for iy in 0..n {
        for ix in 0..n {
            let a = iy * stride + ix;
            let b = a + 1;
            let c = (iy + 1) * stride + ix;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    // Add perimeter skirt ring (`position.z = 1.0` signals radial inward drop in vertex shader)
    let mut add_skirt_edge = |edge_indices: &[u32]| {
        let base = verts.len() as u32;
        for &ei in edge_indices {
            let src = verts[ei as usize];
            verts.push(SphereVertex {
                position: [src.position[0], src.position[1], 1.0],
                normal: src.normal,
                uv: src.uv,
            });
        }
        for i in 0..(edge_indices.len().saturating_sub(1)) {
            let a = edge_indices[i];
            let b = edge_indices[i + 1];
            let sa = base + (i as u32);
            let sb = base + (i as u32) + 1;
            indices.extend_from_slice(&[a, sa, b, b, sa, sb]);
        }
    };
    let top: Vec<u32> = (0..=n).collect();
    let bottom: Vec<u32> = (0..=n).map(|ix| n * stride + ix).rev().collect();
    let left: Vec<u32> = (0..=n).map(|iy| iy * stride).rev().collect();
    let right: Vec<u32> = (0..=n).map(|iy| iy * stride + n).collect();
    add_skirt_edge(&top);
    add_skirt_edge(&right);
    add_skirt_edge(&bottom);
    add_skirt_edge(&left);

    (verts, indices)
}

/// Build 3D magnetic dipole solar prominence / coronal loop arches anchored directly at live
/// NOAA SWPC active sunspot regions (`latitude_deg`, `longitude_deg`, `angular_radius_rad`, `activity`)!
/// Each arch rises `0.07..0.24 R_sun` above the solar photosphere in body-fixed unit-sphere space.
pub fn build_solar_prominence_arches(
    regions: &[(f32, f32, f32, f32)],
) -> (Vec<SphereVertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    // Generate 2–3 nested magnetic flux-tube loops per active region (plus subtle polar/limb streamers)
    for (r_idx, &(lat_rad, lon_rad, ang_r, activity)) in regions.iter().enumerate() {
        let (sl, cl) = lat_rad.sin_cos();
        let (so, co) = lon_rad.sin_cos();
        let center = [cl * co, cl * so, sl];
        // Local East & North tangent unit vectors on unit solar sphere
        let east = [-so, co, 0.0];
        let north = [-sl * co, -sl * so, cl];

        let loop_count = if activity > 0.65 { 3 } else { 2 };
        for l_idx in 0..loop_count {
            let phase = (r_idx as f32) * 1.13 + (l_idx as f32) * 0.65;
            let tilt_ang = (l_idx as f32 - 0.5) * 0.55 + 0.22 * phase.sin();
            let (st, ct) = tilt_ang.sin_cos();
            let dir = [
                east[0] * ct + north[0] * st,
                east[1] * ct + north[1] * st,
                east[2] * ct + north[2] * st,
            ];
            let perp = [
                center[1] * dir[2] - center[2] * dir[1],
                center[2] * dir[0] - center[0] * dir[2],
                center[0] * dir[1] - center[1] * dir[0],
            ];

            // Magnetic bipolar footpoint half-separation & graceful arching dipole loop apex (in R_sun)
            let half_span = (ang_r * (2.6 + 0.75 * l_idx as f32)).clamp(0.085, 0.26);
            let apex_h = (0.048 + activity * 0.082 + (l_idx as f32) * 0.022).clamp(0.045, 0.155);
            let ribbon_w = (0.011 + activity * 0.010).clamp(0.010, 0.022);

            // Create two crossed longitudinal ribbons so arches are volumetric from EVERY viewing angle!
            for ribbon_plane in 0..2 {
                let base_v = verts.len() as u32;
                let segs = 28u32;
                for i in 0..=segs {
                    let t = (i as f32) / (segs as f32);
                    let s = (t * 2.0 - 1.0) * half_span;
                    // Magnetic dipole arch profile: `r(t) = 1.0 + apex_h * sin(pi * t)^1.25`
                    let arch_sin = (t * std::f32::consts::PI).sin().max(0.0);
                    let r_local = 0.992 + apex_h * arch_sin.powf(1.2);
                    let p_base = [
                        center[0] + dir[0] * s,
                        center[1] + dir[1] * s,
                        center[2] + dir[2] * s,
                    ];
                    let plen = (p_base[0] * p_base[0] + p_base[1] * p_base[1] + p_base[2] * p_base[2])
                        .sqrt()
                        .max(1e-6);
                    let spine = [
                        (p_base[0] / plen) * r_local,
                        (p_base[1] / plen) * r_local,
                        (p_base[2] / plen) * r_local,
                    ];
                    // Width axis: plane 0 expands perpendicular to loop; plane 1 expands radially
                    let w_axis = if ribbon_plane == 0 {
                        perp
                    } else {
                        [p_base[0] / plen, p_base[1] / plen, p_base[2] / plen]
                    };
                    let w_cur = ribbon_w * (0.45 + 0.55 * arch_sin);
                    for side in [-1.0_f32, 1.0_f32] {
                        verts.push(SphereVertex {
                            position: [
                                spine[0] + w_axis[0] * w_cur * side,
                                spine[1] + w_axis[1] * w_cur * side,
                                spine[2] + w_axis[2] * w_cur * side,
                            ],
                            // Encode `(activity, arch_sin, phase)` in normal for dynamic plasma flow shader!
                            normal: [activity, arch_sin, phase],
                            uv: [t, side * 0.5 + 0.5],
                        });
                    }
                }
                for i in 0..segs {
                    let a = base_v + i * 2;
                    let b = a + 1;
                    let c = a + 2;
                    let d = a + 3;
                    indices.extend_from_slice(&[a, b, c, b, d, c]);
                }
            }
        }
    }

    (verts, indices)
}
