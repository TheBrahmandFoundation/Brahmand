#![forbid(unsafe_code)]

//! High-Detail Multi-Part Parametric Lit PBR 3D Meshes for Satellites & Commercial Airliners.
//!
//! Zero external crates, zero runtime asset bloat, `#![forbid(unsafe_code)]`:
//! Every craft is built in canonical right-handed vehicle local coordinates:
//! - `+Y` = Forward (velocity / aircraft nose)
//! - `+Z` = Up (local zenith / radial outward from Earth)
//! - `+X` = Starboard (right wing)
//! - Normalized so total wingspan / primary dimension equals `1.0` unit (`scale` instance parameter
//!   directly equals physical wingspan in virtual scene units, matching `1:1` meters at close range!).
//!
//! Vertex material IDs (`mat_id` in `mat_uv.x`):
//! - `0.0`: White aerospace composite / thermal blanket / airliner fuselage & wings
//! - `1.0`: Brushed titanium / aluminum structural truss / engine pylon / metallic bus
//! - `2.0`: Photovoltaic golden-sapphire solar cell array (Sun-reflective anisotropic grid!)
//! - `3.0`: Dark carbon / optical aperture / cockpit windscreen / turbofan intake
//! - `4.0`: Port red aviation navigation light (emissive)
//! - `5.0`: Starboard green aviation navigation light (emissive)
//! - `6.0`: Pulsing white tail anti-collision strobe / cyan spacecraft Hall ion thruster glow

use bytemuck::{Pod, Zeroable};

use brahmand_kernel::CraftClass;

/// Per-vertex layout for lit 3D PBR spacecraft & airliner meshes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CraftVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// `[mat_id, grid_u, grid_v, shade_hint]`
    pub mat_uv: [f32; 4],
}

impl CraftVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x4
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Per-instance GPU transform & optical record for one 3D spacecraft or airliner.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CraftInstance {
    /// Camera-relative virtual 3D position (`xyz`) and uniform scale (`w`, wingspan in virtual units).
    pub pos_scale: [f32; 4],
    /// Unit forward vector (`+Y` local -> world `xyz`) and focus highlight boost (`w`: `0..1`).
    pub forward_focus: [f32; 4],
    /// Unit up vector (`+Z` local -> world `xyz`, including aircraft turn bank!) and sunlit factor (`w`: `0.25..1.0`).
    pub up_sunlit: [f32; 4],
    /// Accent livery / regime tint (`rgb`) and craft phase / strobe seed (`w`).
    pub tint_phase: [f32; 4],
}

impl CraftInstance {
    pub const ATTRIBS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        3 => Float32x4,
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBS,
        }
    }
}

const MAT_WHITE: f32 = 0.0;
const MAT_METAL: f32 = 1.0;
const MAT_SOLAR: f32 = 2.0;
const MAT_DARK: f32 = 3.0;
const MAT_NAV_RED: f32 = 4.0;
const MAT_NAV_GREEN: f32 = 5.0;
const MAT_STROBE_ION: f32 = 6.0;
const MAT_GOLD: f32 = 7.0;
const MAT_KAPTON_SILVER: f32 = 8.0;

struct MeshBuilder {
    verts: Vec<CraftVertex>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            verts: Vec::with_capacity(512),
            indices: Vec::with_capacity(1_536),
        }
    }

    fn finish(self) -> (Vec<CraftVertex>, Vec<u32>) {
        (self.verts, self.indices)
    }

    /// Push a crisp oriented rectangular box (`center`, half-extents `hx, hy, hz`).
    fn add_box(&mut self, c: [f32; 3], h: [f32; 3], mat: f32, shade: f32) {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            // +X
            (
                [1.0, 0.0, 0.0],
                [
                    [c[0] + h[0], c[1] - h[1], c[2] - h[2]],
                    [c[0] + h[0], c[1] + h[1], c[2] - h[2]],
                    [c[0] + h[0], c[1] + h[1], c[2] + h[2]],
                    [c[0] + h[0], c[1] - h[1], c[2] + h[2]],
                ],
            ),
            // -X
            (
                [-1.0, 0.0, 0.0],
                [
                    [c[0] - h[0], c[1] + h[1], c[2] - h[2]],
                    [c[0] - h[0], c[1] - h[1], c[2] - h[2]],
                    [c[0] - h[0], c[1] - h[1], c[2] + h[2]],
                    [c[0] - h[0], c[1] + h[1], c[2] + h[2]],
                ],
            ),
            // +Y
            (
                [0.0, 1.0, 0.0],
                [
                    [c[0] + h[0], c[1] + h[1], c[2] - h[2]],
                    [c[0] - h[0], c[1] + h[1], c[2] - h[2]],
                    [c[0] - h[0], c[1] + h[1], c[2] + h[2]],
                    [c[0] + h[0], c[1] + h[1], c[2] + h[2]],
                ],
            ),
            // -Y
            (
                [0.0, -1.0, 0.0],
                [
                    [c[0] - h[0], c[1] - h[1], c[2] - h[2]],
                    [c[0] + h[0], c[1] - h[1], c[2] - h[2]],
                    [c[0] + h[0], c[1] - h[1], c[2] + h[2]],
                    [c[0] - h[0], c[1] - h[1], c[2] + h[2]],
                ],
            ),
            // +Z
            (
                [0.0, 0.0, 1.0],
                [
                    [c[0] - h[0], c[1] - h[1], c[2] + h[2]],
                    [c[0] + h[0], c[1] - h[1], c[2] + h[2]],
                    [c[0] + h[0], c[1] + h[1], c[2] + h[2]],
                    [c[0] - h[0], c[1] + h[1], c[2] + h[2]],
                ],
            ),
            // -Z
            (
                [0.0, 0.0, -1.0],
                [
                    [c[0] - h[0], c[1] + h[1], c[2] - h[2]],
                    [c[0] + h[0], c[1] + h[1], c[2] - h[2]],
                    [c[0] + h[0], c[1] - h[1], c[2] - h[2]],
                    [c[0] - h[0], c[1] - h[1], c[2] - h[2]],
                ],
            ),
        ];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (n, pts) in faces {
            let base = self.verts.len() as u32;
            for (p, uv) in pts.iter().zip(uvs.iter()) {
                self.verts.push(CraftVertex {
                    position: *p,
                    normal: n,
                    mat_uv: [mat, uv[0], uv[1], shade],
                });
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    /// Push a tapered cylinder / cone segment along arbitrary axis (`p0 -> p1`, radii `r0 -> r1`).
    #[allow(clippy::too_many_arguments)]
    fn add_tapered_cylinder(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        r0: f32,
        r1: f32,
        segs: u32,
        mat: f32,
        shade: f32,
        cap_ends: bool,
    ) {
        let axis = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if len < 1e-6 {
            return;
        }
        let dir = [axis[0] / len, axis[1] / len, axis[2] / len];
        let ref_v = if dir[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let u = norm3(cross3(ref_v, dir));
        let v = norm3(cross3(dir, u));

        let base = self.verts.len() as u32;
        let slope = (r0 - r1) / len;
        for i in 0..=segs {
            let frac = (i as f32) / (segs as f32);
            let ang = frac * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            let rad_dir = [
                u[0] * ca + v[0] * sa,
                u[1] * ca + v[1] * sa,
                u[2] * ca + v[2] * sa,
            ];
            let n = norm3([
                rad_dir[0] + dir[0] * slope,
                rad_dir[1] + dir[1] * slope,
                rad_dir[2] + dir[2] * slope,
            ]);
            self.verts.push(CraftVertex {
                position: [
                    p0[0] + rad_dir[0] * r0,
                    p0[1] + rad_dir[1] * r0,
                    p0[2] + rad_dir[2] * r0,
                ],
                normal: n,
                mat_uv: [mat, frac, 0.0, shade],
            });
            self.verts.push(CraftVertex {
                position: [
                    p1[0] + rad_dir[0] * r1,
                    p1[1] + rad_dir[1] * r1,
                    p1[2] + rad_dir[2] * r1,
                ],
                normal: n,
                mat_uv: [mat, frac, 1.0, shade],
            });
        }
        for i in 0..segs {
            let a = base + i * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            self.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }

        if cap_ends {
            if r0 > 1e-5 {
                let c_idx = self.verts.len() as u32;
                let n0 = [-dir[0], -dir[1], -dir[2]];
                self.verts.push(CraftVertex {
                    position: p0,
                    normal: n0,
                    mat_uv: [mat, 0.5, 0.5, shade],
                });
                for i in 0..=segs {
                    let ang = ((i as f32) / (segs as f32)) * std::f32::consts::TAU;
                    let (sa, ca) = ang.sin_cos();
                    let p = [
                        p0[0] + (u[0] * ca + v[0] * sa) * r0,
                        p0[1] + (u[1] * ca + v[1] * sa) * r0,
                        p0[2] + (u[2] * ca + v[2] * sa) * r0,
                    ];
                    self.verts.push(CraftVertex {
                        position: p,
                        normal: n0,
                        mat_uv: [mat, 0.5, 0.5, shade],
                    });
                }
                for i in 0..segs {
                    self.indices
                        .extend_from_slice(&[c_idx, c_idx + 1 + i + 1, c_idx + 1 + i]);
                }
            }
            if r1 > 1e-5 {
                let c_idx = self.verts.len() as u32;
                self.verts.push(CraftVertex {
                    position: p1,
                    normal: dir,
                    mat_uv: [mat, 0.5, 0.5, shade],
                });
                for i in 0..=segs {
                    let ang = ((i as f32) / (segs as f32)) * std::f32::consts::TAU;
                    let (sa, ca) = ang.sin_cos();
                    let p = [
                        p1[0] + (u[0] * ca + v[0] * sa) * r1,
                        p1[1] + (u[1] * ca + v[1] * sa) * r1,
                        p1[2] + (u[2] * ca + v[2] * sa) * r1,
                    ];
                    self.verts.push(CraftVertex {
                        position: p,
                        normal: dir,
                        mat_uv: [mat, 0.5, 0.5, shade],
                    });
                }
                for i in 0..segs {
                    self.indices
                        .extend_from_slice(&[c_idx, c_idx + 1 + i, c_idx + 1 + i + 1]);
                }
            }
        }
    }

    /// Push a swept aerodynamic airfoil prism (root leading/trailing -> tip leading/trailing, thickness `t`).
    #[allow(clippy::too_many_arguments)]
    fn add_swept_wing(
        &mut self,
        root_le: [f32; 3],
        root_te: [f32; 3],
        tip_le: [f32; 3],
        tip_te: [f32; 3],
        half_thick_root: f32,
        half_thick_tip: f32,
        mat: f32,
        shade: f32,
    ) {
        let up_r = [0.0, 0.0, half_thick_root];
        let up_t = [0.0, 0.0, half_thick_tip];
        let pts_top = [
            add3(root_le, up_r),
            add3(tip_le, up_t),
            add3(tip_te, up_t),
            add3(root_te, up_r),
        ];
        let pts_bot = [
            sub3(root_le, up_r),
            sub3(root_te, up_r),
            sub3(tip_te, up_t),
            sub3(tip_le, up_t),
        ];
        self.add_quad(pts_top, mat, shade);
        self.add_quad(pts_bot, mat, shade);
        // Leading edge, trailing edge, tip cap
        self.add_quad([pts_top[0], pts_bot[0], pts_bot[3], pts_top[1]], mat, shade);
        self.add_quad([pts_top[2], pts_bot[2], pts_bot[1], pts_top[3]], mat, shade);
        self.add_quad([pts_top[1], pts_bot[3], pts_bot[2], pts_top[2]], mat, shade);
    }

    /// Push a swept vertical fin prism (`x_half` thickness at root -> tip).
    #[allow(clippy::too_many_arguments)]
    fn add_vertical_fin(
        &mut self,
        root_le: [f32; 3],
        root_te: [f32; 3],
        tip_le: [f32; 3],
        tip_te: [f32; 3],
        half_thick: f32,
        mat: f32,
        shade: f32,
    ) {
        let dx = [half_thick, 0.0, 0.0];
        let r_side = [
            add3(root_le, dx),
            add3(tip_le, dx),
            add3(tip_te, dx),
            add3(root_te, dx),
        ];
        let l_side = [
            sub3(root_le, dx),
            sub3(root_te, dx),
            sub3(tip_te, dx),
            sub3(tip_le, dx),
        ];
        self.add_quad(r_side, mat, shade);
        self.add_quad(l_side, mat, shade);
        self.add_quad([r_side[0], l_side[0], l_side[3], r_side[1]], mat, shade);
        self.add_quad([r_side[2], l_side[2], l_side[1], r_side[3]], mat, shade);
        self.add_quad([r_side[1], l_side[3], l_side[2], r_side[2]], mat, shade);
    }

    fn add_quad(&mut self, pts: [[f32; 3]; 4], mat: f32, shade: f32) {
        let e1 = sub3(pts[1], pts[0]);
        let e2 = sub3(pts[2], pts[0]);
        let n = norm3(cross3(e1, e2));
        let base = self.verts.len() as u32;
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (p, uv) in pts.iter().zip(uvs.iter()) {
            self.verts.push(CraftVertex {
                position: *p,
                normal: n,
                mat_uv: [mat, uv[0], uv[1], shade],
            });
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Build the detailed multi-part lit PBR 3D mesh for any of the 11 spacecraft/aircraft classes!
pub fn build_craft_mesh(class: CraftClass) -> (Vec<CraftVertex>, Vec<u32>) {
    match class {
        CraftClass::SpaceStation => build_space_station_iss(),
        CraftClass::LeoStarlink => build_leo_starlink(),
        CraftClass::MeoGnss => build_meo_gnss(),
        CraftClass::GeoWeather => build_geo_weather(),
        CraftClass::SpaceTelescope => build_space_telescope_hubble(),
        CraftClass::Airliner => build_commercial_airliner(),
        CraftClass::JwstTelescope => build_jwst_telescope(),
        CraftClass::VoyagerProbe => build_voyager_probe(),
        CraftClass::PlanetaryOrbiter => build_planetary_orbiter(),
        CraftClass::SolarProbe => build_solar_probe(),
        CraftClass::NewHorizonsProbe => build_new_horizons_probe(),
    }
}

/// 1. International Space Station / Tiangong (`109 m` span normalized to `[-0.5..+0.5]` along `X`):
///    Integrated hexagonal truss backbone, pressurized habitation/lab modules (`Zvezda`, `Unity`,
///    `Destiny`, `Harmony`, `Columbus`, `Kibo`), docked capsules, thermal radiators, and 8 twin
///    golden photovoltaic solar array wings!
fn build_space_station_iss() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();

    // Integrated Truss Structure (ITS) spanning port to starboard (`x = -0.46..+0.46`)
    b.add_box([0.0, 0.0, 0.0], [0.46, 0.022, 0.020], MAT_METAL, 1.0);
    // Solar Alpha Rotary Joints (SARJ) heavy metallic rings at port & starboard
    for sx in [-0.26_f32, 0.26_f32] {
        b.add_tapered_cylinder([sx - 0.015, 0.0, 0.0], [sx + 0.015, 0.0, 0.0], 0.030, 0.030, 10, MAT_METAL, 0.9, true);
    }

    // Pressurized Axial Spine (`Zvezda -> Zarya -> Unity -> Destiny -> Harmony` along `+Y` velocity!)
    b.add_tapered_cylinder([0.0, -0.24, -0.02], [0.0, 0.22, -0.02], 0.032, 0.032, 12, MAT_WHITE, 1.0, true);
    // Node-2 Harmony forward docking adapter + docked Crew Dragon conical capsule (`+Y`)
    b.add_tapered_cylinder([0.0, 0.22, -0.02], [0.0, 0.285, -0.02], 0.028, 0.012, 10, MAT_WHITE, 1.0, true);
    b.add_tapered_cylinder([0.0, 0.285, -0.02], [0.0, 0.30, -0.02], 0.012, 0.006, 8, MAT_DARK, 1.0, true);
    // Aft Soyuz/Progress capsule (`-Y`) + mini solar fins
    b.add_tapered_cylinder([0.0, -0.24, -0.02], [0.0, -0.30, -0.02], 0.024, 0.014, 10, MAT_DARK, 0.9, true);
    b.add_box([0.0, -0.27, -0.02], [0.085, 0.014, 0.003], MAT_SOLAR, 0.9);

    // Columbus (Starboard) & Kibo (Port) pressurized lateral science labs
    b.add_tapered_cylinder([0.03, 0.12, -0.02], [0.13, 0.12, -0.02], 0.028, 0.026, 10, MAT_WHITE, 1.0, true);
    b.add_tapered_cylinder([-0.03, 0.12, -0.02], [-0.15, 0.12, -0.02], 0.029, 0.028, 10, MAT_WHITE, 1.0, true);
    // Kibo Exposed Facility porch
    b.add_box([-0.18, 0.12, -0.02], [0.032, 0.022, 0.014], MAT_METAL, 0.95);

    // White Thermal Control Radiator Panels (aft-facing perpendicular to solar wings!)
    for sx in [-0.11_f32, 0.11_f32] {
        b.add_box([sx, -0.10, 0.015], [0.032, 0.085, 0.004], MAT_WHITE, 0.96);
    }

    // 8 Iconic Twin Golden Photovoltaic Solar Array Wings (4 port, 4 starboard, mast + cell blanket!)
    for &sx in &[-0.43_f32, -0.33, 0.33, 0.43] {
        // Central deployment mast
        b.add_box([sx, 0.0, 0.0], [0.005, 0.31, 0.005], MAT_METAL, 0.9);
        // Forward & aft double-wing golden solar blankets (slightly canted for 3D specular glint!)
        for &sy in &[-0.175_f32, 0.175_f32] {
            b.add_box([sx - 0.019, sy, 0.0], [0.015, 0.132, 0.003], MAT_SOLAR, 1.0);
            b.add_box([sx + 0.019, sy, 0.0], [0.015, 0.132, 0.003], MAT_SOLAR, 1.0);
        }
    }

    // Subtle nadir Earth-observation Cupola dome & beacon
    b.add_tapered_cylinder([0.0, 0.02, -0.05], [0.0, 0.02, -0.072], 0.018, 0.010, 8, MAT_DARK, 1.0, true);
    b.add_box([0.0, 0.23, 0.025], [0.008, 0.008, 0.008], MAT_STROBE_ION, 1.0);

    b.finish()
}

/// 2. LEO / Starlink Flat-Panel Bus: sleek low-profile phased-array chassis, single tall solar wing,
///    Ka-band dish domes, and subtle cyan Krypton/Argon Hall-effect ion thruster glow!
fn build_leo_starlink() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    // Flat metallic phased-array bus
    b.add_box([0.0, 0.0, -0.03], [0.16, 0.24, 0.022], MAT_METAL, 1.0);
    // White nadir Ka/Ku phased-array radome panel
    b.add_box([0.0, 0.0, -0.055], [0.13, 0.20, 0.008], MAT_WHITE, 1.0);
    // Deployed shark-fin single-sided photovoltaic solar array extending zenithward (+Z) & aft
    b.add_box([0.0, -0.02, 0.22], [0.007, 0.22, 0.24], MAT_SOLAR, 1.0);
    b.add_box([0.0, -0.02, 0.0], [0.014, 0.06, 0.03], MAT_METAL, 0.9);
    // Aft cyan Hall-effect ion thruster nozzle + faint glowing exhaust cone
    b.add_tapered_cylinder([0.0, -0.24, -0.03], [0.0, -0.28, -0.03], 0.020, 0.028, 8, MAT_DARK, 1.0, true);
    b.add_tapered_cylinder([0.0, -0.28, -0.03], [0.0, -0.36, -0.03], 0.024, 0.005, 8, MAT_STROBE_ION, 0.85, false);
    b.finish()
}

/// 3. MEO / GNSS Navigation Satellite (GPS III / Galileo / GLONASS / NavIC / BeiDou):
///    Octagonal gold-foil bus, Earth-facing circular L-band helical antenna array, and twin solar wings!
fn build_meo_gnss() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    // Octagonal spacecraft bus (gold thermal MLI & titanium)
    b.add_tapered_cylinder([0.0, 0.0, -0.10], [0.0, 0.0, 0.10], 0.11, 0.11, 8, MAT_METAL, 1.0, true);
    // Earth-facing (-Z) circular L-band helical navigation antenna panel
    b.add_tapered_cylinder([0.0, 0.0, -0.10], [0.0, 0.0, -0.145], 0.092, 0.088, 12, MAT_WHITE, 1.0, true);
    // Individual L-band helical feed elements
    for i in 0..6 {
        let ang = (i as f32) * std::f32::consts::TAU / 6.0;
        let x = 0.055 * ang.cos();
        let y = 0.055 * ang.sin();
        b.add_tapered_cylinder([x, y, -0.145], [x, y, -0.195], 0.011, 0.008, 6, MAT_METAL, 0.95, true);
    }
    // Twin symmetric solar array yokes + multi-panel wings spanning `x = -0.49..+0.49`
    b.add_box([0.0, 0.0, 0.0], [0.49, 0.012, 0.012], MAT_METAL, 0.9);
    for &sx in &[-0.31_f32, 0.31_f32] {
        b.add_box([sx, 0.0, 0.0], [0.165, 0.095, 0.006], MAT_SOLAR, 1.0);
    }
    b.finish()
}

/// 4. GEO / Weather Observatory (GOES-R / INSAT-3DS / Himawari / Meteosat):
///    Cube bus, Earth-facing optical ABI imager baffle & sunshade hood, magnetometer boom, and
///    asymmetric high-power solar wing + solar-sail trim tab!
fn build_geo_weather() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    // Main cube bus
    b.add_box([0.0, 0.0, 0.0], [0.11, 0.12, 0.11], MAT_METAL, 1.0);
    // Earth-facing (-Z) cylindrical ABI optical imager baffle + dark telescope interior
    b.add_tapered_cylinder([0.0, 0.04, -0.11], [0.0, 0.04, -0.22], 0.055, 0.068, 12, MAT_WHITE, 1.0, true);
    b.add_tapered_cylinder([0.0, 0.04, -0.21], [0.0, 0.04, -0.225], 0.058, 0.058, 10, MAT_DARK, 1.0, true);
    // S-band / X-band high-gain dish antenna on forward face
    b.add_tapered_cylinder([0.0, 0.12, 0.02], [0.0, 0.18, 0.04], 0.012, 0.075, 10, MAT_WHITE, 1.0, true);
    // Asymmetric single high-power solar wing (`+X`)
    b.add_box([0.29, 0.0, 0.0], [0.18, 0.11, 0.006], MAT_SOLAR, 1.0);
    b.add_box([0.14, 0.0, 0.0], [0.04, 0.014, 0.014], MAT_METAL, 0.9);
    // Counter-balancing extended magnetometer boom + conical solar-pressure trim sail (`-X`)
    b.add_tapered_cylinder([-0.11, 0.0, 0.0], [-0.40, 0.0, 0.0], 0.009, 0.007, 6, MAT_METAL, 0.9, true);
    b.add_tapered_cylinder([-0.40, 0.0, 0.0], [-0.48, 0.0, 0.0], 0.008, 0.065, 8, MAT_WHITE, 0.95, true);
    b.finish()
}

/// 5. Space Telescope (Hubble Space Telescope / Chandra / XMM):
///    Silver cylindrical Optical Tube Assembly (OTA), angled forward aperture door, aft shroud,
///    S-band dish masts, and twin solar array wings!
fn build_space_telescope_hubble() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    // Forward silver optical barrel (`+Y`) + dark interior aperture
    b.add_tapered_cylinder([0.0, -0.04, 0.0], [0.0, 0.36, 0.0], 0.095, 0.092, 16, MAT_METAL, 1.0, true);
    b.add_tapered_cylinder([0.0, 0.355, 0.0], [0.0, 0.368, 0.0], 0.082, 0.082, 14, MAT_DARK, 1.0, true);
    // Slightly thicker aft Support Systems Module (equipment bay)
    b.add_tapered_cylinder([0.0, -0.34, 0.0], [0.0, -0.04, 0.0], 0.125, 0.125, 16, MAT_WHITE, 1.0, true);
    // Hinged forward aperture door tilted open at `+Z`
    b.add_quad(
        [
            [-0.08, 0.36, 0.09],
            [0.08, 0.36, 0.09],
            [0.08, 0.45, 0.21],
            [-0.08, 0.45, 0.21],
        ],
        MAT_METAL,
        0.95,
    );
    // Twin solar wings extending port & starboard (`-X` and `+X`)
    b.add_box([0.0, 0.06, 0.0], [0.48, 0.012, 0.012], MAT_METAL, 0.9);
    for &sx in &[-0.31_f32, 0.31_f32] {
        b.add_box([sx, 0.06, 0.0], [0.165, 0.085, 0.005], MAT_SOLAR, 1.0);
    }
    // High-gain communication dish booms (`+Z` and `-Z`)
    for &sz in &[-0.22_f32, 0.22_f32] {
        b.add_tapered_cylinder([0.0, 0.02, sz * 0.5], [0.0, 0.02, sz], 0.008, 0.008, 6, MAT_METAL, 0.9, true);
        b.add_tapered_cylinder([0.0, 0.02, sz], [0.0, 0.02, sz * 1.12], 0.042, 0.010, 8, MAT_WHITE, 1.0, true);
    }
    b.finish()
}

/// 6. Commercial Twin-Turbofan Swept-Wing Jetliner (A320 / B737 / B787 proportions):
///    Tapered aerodynamic fuselage + nose radome + cockpit windscreen, swept main wings with
///    upward winglets, twin under-wing turbofan engine nacelles on pylons, vertical tail fin +
///    horizontal stabilizers, and blinking port-red / starboard-green / tail-white aviation lights!
fn build_commercial_airliner() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();

    // 1. Cylindrical main fuselage (`y = -0.34 .. +0.32`)
    b.add_tapered_cylinder([0.0, -0.32, 0.0], [0.0, 0.30, 0.0], 0.048, 0.048, 14, MAT_WHITE, 1.0, false);
    // Forward tapered nose cone + rounded radome (`+Y`)
    b.add_tapered_cylinder([0.0, 0.30, 0.0], [0.0, 0.42, -0.006], 0.048, 0.028, 14, MAT_WHITE, 1.0, false);
    b.add_tapered_cylinder([0.0, 0.42, -0.006], [0.0, 0.48, -0.012], 0.028, 0.004, 12, MAT_WHITE, 0.96, true);
    // Dark wrap-around cockpit windscreen band
    b.add_tapered_cylinder([0.0, 0.33, 0.010], [0.0, 0.385, 0.004], 0.043, 0.032, 12, MAT_DARK, 1.0, false);
    // Aft tapered tailcone (`-Y`)
    b.add_tapered_cylinder([0.0, -0.49, 0.018], [0.0, -0.32, 0.0], 0.010, 0.048, 12, MAT_WHITE, 0.96, true);

    // 2. Swept-back main wings (wingspan `x = -0.50 .. +0.50`!) + blended upward winglets
    // Starboard wing (+X)
    b.add_swept_wing(
        [0.040, 0.14, -0.015],
        [0.040, -0.06, -0.015],
        [0.485, -0.10, 0.018],
        [0.485, -0.175, 0.018],
        0.016,
        0.006,
        MAT_WHITE,
        1.0,
    );
    // Port wing (-X)
    b.add_swept_wing(
        [-0.040, -0.06, -0.015],
        [-0.040, 0.14, -0.015],
        [-0.485, -0.175, 0.018],
        [-0.485, -0.10, 0.018],
        0.016,
        0.006,
        MAT_WHITE,
        1.0,
    );
    // Blended upward sharklet winglets
    for &sx in &[-1.0_f32, 1.0_f32] {
        b.add_vertical_fin(
            [sx * 0.485, -0.105, 0.018],
            [sx * 0.485, -0.170, 0.018],
            [sx * 0.505, -0.145, 0.072],
            [sx * 0.505, -0.185, 0.072],
            0.004,
            MAT_WHITE,
            0.98,
        );
    }

    // 3. Twin Under-Wing High-Bypass Turbofan Engine Nacelles + Pylons
    for &sx in &[-0.175_f32, 0.175_f32] {
        // Pylon strut
        b.add_box([sx, 0.045, -0.025], [0.008, 0.048, 0.020], MAT_METAL, 0.9);
        // Outer metallic turbofan cowling
        b.add_tapered_cylinder([sx, -0.015, -0.048], [sx, 0.105, -0.048], 0.025, 0.030, 12, MAT_METAL, 1.0, true);
        // Dark fan intake throat + exhaust core
        b.add_tapered_cylinder([sx, 0.102, -0.048], [sx, 0.112, -0.048], 0.024, 0.024, 10, MAT_DARK, 1.0, true);
        b.add_tapered_cylinder([sx, -0.040, -0.048], [sx, -0.015, -0.048], 0.015, 0.022, 10, MAT_DARK, 0.95, true);
    }

    // 4. Swept Vertical Tail Fin + Horizontal Tailplane Stabilizers
    b.add_vertical_fin(
        [0.0, -0.31, 0.025],
        [0.0, -0.46, 0.025],
        [0.0, -0.415, 0.195],
        [0.0, -0.495, 0.195],
        0.009,
        MAT_WHITE,
        1.0,
    );
    // Starboard & port horizontal stabilizers
    b.add_swept_wing(
        [0.018, -0.35, 0.018],
        [0.018, -0.45, 0.018],
        [0.185, -0.435, 0.030],
        [0.185, -0.485, 0.030],
        0.008,
        0.004,
        MAT_WHITE,
        0.98,
    );
    b.add_swept_wing(
        [-0.018, -0.45, 0.018],
        [-0.018, -0.35, 0.018],
        [-0.185, -0.485, 0.030],
        [-0.185, -0.435, 0.030],
        0.008,
        0.004,
        MAT_WHITE,
        0.98,
    );

    // 5. Authentic Aviation Navigation & Anti-Collision Strobe Lights!
    // Port Wingtip RED (`-X`)
    b.add_box([-0.492, -0.115, 0.022], [0.013, 0.013, 0.013], MAT_NAV_RED, 1.0);
    // Starboard Wingtip GREEN (`+X`)
    b.add_box([0.492, -0.115, 0.022], [0.013, 0.013, 0.013], MAT_NAV_GREEN, 1.0);
    // Tail Cone / Upper Fuselage WHITE Strobe
    b.add_box([0.0, -0.495, 0.025], [0.012, 0.012, 0.012], MAT_STROBE_ION, 1.0);
    b.add_box([0.0, 0.04, 0.054], [0.010, 0.010, 0.008], MAT_NAV_RED, 1.0);

    b.finish()
}

/// 7. James Webb Space Telescope (JWST, `21.2 m` sunshield length):
///    5-layer silver-violet diamond Kapton sunshield, iconic **18-segment gold-beryllium hexagonal
///    primary mirror**, carbon tripod secondary-mirror boom, aft ISIM science bay & solar array!
fn build_jwst_telescope() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();

    // 1. 5-Layer Tennis-Court Diamond Kapton Sunshield (layered kite membranes along Y = -0.50..+0.50)
    for layer in 0..5 {
        let z = -0.09 - (layer as f32) * 0.022;
        let shrink = 1.0 - (layer as f32) * 0.045;
        let mat = if layer == 4 { MAT_GOLD } else { MAT_KAPTON_SILVER };
        let hw = 0.34 * shrink;
        let hl = 0.50 * shrink;
        let t = 0.003;
        let pts_top = [
            [0.0, hl, z + t],
            [hw, 0.05, z + t],
            [0.0, -hl, z + t],
            [-hw, 0.05, z + t],
        ];
        let pts_bot = [
            [0.0, hl, z - t],
            [-hw, 0.05, z - t],
            [0.0, -hl, z - t],
            [hw, 0.05, z - t],
        ];
        b.add_quad(pts_top, mat, 1.0);
        b.add_quad(pts_bot, mat, 0.9);
    }
    // Sunshield spreader bars & spacecraft bus underneath (`-Z` sun-facing side)
    b.add_box([0.0, -0.06, -0.22], [0.11, 0.14, 0.045], MAT_GOLD, 1.0);
    b.add_box([0.0, -0.28, -0.22], [0.035, 0.14, 0.005], MAT_SOLAR, 1.0);

    // 2. Iconic 18-Segment Gold-Coated Beryllium Hexagonal Primary Mirror (facing `+Y` cold deep space!)
    let hex_r = 0.042_f32;
    let dx = hex_r * 1.76;
    let dy = hex_r * 1.54;
    // Two concentric hexagonal rings around central baffle (`6 + 12 = 18` gold hex segments!)
    let coords: [(f32, f32); 18] = [
        // Inner ring (6)
        (dx, 0.0), (-dx, 0.0), (0.5 * dx, dy), (-0.5 * dx, dy), (0.5 * dx, -dy), (-0.5 * dx, -dy),
        // Outer ring (12)
        (2.0 * dx, 0.0), (-2.0 * dx, 0.0),
        (1.5 * dx, dy), (-1.5 * dx, dy), (1.5 * dx, -dy), (-1.5 * dx, -dy),
        (dx, 2.0 * dy), (-dx, 2.0 * dy), (0.0, 2.0 * dy),
        (dx, -2.0 * dy), (-dx, -2.0 * dy), (0.0, -2.0 * dy),
    ];
    for &(hx, hz_off) in &coords {
        let cy = 0.02 - (hx * hx + hz_off * hz_off) * 0.25; // subtle parabolic curvature!
        let cz = 0.17 + hz_off;
        b.add_tapered_cylinder(
            [hx, cy - 0.012, cz],
            [hx, cy + 0.006, cz],
            hex_r * 0.94,
            hex_r * 0.92,
            6,
            MAT_GOLD,
            1.0,
            true,
        );
    }
    // Central dark carbon optical baffle + aft ISIM cryo-instrument module (`-Y`)
    b.add_tapered_cylinder([0.0, 0.01, 0.17], [0.0, 0.11, 0.17], 0.036, 0.024, 10, MAT_DARK, 1.0, true);
    b.add_box([0.0, -0.09, 0.15], [0.11, 0.08, 0.11], MAT_DARK, 0.95);

    // 3. Carbon-Composite Tripod Booms & Convex Gold Secondary Mirror (`+Y`)
    let sec_pt = [0.0, 0.34, 0.17];
    b.add_tapered_cylinder([0.0, 0.01, 0.33], sec_pt, 0.007, 0.006, 6, MAT_DARK, 1.0, false);
    b.add_tapered_cylinder([-0.15, 0.02, 0.03], sec_pt, 0.007, 0.006, 6, MAT_DARK, 1.0, false);
    b.add_tapered_cylinder([0.15, 0.02, 0.03], sec_pt, 0.007, 0.006, 6, MAT_DARK, 1.0, false);
    b.add_tapered_cylinder([0.0, 0.335, 0.17], [0.0, 0.355, 0.17], 0.034, 0.028, 12, MAT_GOLD, 1.0, true);

    b.finish()
}

/// 8. Voyager 1 & Voyager 2 Interstellar Probe (`13.0 m` magnetometer span, `3.7 m` HGA dish):
///    Authentic 3.7 m parabolic white high-gain antenna dish with tripod subreflector, decagonal bus
///    carrying the **Golden Record** gold disk, 3-unit cantilevered RTG boom, 13 m lattice magnetometer
///    boom, twin 10 m PRA/PWS whip antennas, and articulated science scan platform!
fn build_voyager_probe() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();

    // 1. Iconic 3.7 m White Parabolic High-Gain Antenna Dish (facing `+Z` / Earth-pointing!)
    b.add_tapered_cylinder([0.0, 0.0, 0.04], [0.0, 0.0, 0.10], 0.05, 0.17, 18, MAT_WHITE, 1.0, true);
    b.add_tapered_cylinder([0.0, 0.0, 0.10], [0.0, 0.0, 0.145], 0.17, 0.24, 18, MAT_WHITE, 0.98, false);
    // Tripod feed struts & S/X-band subreflector horn above dish
    let feed = [0.0, 0.0, 0.24];
    for i in 0..3 {
        let ang = (i as f32) * std::f32::consts::TAU / 3.0;
        b.add_tapered_cylinder([ang.cos() * 0.15, ang.sin() * 0.15, 0.10], feed, 0.005, 0.004, 6, MAT_METAL, 1.0, false);
    }
    b.add_tapered_cylinder([0.0, 0.0, 0.22], [0.0, 0.0, 0.26], 0.030, 0.016, 10, MAT_METAL, 1.0, true);

    // 2. Decagonal Bus Underneath Dish + **THE GOLDEN RECORD** mounted proudly on the bus flank!
    b.add_tapered_cylinder([0.0, 0.0, -0.05], [0.0, 0.0, 0.04], 0.115, 0.115, 10, MAT_DARK, 0.95, true);
    // Golden Record gold anodized cover disk mounted on `+Y` bus face!
    b.add_tapered_cylinder([0.0, 0.112, -0.005], [0.0, 0.125, -0.005], 0.032, 0.032, 12, MAT_GOLD, 1.0, true);

    // 3. Cantilevered 3-Unit MHW-RTG Plutonium Power Boom (`-X` starboard-aft!)
    b.add_tapered_cylinder([-0.10, -0.03, -0.02], [-0.34, -0.08, -0.06], 0.012, 0.012, 8, MAT_METAL, 0.95, false);
    b.add_tapered_cylinder([-0.16, -0.04, -0.03], [-0.36, -0.09, -0.07], 0.028, 0.026, 10, MAT_DARK, 0.9, true);

    // 4. Articulated Science Scan Platform Boom (`+X` opposite RTG, carrying ISS cameras/UVS/IRIS!)
    b.add_tapered_cylinder([0.10, 0.02, -0.02], [0.27, 0.06, -0.03], 0.009, 0.008, 6, MAT_METAL, 0.95, false);
    b.add_box([0.28, 0.07, -0.03], [0.042, 0.032, 0.028], MAT_GOLD, 1.0);
    b.add_tapered_cylinder([0.31, 0.08, -0.03], [0.35, 0.10, -0.03], 0.014, 0.014, 8, MAT_DARK, 1.0, true);

    // 5. Iconic 13 m Fiberglass Magnetometer Boom (`+Y` long slender truss!)
    b.add_tapered_cylinder([0.0, 0.10, -0.02], [0.0, 0.56, -0.05], 0.009, 0.006, 6, MAT_METAL, 0.92, true);
    b.add_box([0.0, 0.56, -0.05], [0.016, 0.018, 0.016], MAT_GOLD, 1.0);

    // 6. Dual 10 m Planetary Radio Astronomy (PRA) / Plasma Wave (PWS) Whip Antennas (`-Y` V-pair!)
    b.add_tapered_cylinder([-0.03, -0.08, -0.03], [-0.26, -0.44, -0.08], 0.004, 0.0025, 6, MAT_METAL, 1.0, false);
    b.add_tapered_cylinder([0.03, -0.08, -0.03], [0.26, -0.44, -0.08], 0.004, 0.0025, 6, MAT_METAL, 1.0, false);

    b.finish()
}

/// 9. Multi-Country Deep-Space Planetary Orbiter (`Chandrayaan-2`, `LRO`, `Danuri`, `MRO`, `MAVEN`,
///    `Mars Express`, `ExoMars TGO`, `Hope`, `Tianwen-1`, `Akatsuki`, `Juno`, `Europa Clipper`,
///    `JUICE`, `BepiColombo`, `Psyche`, `Lucy`, `Gaia`, `Euclid`):
///    Gold MLI foil bus, articulated high-gain parabolic dish, twin large sapphire solar wings & radar/optics!
fn build_planetary_orbiter() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    // Gold MLI insulated octagonal spacecraft bus
    b.add_tapered_cylinder([0.0, -0.10, 0.0], [0.0, 0.10, 0.0], 0.11, 0.11, 8, MAT_GOLD, 1.0, true);
    // High-gain parabolic deep-space dish on `+Z` top deck
    b.add_tapered_cylinder([0.0, 0.0, 0.11], [0.0, 0.0, 0.17], 0.04, 0.15, 16, MAT_WHITE, 1.0, true);
    b.add_tapered_cylinder([0.0, 0.0, 0.14], [0.0, 0.0, 0.23], 0.006, 0.014, 8, MAT_METAL, 1.0, true);
    // Science camera / radar instrument barrel facing nadir (`-Z`)
    b.add_tapered_cylinder([0.0, 0.04, -0.10], [0.0, 0.04, -0.18], 0.036, 0.030, 10, MAT_DARK, 1.0, true);
    // Twin wide articulated blue-sapphire solar wings spanning `X = -0.50..+0.50`
    b.add_box([0.0, 0.0, 0.0], [0.49, 0.010, 0.010], MAT_METAL, 0.95);
    b.add_box([-0.31, 0.0, 0.0], [0.18, 0.088, 0.005], MAT_SOLAR, 1.0);
    b.add_box([0.31, 0.0, 0.0], [0.18, 0.088, 0.005], MAT_SOLAR, 1.0);
    // Subtle cyan ion-drive / attitude thruster beacon aft (`-Y`)
    b.add_tapered_cylinder([0.0, -0.10, 0.0], [0.0, -0.15, 0.0], 0.025, 0.016, 10, MAT_METAL, 0.9, true);
    b.add_box([0.0, -0.155, 0.0], [0.012, 0.008, 0.012], MAT_STROBE_ION, 1.0);
    b.finish()
}

/// 10. Heliophysics Solar Probe (`Parker Solar Probe`, `Solar Orbiter`, `Aditya-L1`):
///     Thick hexagonal carbon-composite Thermal Protection System (TPS) heat shield facing Sun (`+Y`),
///     hexagonal bus in umbra behind shield, liquid-cooled solar fins & trailing FIELDS magnetometer boom!
fn build_solar_probe() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    // Iconic thick white-ceramic / dark-carbon hexagonal TPS Heat Shield (`+Y` sunward face)
    b.add_tapered_cylinder([0.0, 0.22, 0.0], [0.0, 0.26, 0.0], 0.22, 0.22, 6, MAT_WHITE, 1.0, true);
    b.add_tapered_cylinder([0.0, 0.19, 0.0], [0.0, 0.22, 0.0], 0.21, 0.22, 6, MAT_DARK, 0.95, true);
    // Truss standoffs + hexagonal gold-foiled bus tucked in shadow behind heat shield
    b.add_tapered_cylinder([0.0, -0.10, 0.0], [0.0, 0.19, 0.0], 0.11, 0.12, 6, MAT_GOLD, 1.0, true);
    // Retractable liquid-cooled photovoltaic wings & radiators
    b.add_box([-0.24, -0.02, 0.0], [0.12, 0.065, 0.006], MAT_SOLAR, 1.0);
    b.add_box([0.24, -0.02, 0.0], [0.12, 0.065, 0.006], MAT_SOLAR, 1.0);
    // Trailing magnetometer & FIELDS plasma-wave boom (`-Y`) + whip antennas
    b.add_tapered_cylinder([0.0, -0.10, 0.0], [0.0, -0.48, 0.0], 0.010, 0.007, 6, MAT_METAL, 0.95, true);
    b.add_box([0.0, -0.48, 0.0], [0.022, 0.022, 0.022], MAT_GOLD, 1.0);
    b.add_tapered_cylinder([-0.14, 0.18, 0.0], [-0.42, 0.24, 0.0], 0.004, 0.0025, 6, MAT_METAL, 1.0, false);
    b.add_tapered_cylinder([0.14, 0.18, 0.0], [0.42, 0.24, 0.0], 0.004, 0.0025, 6, MAT_METAL, 1.0, false);
    b.finish()
}

/// 11. New Horizons Outer Solar System Probe (`2.7 m` span):
///     Gold-foil triangular grand-piano bus, prominent `2.1 m` white HGA dish, black RTG power cylinder & LORRI!
fn build_new_horizons_probe() -> (Vec<CraftVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    // Triangular gold-foil grand-piano spacecraft bus
    b.add_tapered_cylinder([0.0, 0.0, -0.08], [0.0, 0.0, 0.04], 0.22, 0.20, 3, MAT_GOLD, 1.0, true);
    // Prominent 2.1 m white parabolic HGA dish on top (`+Z`)
    b.add_tapered_cylinder([0.0, 0.0, 0.04], [0.0, 0.0, 0.15], 0.06, 0.30, 18, MAT_WHITE, 1.0, true);
    b.add_tapered_cylinder([0.0, 0.0, 0.10], [0.0, 0.0, 0.24], 0.008, 0.020, 8, MAT_METAL, 1.0, true);
    // Black finned GPHS-RTG nuclear generator protruding from one apex (`+X`)
    b.add_tapered_cylinder([0.16, 0.0, -0.02], [0.48, 0.0, -0.04], 0.042, 0.036, 10, MAT_DARK, 0.95, true);
    // LORRI long-range optical telescope barrel (`-Y`)
    b.add_tapered_cylinder([-0.06, -0.14, -0.02], [-0.06, -0.26, -0.02], 0.030, 0.028, 10, MAT_DARK, 1.0, true);
    b.finish()
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l > 1e-6 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eleven_3d_craft_meshes_have_rich_valid_pbr_geometry() {
        let classes = [
            CraftClass::SpaceStation,
            CraftClass::LeoStarlink,
            CraftClass::MeoGnss,
            CraftClass::GeoWeather,
            CraftClass::SpaceTelescope,
            CraftClass::Airliner,
            CraftClass::JwstTelescope,
            CraftClass::VoyagerProbe,
            CraftClass::PlanetaryOrbiter,
            CraftClass::SolarProbe,
            CraftClass::NewHorizonsProbe,
        ];
        for cls in classes {
            let (verts, idx) = build_craft_mesh(cls);
            assert!(
                idx.len() >= 180 && idx.len() % 3 == 0,
                "{cls:?} mesh too coarse: {} indices",
                idx.len()
            );
            for &i in &idx {
                assert!((i as usize) < verts.len(), "{cls:?} out-of-bounds index {i}");
            }
            let mut min_p = [f32::INFINITY; 3];
            let mut max_p = [f32::NEG_INFINITY; 3];
            for v in &verts {
                assert!(v.position.iter().all(|c| c.is_finite()));
                let nlen = (v.normal[0].powi(2) + v.normal[1].powi(2) + v.normal[2].powi(2)).sqrt();
                assert!((nlen - 1.0).abs() < 0.05, "{cls:?} non-unit normal {nlen}");
                for ax in 0..3 {
                    min_p[ax] = min_p[ax].min(v.position[ax]);
                    max_p[ax] = max_p[ax].max(v.position[ax]);
                }
            }
            let max_extent = (max_p[0] - min_p[0])
                .max(max_p[1] - min_p[1])
                .max(max_p[2] - min_p[2]);
            assert!(
                max_extent > 0.55,
                "{cls:?} must have full-scale 3D wingspan/length, got {max_extent:.2}"
            );
        }
    }
}
