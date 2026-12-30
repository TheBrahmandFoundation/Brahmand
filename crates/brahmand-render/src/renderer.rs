//! 1:1 True-Scale Photorealistic Apple Silicon Metal / Vulkan `wgpu` Renderer (`BrahmandRenderer`).

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3, Vec4};
use std::collections::HashMap;
use std::path::Path;
use wgpu::util::DeviceExt;

use brahmand_kernel::{
    AU_METERS, BodyRenderSnapshot, DeepSkyKind, EXTRAGALACTIC_LANDMARKS, ExtragalacticObject,
    GaiaStarRecord, NAIF_EARTH, NAIF_JUPITER_BARYCENTER, NAIF_MARS_BARYCENTER,
    NAIF_MERCURY_BARYCENTER, NAIF_MOON, NAIF_NEPTUNE_BARYCENTER, NAIF_PLUTO_BARYCENTER,
    NAIF_SATURN_BARYCENTER, NAIF_SUN, NAIF_URANUS_BARYCENTER, NAIF_VENUS_BARYCENTER,
    OpenNgcObject, SUN_GALACTIC_Z0_KPC, SUN_GALACTOCENTRIC_R0_KPC, SbdbAsteroidRecord,
    apparent_visual_magnitude, blackbody_rgb_from_bp_rp, galactic_vec_to_icrs,
    propagate_gaia_star_icrs_at_year, sample_milky_way_structure,
    sbdb_asteroid_heliocentric_icrs_au,
};

use crate::camera::{CameraMode, UniverseCamera};
use crate::mesh::{
    LineVertex, PointInstance, SphereVertex, build_saturn_ring_disk, build_unit_sphere,
};
use crate::textures::TextureBank;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_forward: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    zenith_sun: [f32; 4],
    sun_dir_time: [f32; 4],
    viewport_px: [f32; 4],
    cam_rel_sun_au: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BodyUniforms {
    model: [[f32; 4]; 4],
    rot_icrs: [[f32; 4]; 4],
    sun_dir_kind: [f32; 4],
    atmo_color_strength: [f32; 4],
    eclipse_moon: [f32; 4],
    extra_params: [f32; 4],
}

/// Real DE440-sampled 3D orbital curve for one Solar System planet.
#[derive(Debug, Clone)]
pub struct OrbitPolyline {
    pub naif_id: i32,
    pub color: [f32; 4],
    /// Exact ICRS SSB sample points in meters (`f64`).
    pub points_ssb_m: Vec<[f64; 3]>,
}

/// Projected 2D screen-space metadata emitted per body for crisp scientific HUD reticles & AU pinpoints.
#[derive(Debug, Clone)]
pub struct ScreenProjection {
    pub naif_id: i32,
    pub name: String,
    pub screen_x: f32,
    pub screen_y: f32,
    pub distance_m: f64,
    pub apparent_radius_px: f32,
    pub apparent_magnitude: f64,
    pub accent_rgb: [u8; 3],
}

/// Active cosmic scale rendered by `BrahmandRenderer` across Milestones 1 -> 3 (`1 mm -> 10^26 m`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CosmicSceneMode {
    /// Milestone 1: 1:1 True-Scale Solar System + 60,000 JPL SBDB Asteroids + Live Earth Sky.
    SolarSystem,
    /// Milestone 2.01: 10^21 m 3D Milky Way Galaxy (Reid 2019 4-Arm Spiral + Bar + OpenNGC Nebulae).
    MilkyWayGalaxy {
        /// Camera position in heliocentric ICRS `kpc` orbiting Galactic Center Sgr A*.
        cam_pos_kpc: [f32; 3],
    },
    /// Milestone 3.01: 10^26 m 3D Extragalactic Cosmicflows-4/3 Cosmic Web (Local Group -> Laniakea -> Coma -> Shapley).
    ExtragalacticCosmos {
        /// Camera position in ICRS `Mpc` orbiting the Local Group / Virgo Supercluster.
        cam_pos_mpc: [f32; 3],
    },
}

/// Per-frame scene inputs passed from `OmniverseKernel` into `BrahmandRenderer`.
pub struct RenderSceneInput<'a> {
    pub bodies: &'a [BodyRenderSnapshot],
    pub orbits: &'a [OrbitPolyline],
    pub camera: &'a UniverseCamera,
    pub sun_apparent_alt_rad: f32,
    pub elapsed_time_s: f32,
    pub show_orbits: bool,
    pub show_gaia_stars: bool,
    pub show_asteroids: bool,
    pub cosmic_mode: CosmicSceneMode,
}

/// Frame statistics reported to HUD and `--visual-verify` harness.
#[derive(Debug, Clone, Default)]
pub struct RenderStats {
    pub bodies_drawn: usize,
    pub orbit_vertices: usize,
    pub stars_drawn: usize,
    pub asteroids_drawn: usize,
    pub cosmic_points_drawn: usize,
    pub real_textures_loaded: usize,
    pub projections: Vec<ScreenProjection>,
}

struct BodyGpuSlot {
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Pure-Rust `wgpu 30` 1:1 Photorealistic Universe Renderer (Apple Silicon Metal / Vulkan / DX12).
pub struct BrahmandRenderer {
    color_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    depth_view: wgpu::TextureView,
    frame_uniform_buf: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    body_bgl: wgpu::BindGroupLayout,
    body_slots: HashMap<i32, BodyGpuSlot>,

    sky_pipeline: wgpu::RenderPipeline,
    planet_pipeline: wgpu::RenderPipeline,
    ring_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    star_pipeline: wgpu::RenderPipeline,
    asteroid_pipeline: wgpu::RenderPipeline,
    cosmic_pipeline: wgpu::RenderPipeline,

    sphere_vb: wgpu::Buffer,
    sphere_ib: wgpu::Buffer,
    sphere_index_count: u32,

    ring_vb: wgpu::Buffer,
    ring_ib: wgpu::Buffer,
    ring_index_count: u32,

    line_vb: wgpu::Buffer,
    line_capacity: usize,

    star_vb: Option<wgpu::Buffer>,
    star_count: u32,
    asteroid_vb: Option<wgpu::Buffer>,
    asteroid_count: u32,
    galaxy_vb: Option<wgpu::Buffer>,
    galaxy_count: u32,
    cosmos_vb: Option<wgpu::Buffer>,
    cosmos_count: u32,

    pub textures: TextureBank,
}

impl BrahmandRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        textures_dir: &Path,
    ) -> Self {
        let textures = TextureBank::load(device, queue, textures_dir);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("brahmand_linear_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("brahmand_universe_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/universe.wgsl").into()),
        });

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let body_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("body_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
            ],
        });

        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_uniform_buf"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame_bg"),
            layout: &frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&textures.milky_way.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
            ],
        });

        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky_layout"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let body_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("body_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&body_bgl)],
            immediate_size: 0,
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("sky_vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("sky_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let planet_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planet_pipeline"),
            layout: Some(&body_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("planet_vs"),
                buffers: &[Some(SphereVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("planet_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual), // Reverse-Z!
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let ring_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ring_pipeline"),
            layout: Some(&body_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("ring_vs"),
                buffers: &[Some(SphereVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("ring_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None, // Visible from both North and South ring planes!
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("line_vs"),
                buffers: &[Some(LineVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("line_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let star_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gaia_star_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("star_vs"),
                buffers: &[Some(PointInstance::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("point_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let asteroid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sbdb_asteroid_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("asteroid_vs"),
                buffers: &[Some(PointInstance::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("point_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let cosmic_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cosmic_galaxy_web_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("cosmic_vs"),
                buffers: &[Some(PointInstance::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("point_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let (sphere_verts, sphere_idx) = build_unit_sphere(96, 64);
        let sphere_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("unit_sphere_vb"),
            contents: bytemuck::cast_slice(&sphere_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sphere_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("unit_sphere_ib"),
            contents: bytemuck::cast_slice(&sphere_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (ring_verts, ring_idx) = build_saturn_ring_disk(180, 1.110, 2.327);
        let ring_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("saturn_ring_vb"),
            contents: bytemuck::cast_slice(&ring_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ring_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("saturn_ring_ib"),
            contents: bytemuck::cast_slice(&ring_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        let line_capacity = 32_768usize;
        let line_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orbit_line_vb"),
            size: (line_capacity * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let depth_view = create_depth_view(device, width.max(1), height.max(1));

        Self {
            color_format,
            width: width.max(1),
            height: height.max(1),
            depth_view,
            frame_uniform_buf,
            frame_bind_group,
            body_bgl,
            body_slots: HashMap::new(),
            sky_pipeline,
            planet_pipeline,
            ring_pipeline,
            line_pipeline,
            star_pipeline,
            asteroid_pipeline,
            cosmic_pipeline,
            sphere_vb,
            sphere_ib,
            sphere_index_count: sphere_idx.len() as u32,
            ring_vb,
            ring_ib,
            ring_index_count: ring_idx.len() as u32,
            line_vb,
            line_capacity,
            star_vb: None,
            star_count: 0,
            asteroid_vb: None,
            asteroid_count: 0,
            galaxy_vb: None,
            galaxy_count: 0,
            cosmos_vb: None,
            cosmos_count: 0,
            textures,
        }
    }

    /// Upload all real 3D ESA Gaia DR3 stars propagated via exact proper motion to `epoch_year`
    /// onto Apple Silicon Metal GPU VRAM for zero-overhead 120+ FPS instanced rendering!
    pub fn upload_gaia_stars(&mut self, device: &wgpu::Device, stars: &[GaiaStarRecord]) {
        self.upload_gaia_stars_at_year(device, stars, 2026.99);
    }

    /// Upload all real 3D ESA Gaia DR3 stars propagated via `pmRA/pmDec` to deep-time `target_year` (`M4.01`).
    pub fn upload_gaia_stars_at_year(
        &mut self,
        device: &wgpu::Device,
        stars: &[GaiaStarRecord],
        target_year: f64,
    ) {
        if stars.is_empty() {
            self.star_vb = None;
            self.star_count = 0;
            return;
        }
        let mut instances = Vec::with_capacity(stars.len());
        for s in stars {
            let dir64 = propagate_gaia_star_icrs_at_year(s, target_year);
            let dir = [dir64[0] as f32, dir64[1] as f32, dir64[2] as f32];
            let rgb = blackbody_rgb_from_bp_rp(s.bp_rp);
            // Physically calibrated Pogson brightness & crisp pinpoint diameter (`1.2..4.8 px`)
            let mag = s.phot_g_mean_mag.clamp(-1.5, 9.5) as f32;
            let flux = 10.0_f32.powf(-0.34 * (mag - 2.0)).clamp(0.08, 2.2);
            let size_px = (1.35 + (6.5 - mag).clamp(0.0, 8.0) * 0.42).clamp(1.2, 4.8);
            let alpha = (0.28 + (7.5 - mag).clamp(0.0, 9.0) * 0.085).clamp(0.18, 0.96);
            instances.push(PointInstance {
                pos_size: [dir[0], dir[1], dir[2], size_px],
                color_alpha: [
                    (rgb[0] * flux).min(1.6),
                    (rgb[1] * flux).min(1.6),
                    (rgb[2] * flux).min(1.6),
                    alpha,
                ],
            });
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaia_dr3_star_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.star_count = instances.len() as u32;
        self.star_vb = Some(buf);
    }

    /// Upload the physically grounded 3D Milky Way Galaxy (`M2.01`: Reid et al. 2019 4-Arm
    /// Logarithmic Spiral + Galactic Bar + H-alpha HII + OpenNGC Nebulae & Clusters) onto Metal VRAM!
    pub fn upload_milky_way_galaxy(&mut self, device: &wgpu::Device, openngc: &[OpenNgcObject]) {
        let tracers = sample_milky_way_structure(30_000);
        let mut instances = Vec::with_capacity(tracers.len() + 2_500);
        for t in tracers {
            instances.push(PointInstance {
                pos_size: [
                    t.helio_icrs_kpc[0] as f32,
                    t.helio_icrs_kpc[1] as f32,
                    t.helio_icrs_kpc[2] as f32,
                    t.size_px * 1.4,
                ],
                color_alpha: [t.rgb[0], t.rgb[1], t.rgb[2], t.alpha],
            });
        }
        // Overlay real OpenNGC Messier/NGC emission/planetary nebulae & globular/open clusters in 3D kpc!
        for obj in openngc {
            let (dist_kpc, rgb, size_px, alpha) = match obj.kind {
                DeepSkyKind::EmissionOrHiiNebula => (1.4, [1.0, 0.34, 0.56], 5.4, 0.82),
                DeepSkyKind::PlanetaryNebula => (1.1, [0.35, 0.92, 0.88], 4.4, 0.78),
                DeepSkyKind::SupernovaRemnant => (2.0, [1.0, 0.65, 0.28], 5.8, 0.85),
                DeepSkyKind::ReflectionOrDarkNebula => (0.6, [0.46, 0.74, 1.0], 4.8, 0.72),
                DeepSkyKind::GlobularCluster => (6.8, [1.0, 0.88, 0.58], 5.0, 0.80),
                DeepSkyKind::OpenCluster => (1.3, [0.76, 0.88, 1.0], 3.4, 0.56),
                _ => continue,
            };
            let ra = obj.ra_deg.to_radians();
            let dec = obj.dec_deg.to_radians();
            let (sd, cd) = dec.sin_cos();
            let (sr, cr) = ra.sin_cos();
            instances.push(PointInstance {
                pos_size: [
                    (dist_kpc * cd * cr) as f32,
                    (dist_kpc * cd * sr) as f32,
                    (dist_kpc * sd) as f32,
                    size_px,
                ],
                color_alpha: [rgb[0], rgb[1], rgb[2], alpha],
            });
        }
        // Highlight Solar System neighborhood (`0, 0, 0`) in Luminous Sage & Sgr A* core in warm gold
        let sgr_a = galactic_vec_to_icrs([SUN_GALACTOCENTRIC_R0_KPC, 0.0, -SUN_GALACTIC_Z0_KPC]);
        instances.push(PointInstance {
            pos_size: [sgr_a[0] as f32, sgr_a[1] as f32, sgr_a[2] as f32, 16.0],
            color_alpha: [1.0, 0.92, 0.72, 0.95],
        });
        instances.push(PointInstance {
            pos_size: [0.0, 0.0, 0.0, 7.5],
            color_alpha: [0.50, 0.88, 0.42, 0.95],
        });
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("milky_way_galaxy_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.galaxy_count = instances.len() as u32;
        self.galaxy_vb = Some(buf);
    }

    /// Upload ALL real Cosmicflows-4/3 extragalactic galaxies (`M3.01`) color-coded by cosmological
    /// redshift `z` onto Apple Silicon Metal VRAM for 1-draw-call `10^26 m` Cosmic Web rendering!
    pub fn upload_extragalactic_cosmos(
        &mut self,
        device: &wgpu::Device,
        galaxies: &[ExtragalacticObject],
    ) {
        let mut instances = Vec::with_capacity(galaxies.len() + EXTRAGALACTIC_LANDMARKS.len() + 1);
        for g in galaxies {
            let ra = g.ra_deg.to_radians();
            let dec = g.dec_deg.to_radians();
            let (sd, cd) = dec.sin_cos();
            let (sr, cr) = ra.sin_cos();
            let d = g.distance_mpc;
            // Redshift color ramp: Local Group cyan -> Virgo sage -> Great Attractor gold -> Coma coral -> High-z violet
            let t = (g.redshift_z / 0.06).clamp(0.0, 1.0) as f32;
            let rgb = if t < 0.25 {
                let u = t / 0.25;
                [0.55 + 0.15 * u, 0.88, 0.96 - 0.35 * u]
            } else if t < 0.55 {
                let u = (t - 0.25) / 0.30;
                [0.70 + 0.28 * u, 0.88 - 0.12 * u, 0.61 - 0.28 * u]
            } else {
                let u = (t - 0.55) / 0.45;
                [0.98 - 0.18 * u, 0.76 - 0.34 * u, 0.33 + 0.55 * u]
            };
            let richness = (g.group_members as f32).ln_1p().clamp(0.0, 4.0);
            let size_px = 1.9 + richness * 0.85;
            let alpha = (0.38 + richness * 0.14).clamp(0.32, 0.92);
            instances.push(PointInstance {
                pos_size: [
                    (d * cd * cr) as f32,
                    (d * cd * sr) as f32,
                    (d * sd) as f32,
                    size_px,
                ],
                color_alpha: [rgb[0], rgb[1], rgb[2], alpha],
            });
        }
        // Highlight Local Group & major supercluster landmarks
        for lm in EXTRAGALACTIC_LANDMARKS {
            let ra = lm.ra_deg.to_radians();
            let dec = lm.dec_deg.to_radians();
            let (sd, cd) = dec.sin_cos();
            let (sr, cr) = ra.sin_cos();
            instances.push(PointInstance {
                pos_size: [
                    (lm.distance_mpc * cd * cr) as f32,
                    (lm.distance_mpc * cd * sr) as f32,
                    (lm.distance_mpc * sd) as f32,
                    7.2,
                ],
                color_alpha: [0.50, 0.90, 0.44, 0.95],
            });
        }
        instances.push(PointInstance {
            pos_size: [0.0, 0.0, 0.0, 8.5],
            color_alpha: [0.50, 0.95, 0.45, 0.98],
        });
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cosmicflows_extragalactic_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.cosmos_count = instances.len() as u32;
        self.cosmos_vb = Some(buf);
    }

    pub fn loaded_galaxy_count(&self) -> usize {
        self.galaxy_count as usize
    }

    pub fn loaded_cosmos_count(&self) -> usize {
        self.cosmos_count as usize
    }

    /// Propagate and upload all real NASA/JPL SBDB asteroids at exact heliocentric ICRS `AU`
    /// coordinates for `jd_tdb` into GPU VRAM for 1-draw-call instanced rendering!
    pub fn upload_sbdb_asteroids(
        &mut self,
        device: &wgpu::Device,
        asteroids: &[SbdbAsteroidRecord],
        jd_tdb: f64,
    ) {
        if asteroids.is_empty() {
            self.asteroid_vb = None;
            self.asteroid_count = 0;
            return;
        }
        let mut instances = Vec::with_capacity(asteroids.len());
        for a in asteroids {
            let p_au = sbdb_asteroid_heliocentric_icrs_au(a, jd_tdb);
            let (rgb, size_px, alpha) = match a.orbit_class.as_str() {
                "APO" | "ATE" | "AMO" | "IEO" => ([0.50, 0.88, 0.42], 2.2, 0.78), // NEOs: Luminous Sage accent
                "TJN" => ([0.95, 0.76, 0.46], 2.0, 0.62),                         // Jupiter Trojans: warm amber
                "CEN" | "TNO" => ([0.62, 0.80, 0.98], 2.0, 0.56),                 // Outer Centaurs/TNOs
                _ => ([0.84, 0.79, 0.70], 1.65, 0.42),                            // Main Belt silicate/carbon dust
            };
            instances.push(PointInstance {
                pos_size: [p_au[0] as f32, p_au[1] as f32, p_au[2] as f32, size_px],
                color_alpha: [rgb[0], rgb[1], rgb[2], alpha],
            });
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jpl_sbdb_asteroid_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.asteroid_count = instances.len() as u32;
        self.asteroid_vb = Some(buf);
    }

    pub fn loaded_star_count(&self) -> usize {
        self.star_count as usize
    }

    pub fn loaded_asteroid_count(&self) -> usize {
        self.asteroid_count as usize
    }

    pub fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w != self.width || h != self.height {
            self.width = w;
            self.height = h;
            self.depth_view = create_depth_view(device, w, h);
        }
    }

    /// Encode the complete 1:1 true-scale photorealistic 3D universe pass into `target_view`.
    pub fn encode_universe_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        scene: &RenderSceneInput<'_>,
    ) -> RenderStats {
        let aspect = (self.width as f32) / (self.height as f32).max(1.0);
        let view = scene.camera.view_matrix_at_origin();
        let proj = scene.camera.reverse_z_projection(aspect);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        // Find exact Sun, Earth, and Moon SSB positions in f64 meters
        let sun_pos = find_body_ssb(scene.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
        let earth_pos = find_body_ssb(scene.bodies, NAIF_EARTH);
        let moon_pos = find_body_ssb(scene.bodies, NAIF_MOON);
        let moon_rad = scene
            .bodies
            .iter()
            .find(|b| b.naif_id == NAIF_MOON)
            .map(|b| b.radii_m[0])
            .unwrap_or(1_737_400.0);

        let cam_to_sun = (sun_pos - scene.camera.position_ssb_m).normalize_or_zero();
        let live_sky_flag = if matches!(scene.camera.mode, CameraMode::LiveEarthSky { .. }) {
            1.0_f32
        } else {
            0.0_f32
        };

        let cam_rel_sun_au = (scene.camera.position_ssb_m - sun_pos) / AU_METERS;
        let cam_dist_au = match scene.camera.mode {
            CameraMode::TargetOrbit { distance_m, .. } => distance_m / AU_METERS,
            CameraMode::LiveEarthSky { .. } => 0.0,
        };
        // Smoothly reveal the 60,000-body real Main Belt & Trojans at interplanetary scale (>= 0.15 AU)
        let asteroid_vis = if scene.show_asteroids && live_sky_flag < 0.5 {
            ((cam_dist_au - 0.12) / 0.65).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        let (cam_rel_aux, is_cosmic_scale) = match scene.cosmic_mode {
            CosmicSceneMode::SolarSystem => (
                [
                    cam_rel_sun_au.x as f32,
                    cam_rel_sun_au.y as f32,
                    cam_rel_sun_au.z as f32,
                    asteroid_vis,
                ],
                false,
            ),
            CosmicSceneMode::MilkyWayGalaxy { cam_pos_kpc } => {
                ([cam_pos_kpc[0], cam_pos_kpc[1], cam_pos_kpc[2], 1_000.0], true)
            }
            CosmicSceneMode::ExtragalacticCosmos { cam_pos_mpc } => {
                ([cam_pos_mpc[0], cam_pos_mpc[1], cam_pos_mpc[2], 150.0], true)
            }
        };

        let frame_u = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            cam_forward: [
                scene.camera.forward_icrs.x as f32,
                scene.camera.forward_icrs.y as f32,
                scene.camera.forward_icrs.z as f32,
                (0.5 * scene.camera.fov_y_rad).tan() as f32,
            ],
            cam_right: [
                scene.camera.right_icrs.x as f32,
                scene.camera.right_icrs.y as f32,
                scene.camera.right_icrs.z as f32,
                aspect,
            ],
            cam_up: [
                scene.camera.up_icrs.x as f32,
                scene.camera.up_icrs.y as f32,
                scene.camera.up_icrs.z as f32,
                if is_cosmic_scale { 0.0 } else { live_sky_flag },
            ],
            zenith_sun: [
                scene.camera.zenith_icrs.x as f32,
                scene.camera.zenith_icrs.y as f32,
                scene.camera.zenith_icrs.z as f32,
                scene.sun_apparent_alt_rad,
            ],
            sun_dir_time: [
                cam_to_sun.x as f32,
                cam_to_sun.y as f32,
                cam_to_sun.z as f32,
                scene.elapsed_time_s,
            ],
            viewport_px: [
                self.width as f32,
                self.height as f32,
                1.0 / (self.width.max(1) as f32),
                1.0 / (self.height.max(1) as f32),
            ],
            cam_rel_sun_au: cam_rel_aux,
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u));

        // In 3D Milky Way Galaxy (M2.01) or Extragalactic Cosmic Web (M3.01) modes, render volumetric cosmic cloud!
        if is_cosmic_scale {
            let mut projections = Vec::new();
            let project_cosmic = |world_pt: [f64; 3], cam_pt: [f32; 3], scale: f32| -> Option<(f32, f32, f64)> {
                let rel = Vec3::new(
                    (world_pt[0] as f32 - cam_pt[0]) * scale,
                    (world_pt[1] as f32 - cam_pt[1]) * scale,
                    (world_pt[2] as f32 - cam_pt[2]) * scale,
                );
                let dist = ((world_pt[0] - cam_pt[0] as f64).powi(2)
                    + (world_pt[1] - cam_pt[1] as f64).powi(2)
                    + (world_pt[2] - cam_pt[2] as f64).powi(2))
                .sqrt();
                let clip = view_proj * Vec4::new(rel.x, rel.y, rel.z, 1.0);
                if clip.w <= 0.0 {
                    return None;
                }
                let ndc = clip.truncate() / clip.w;
                if ndc.x.abs() > 1.0 || ndc.y.abs() > 1.0 {
                    return None;
                }
                let sx = (ndc.x * 0.5 + 0.5) * (self.width as f32);
                let sy = (0.5 - ndc.y * 0.5) * (self.height as f32);
                Some((sx, sy, dist))
            };

            let mut cosmic_points_drawn = 0usize;
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("brahmand_cosmic_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.004,
                                g: 0.007,
                                b: 0.012,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                match scene.cosmic_mode {
                    CosmicSceneMode::MilkyWayGalaxy { cam_pos_kpc } => {
                        if self.galaxy_count > 0
                            && let Some(vb) = &self.galaxy_vb
                        {
                            pass.set_pipeline(&self.cosmic_pipeline);
                            pass.set_bind_group(0, &self.frame_bind_group, &[]);
                            pass.set_vertex_buffer(0, vb.slice(..));
                            pass.draw(0..6, 0..self.galaxy_count);
                            cosmic_points_drawn = self.galaxy_count as usize;
                        }
                        let sgr_a = galactic_vec_to_icrs([SUN_GALACTOCENTRIC_R0_KPC, 0.0, -SUN_GALACTIC_Z0_KPC]);
                        let perseus = galactic_vec_to_icrs([-2.2, 5.2, 0.0]);
                        let scutum = galactic_vec_to_icrs([5.0, -3.5, 0.0]);
                        let landmarks: &[(&str, [f64; 3], [u8; 3])] = &[
                            ("Sgr A* Galactic Center (SMBH 4.3e6 Msun)", sgr_a, [255, 224, 150]),
                            ("Solar System (R0 = 8.18 kpc · Orion Spur)", [0.0, 0.0, 0.0], [127, 217, 107]),
                            ("Perseus Spiral Arm (BeSSeL VLBI)", perseus, [140, 200, 255]),
                            ("Scutum-Centaurus Arm", scutum, [155, 195, 255]),
                        ];
                        for (idx, &(lbl, pt, rgb)) in landmarks.iter().enumerate() {
                            if let Some((sx, sy, dkpc)) = project_cosmic(pt, cam_pos_kpc, 1_000.0) {
                                projections.push(ScreenProjection {
                                    naif_id: -100 - idx as i32,
                                    name: format!("{lbl} ({dkpc:.1} kpc)"),
                                    screen_x: sx,
                                    screen_y: sy,
                                    distance_m: dkpc * 3.085_677_58e19,
                                    apparent_radius_px: 3.0,
                                    apparent_magnitude: -2.0,
                                    accent_rgb: rgb,
                                });
                            }
                        }
                    }
                    CosmicSceneMode::ExtragalacticCosmos { cam_pos_mpc } => {
                        if self.cosmos_count > 0
                            && let Some(vb) = &self.cosmos_vb
                        {
                            pass.set_pipeline(&self.cosmic_pipeline);
                            pass.set_bind_group(0, &self.frame_bind_group, &[]);
                            pass.set_vertex_buffer(0, vb.slice(..));
                            pass.draw(0..6, 0..self.cosmos_count);
                            cosmic_points_drawn = self.cosmos_count as usize;
                        }
                        if let Some((sx, sy, dmpc)) = project_cosmic([0.0, 0.0, 0.0], cam_pos_mpc, 150.0) {
                            projections.push(ScreenProjection {
                                naif_id: -200,
                                name: format!("Local Group: Milky Way · M31 · M33 ({dmpc:.0} Mpc)"),
                                screen_x: sx,
                                screen_y: sy,
                                distance_m: dmpc * 3.085_677_58e22,
                                apparent_radius_px: 3.5,
                                apparent_magnitude: -2.0,
                                accent_rgb: [127, 217, 107],
                            });
                        }
                        for (idx, lm) in EXTRAGALACTIC_LANDMARKS.iter().enumerate() {
                            // At > 50 Mpc cosmic-web overview, sub-2 Mpc Local Group galaxies sit < 2 px from origin
                            if lm.distance_mpc < 2.5 {
                                continue;
                            }
                            let ra = lm.ra_deg.to_radians();
                            let dec = lm.dec_deg.to_radians();
                            let (sd, cd) = dec.sin_cos();
                            let (sr, cr) = ra.sin_cos();
                            let pt = [
                                lm.distance_mpc * cd * cr,
                                lm.distance_mpc * cd * sr,
                                lm.distance_mpc * sd,
                            ];
                            if let Some((sx, sy, _)) = project_cosmic(pt, cam_pos_mpc, 150.0) {
                                let too_close = projections
                                    .iter()
                                    .any(|p| (p.screen_x - sx).abs() < 260.0 && (p.screen_y - sy).abs() < 22.0);
                                if too_close || sx > (self.width as f32 - 360.0) {
                                    continue;
                                }
                                projections.push(ScreenProjection {
                                    naif_id: -201 - idx as i32,
                                    name: format!("{} · {:.1} Mpc · z={:.4}", lm.name, lm.distance_mpc, lm.redshift_z),
                                    screen_x: sx,
                                    screen_y: sy,
                                    distance_m: lm.distance_mpc * 3.085_677_58e22,
                                    apparent_radius_px: 3.0,
                                    apparent_magnitude: -1.0,
                                    accent_rgb: [120, 216, 255],
                                });
                            }
                        }
                    }
                    CosmicSceneMode::SolarSystem => {}
                }
            }
            return RenderStats {
                bodies_drawn: 0,
                orbit_vertices: 0,
                stars_drawn: 0,
                asteroids_drawn: 0,
                cosmic_points_drawn,
                real_textures_loaded: self.textures.loaded_real_count,
                projections,
            };
        }

        // Build exact 1:1 camera-relative orbital trajectory line vertices
        let mut line_verts = Vec::new();
        if scene.show_orbits && live_sky_flag < 0.5 {
            for orb in scene.orbits {
                if orb.points_ssb_m.len() < 2 {
                    continue;
                }
                for seg in orb.points_ssb_m.windows(2) {
                    let p0 = to_virtual_camera_relative(
                        DVec3::from_array(seg[0]) - scene.camera.position_ssb_m,
                    );
                    let p1 = to_virtual_camera_relative(
                        DVec3::from_array(seg[1]) - scene.camera.position_ssb_m,
                    );
                    if line_verts.len() + 2 <= self.line_capacity {
                        line_verts.push(LineVertex {
                            position: p0.0.to_array(),
                            color: orb.color,
                        });
                        line_verts.push(LineVertex {
                            position: p1.0.to_array(),
                            color: orb.color,
                        });
                    }
                }
            }
            if !line_verts.is_empty() {
                queue.write_buffer(&self.line_vb, 0, bytemuck::cast_slice(&line_verts));
            }
        }

        // Prepare per-body GPU uniforms & screen projections (100% TRUE 1:1 ANGULAR SCALE!)
        let mut draw_order: Vec<(i32, f64)> = Vec::with_capacity(scene.bodies.len());
        let mut projections = Vec::with_capacity(scene.bodies.len());

        for b in scene.bodies {
            // In Live Earth Sky mode, do not draw Earth from inside its own surface!
            if live_sky_flag > 0.5 && b.naif_id == NAIF_EARTH {
                continue;
            }
            let b_ssb = grid_to_dvec3(&b.ssb_grid_position);
            let rel_m = b_ssb - scene.camera.position_ssb_m;
            let dist_m = rel_m.length();
            if dist_m <= 1.0 {
                continue;
            }

            // Ensure GPU slot exists for this NAIF body
            self.ensure_body_slot(device, b.naif_id);

            let (virt_center, scale_factor) = to_virtual_camera_relative(rel_m);
            let r_eq = b.radii_m[0].max(1_000.0);
            let r_eq2 = b.radii_m[1].max(r_eq);
            let r_pol = b.radii_m[2].max(r_eq * 0.5);
            let c_over_a = (r_pol / r_eq) as f32;

            // Body-fixed -> ICRS rotation matrix is transpose of `icrf_to_body_fixed`!
            let r_bf_to_icrs = transpose_mat4(&b.icrf_to_body_fixed);
            let scale_vec = Vec3::new(
                (r_eq * scale_factor) as f32,
                (r_eq2 * scale_factor) as f32,
                (r_pol * scale_factor) as f32,
            );
            let model = Mat4::from_translation(virt_center)
                * r_bf_to_icrs
                * Mat4::from_scale(scale_vec);

            let body_to_sun = (sun_pos - b_ssb).normalize_or_zero();
            let (kind_f, atmo_rgb, atmo_str) = body_optical_profile(b.naif_id);

            // Live analytic Lunar eclipse umbra shadow data for Earth!
            let mut eclipse_moon = [0.0f32; 4];
            let mut sun_ang_rad = 0.00465_f32; // ~0.266° solar radius at 1 AU
            if b.naif_id == NAIF_EARTH
                && let (Some(ep), Some(mp)) = (earth_pos, moon_pos)
            {
                let m_rel_icrs = mp - ep;
                // Transform Moon into Earth body-fixed frame normalized by Earth R_eq
                let m_bf = mat3_dvec_rowmajor(&b.icrf_to_body_fixed, m_rel_icrs) / r_eq;
                eclipse_moon = [
                    m_bf.x as f32,
                    m_bf.y as f32,
                    m_bf.z as f32,
                    (moon_rad / r_eq) as f32,
                ];
                let d_sun = (sun_pos - ep).length().max(1.0);
                sun_ang_rad = (695_700_000.0 / d_sun) as f32;
            }

            let has_clouds = if b.naif_id == NAIF_EARTH && self.textures.earth_clouds.is_real_asset
            {
                1.0
            } else {
                0.0
            };
            let has_night = if b.naif_id == NAIF_EARTH && self.textures.earth_night.is_real_asset {
                1.0
            } else {
                0.0
            };

            let u = BodyUniforms {
                model: model.to_cols_array_2d(),
                rot_icrs: r_bf_to_icrs.to_cols_array_2d(),
                sun_dir_kind: [
                    body_to_sun.x as f32,
                    body_to_sun.y as f32,
                    body_to_sun.z as f32,
                    kind_f,
                ],
                atmo_color_strength: [atmo_rgb[0], atmo_rgb[1], atmo_rgb[2], atmo_str],
                eclipse_moon,
                extra_params: [sun_ang_rad, has_clouds, has_night, c_over_a],
            };

            if let Some(slot) = self.body_slots.get(&b.naif_id) {
                queue.write_buffer(&slot.uniform_buf, 0, bytemuck::bytes_of(&u));
                draw_order.push((b.naif_id, dist_m));
            }

            // Compute exact screen-space projection + real apparent magnitude for HUD target reticles
            // (Skip distant background bodies physically occluded behind a foreground planet globe!)
            let dir_b = rel_m / dist_m;
            let occluded = scene.bodies.iter().any(|other| {
                if other.naif_id == b.naif_id
                    || (live_sky_flag > 0.5 && other.naif_id == NAIF_EARTH)
                {
                    return false;
                }
                let rel_o = grid_to_dvec3(&other.ssb_grid_position) - scene.camera.position_ssb_m;
                let dist_o = rel_o.length();
                if dist_o <= 1.0 || dist_o >= dist_m {
                    return false;
                }
                let r_o = other.radii_m[0].max(1_000.0);
                let ang_o = (r_o / dist_o).atan();
                let sep = dir_b.dot(rel_o / dist_o).clamp(-1.0, 1.0).acos();
                sep < ang_o * 1.04
            });
            if !occluded
                && let Some((sx, sy, d_m)) = scene.camera.project_ssb_to_screen(
                    b_ssb,
                    self.width as f32,
                    self.height as f32,
                )
            {
                let half_fov_tan = (0.5 * scene.camera.fov_y_rad).tan();
                let ang_rad = (r_eq / d_m).atan();
                let app_r_px = ((ang_rad.tan() / half_fov_tan) * 0.5 * (self.height as f64)) as f32;
                let r_sun_au = (b_ssb - sun_pos).length() / AU_METERS;
                let delta_au = d_m / AU_METERS;
                let phase_deg = if b.naif_id == NAIF_SUN {
                    0.0
                } else {
                    let to_sun = (sun_pos - b_ssb).normalize_or_zero();
                    let to_cam = (scene.camera.position_ssb_m - b_ssb).normalize_or_zero();
                    to_sun.dot(to_cam).clamp(-1.0, 1.0).acos().to_degrees()
                };
                let v_mag = apparent_visual_magnitude(b.naif_id, r_sun_au, delta_au, phase_deg);
                projections.push(ScreenProjection {
                    naif_id: b.naif_id,
                    name: b.name.clone(),
                    screen_x: sx,
                    screen_y: sy,
                    distance_m: d_m,
                    apparent_radius_px: app_r_px,
                    apparent_magnitude: v_mag,
                    accent_rgb: body_hud_rgb(b.naif_id),
                });
            }
        }

        // Render back-to-front so transparent Saturn rings composite cleanly over distant cosmos!
        draw_order.sort_by(|a, b| b.1.total_cmp(&a.1));

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("brahmand_universe_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0), // Reverse-Z far = 0.0!
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 1. Real Galactic Milky Way / Live Earth Sky Dome
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.draw(0..3, 0..1);

            // 1b. GPU-Instanced 3D Planckian ESA Gaia DR3 Starfield (1 instanced draw call for 60k stars!)
            let mut stars_drawn = 0usize;
            if scene.show_gaia_stars
                && self.star_count > 0
                && let Some(vb) = &self.star_vb
            {
                pass.set_pipeline(&self.star_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.draw(0..6, 0..self.star_count);
                stars_drawn = self.star_count as usize;
            }

            // 2. Razor-thin real DE440 orbital trajectory polylines
            if !line_verts.is_empty() {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, self.line_vb.slice(..));
                pass.draw(0..(line_verts.len() as u32), 0..1);
            }

            // 2b. GPU-Instanced 60,000 Real NASA/JPL SBDB Asteroid Belt & Trojans (1 instanced draw call!)
            let mut asteroids_drawn = 0usize;
            if asteroid_vis > 0.001
                && self.asteroid_count > 0
                && let Some(vb) = &self.asteroid_vb
            {
                pass.set_pipeline(&self.asteroid_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.draw(0..6, 0..self.asteroid_count);
                asteroids_drawn = self.asteroid_count as usize;
            }

            // 3. All 1:1 Physically-Based Oblate Planets, Moons & Sun
            pass.set_pipeline(&self.planet_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_vertex_buffer(0, self.sphere_vb.slice(..));
            pass.set_index_buffer(self.sphere_ib.slice(..), wgpu::IndexFormat::Uint32);
            for &(naif_id, _) in &draw_order {
                if let Some(slot) = self.body_slots.get(&naif_id) {
                    pass.set_bind_group(1, &slot.bind_group, &[]);
                    pass.draw_indexed(0..self.sphere_index_count, 0, 0..1);
                }
            }

            // 4. Saturn Translucent Cassini Rings (with analytic oblate Saturn shadow!)
            if let Some(sat_slot) = self.body_slots.get(&NAIF_SATURN_BARYCENTER) {
                pass.set_pipeline(&self.ring_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &sat_slot.bind_group, &[]);
                pass.set_vertex_buffer(0, self.ring_vb.slice(..));
                pass.set_index_buffer(self.ring_ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.ring_index_count, 0, 0..1);
            }

            RenderStats {
                bodies_drawn: draw_order.len(),
                orbit_vertices: line_verts.len(),
                stars_drawn,
                asteroids_drawn,
                cosmic_points_drawn: 0,
                real_textures_loaded: self.textures.loaded_real_count,
                projections,
            }
        }
    }

    fn ensure_body_slot(&mut self, device: &wgpu::Device, naif_id: i32) {
        if self.body_slots.contains_key(&naif_id) {
            return;
        }
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("body_uniform_buf"),
            size: std::mem::size_of::<BodyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let albedo_view = &self.textures.albedo_for(naif_id).view;
        let night_view = if naif_id == NAIF_EARTH {
            &self.textures.earth_night.view
        } else {
            &self.textures.black_dummy.view
        };
        let cloud_view = if naif_id == NAIF_EARTH {
            &self.textures.earth_clouds.view
        } else {
            &self.textures.black_dummy.view
        };
        let ring_view = &self.textures.saturn_rings.view;

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("body_bg"),
            layout: &self.body_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(night_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(cloud_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(ring_view),
                },
            ],
        });
        self.body_slots.insert(
            naif_id,
            BodyGpuSlot {
                uniform_buf,
                bind_group,
            },
        );
    }
}

/// Depth-preserving logarithmic camera-relative compression for distant AU-scale bodies:
/// Preserves **100% EXACT 1:1 physical angular diameter** (`R_virt / d_virt == R_real / d_real`)
/// AND exact depth ordering from `100 km` LEO to `45 AU` without `f32` overflow or Z-fighting!
fn to_virtual_camera_relative(rel_m: DVec3) -> (Vec3, f64) {
    let d = rel_m.length();
    if d <= 1.0 {
        return (Vec3::ZERO, 1.0 / 1_000.0);
    }
    const LINEAR_MAX_M: f64 = 50_000_000.0; // 50,000 km linear 1:1 km scale
    let d_virt = if d <= LINEAR_MAX_M {
        d / 1_000.0
    } else {
        50_000.0 + 25_000.0 * (d / LINEAR_MAX_M).ln()
    };
    let scale = d_virt / d;
    let v = (rel_m * scale).as_vec3();
    (v, scale)
}

fn grid_to_dvec3(g: &brahmand_kernel::GridPosition) -> DVec3 {
    DVec3::new(
        (g.cell[0] as f64) * g.cell_size_m + g.offset_m[0],
        (g.cell[1] as f64) * g.cell_size_m + g.offset_m[1],
        (g.cell[2] as f64) * g.cell_size_m + g.offset_m[2],
    )
}

fn find_body_ssb(bodies: &[BodyRenderSnapshot], naif_id: i32) -> Option<DVec3> {
    bodies
        .iter()
        .find(|b| b.naif_id == naif_id)
        .map(|b| grid_to_dvec3(&b.ssb_grid_position))
}

fn transpose_mat4(m: &[[f64; 3]; 3]) -> Mat4 {
    // Transpose of ICRF->BodyFixed gives BodyFixed->ICRF; columns are body +X, +Y, +Z in ICRS!
    Mat4::from_cols(
        Vec4::new(m[0][0] as f32, m[0][1] as f32, m[0][2] as f32, 0.0),
        Vec4::new(m[1][0] as f32, m[1][1] as f32, m[1][2] as f32, 0.0),
        Vec4::new(m[2][0] as f32, m[2][1] as f32, m[2][2] as f32, 0.0),
        Vec4::W,
    )
}

fn mat3_dvec_rowmajor(m: &[[f64; 3]; 3], v: DVec3) -> DVec3 {
    DVec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

/// Physical atmospheric Rayleigh scatter colors & shader classification per Solar System body.
fn body_optical_profile(naif_id: i32) -> (f32, [f32; 3], f32) {
    match naif_id {
        NAIF_SUN => (3.0, [1.0, 0.82, 0.45], 0.0),
        NAIF_EARTH => (1.0, [0.24, 0.56, 1.0], 0.92),
        NAIF_VENUS_BARYCENTER => (2.0, [0.95, 0.78, 0.46], 0.78),
        NAIF_MARS_BARYCENTER => (0.0, [0.88, 0.46, 0.28], 0.36),
        NAIF_JUPITER_BARYCENTER => (2.0, [0.86, 0.76, 0.62], 0.24),
        NAIF_SATURN_BARYCENTER => (4.0, [0.90, 0.82, 0.62], 0.28),
        NAIF_URANUS_BARYCENTER => (2.0, [0.52, 0.86, 0.92], 0.45),
        NAIF_NEPTUNE_BARYCENTER => (2.0, [0.24, 0.48, 0.98], 0.52),
        _ => (0.0, [0.0, 0.0, 0.0], 0.0), // Airless Mercury, Moon, Pluto
    }
}

fn body_hud_rgb(naif_id: i32) -> [u8; 3] {
    match naif_id {
        NAIF_SUN => [255, 224, 140],
        NAIF_MERCURY_BARYCENTER => [186, 194, 204],
        NAIF_VENUS_BARYCENTER => [236, 206, 148],
        NAIF_EARTH => [127, 217, 107], // Luminous Sage highlight
        NAIF_MOON => [206, 212, 220],
        NAIF_MARS_BARYCENTER => [232, 128, 92],
        NAIF_JUPITER_BARYCENTER => [226, 190, 146],
        NAIF_SATURN_BARYCENTER => [238, 216, 162],
        NAIF_URANUS_BARYCENTER => [146, 224, 232],
        NAIF_NEPTUNE_BARYCENTER => [114, 164, 248],
        NAIF_PLUTO_BARYCENTER => [206, 186, 174],
        _ => [200, 210, 220],
    }
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("brahmand_depth_reverse_z"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}
