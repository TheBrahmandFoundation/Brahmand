//! 1:1 True-Scale Hyper-Realistic Apple Silicon Metal / Vulkan `wgpu` Renderer (`BrahmandRenderer`).
//!
//! Covers all 6 Overnight Flagship Pillars:
//! - Pillar A: Hierarchical Spherical Quadtree / CDLOD planetary patches + Terrarium 3D DEM relief
//!   + altitude-aware planetary micro-relief & zonal gas-giant flow shaders.
//! - Pillar B: Boiling 3D convective solar photosphere + Snodgrass-Ulrich differential rotation +
//!   live NOAA SWPC dark sunspots (umbra/penumbra/faculae) + Eddington limb darkening + volumetric
//!   corona/chromospheric spicules + 3D magnetic prominence arches.
//! - Pillar C: 3D color-coded velocity direction arrows (Orbital, Galactic 828k km/h, M31 400k km/h,
//!   CMB Dipole 2.16M km/h).
//! - Pillar D: Live 3D Multi-Planet Exoplanet Systems (`6,488` planets / `4,877` host systems) +
//!   all `25,000` Cosmicflows-4 + `13,970` OpenNGC galaxies + `40,001` Gaia DR3 stars.
//! - Pillar E: Adaptive 4-Tier GPU LOD (`Tier 0 Legacy` .. `Tier 3 Cinema`), strictly bounded `64`-slot
//!   GPU `Texture2DArray` tile atlas, and `<= 5` batched instanced cosmic draw calls.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3, Vec4};
use std::collections::HashMap;
use std::path::Path;
use wgpu::util::DeviceExt;

use brahmand_kernel::{
    AU_METERS, BlackHoleRecord, BodyRenderSnapshot, CraftClass, DeepSkyKind,
    EXTRAGALACTIC_LANDMARKS, ExoplanetHostSystem, ExtragalacticObject, GaiaStarRecord,
    IdentifiedStarCatalog, IdentifiedStarRecord, LY_PER_PARSEC, LiveDeepSpaceMissionState,
    LiveFlightState, LiveSatelliteState, NAIF_EARTH, NAIF_JUPITER_BARYCENTER,
    NAIF_MARS_BARYCENTER, NAIF_MERCURY_BARYCENTER, NAIF_MOON, NAIF_NEPTUNE_BARYCENTER,
    NAIF_PLUTO_BARYCENTER, NAIF_SATURN_BARYCENTER, NAIF_SUN, NAIF_TITAN, NAIF_TRITON,
    NAIF_URANUS_BARYCENTER, NAIF_VENUS_BARYCENTER, NamedExtragalacticCatalog, NebulaRecord,
    OpenNgcObject, PARSEC_METERS, PerformanceTier, PlanetaryMoonCatalog, SUN_GALACTIC_Z0_KPC,
    SUN_GALACTOCENTRIC_R0_KPC, SatelliteCategory, SatelliteOrbitTrack, SbdbAsteroidRecord,
    SgrAStarOrbit, SolarActiveRegionSnapshot, SpeedTelemetry, SphericalQuadtreeSelector,
    TileCacheManager, TileKey, TileLayerKind, apparent_visual_magnitude, blackbody_rgb_from_bp_rp,
    blackbody_rgb_from_teff, cosmic_motion_telemetry, galactic_vec_to_icrs, is_planetary_moon,
    known_galactic_landmark_distance_kpc, moon_parent_barycenter_id,
    propagate_gaia_star_icrs_at_year, sbdb_asteroid_heliocentric_icrs_au,
};

use crate::atlas::TileAtlasGpu;
use crate::camera::{CameraMode, UniverseCamera};
use crate::craft_meshes::{CraftInstance, CraftVertex, build_craft_mesh};
use crate::mesh::{
    BlackHoleInstance, LineVertex, MarkerInstance, NebulaInstance, PointInstance, SphereVertex,
    build_cdlod_patch_grid, build_saturn_ring_disk, build_solar_prominence_arches,
    build_unit_sphere,
};
use crate::textures::TextureBank;

/// Uniform stride for dynamic-offset CDLOD patch buffer (256 B satisfies all Metal/Vulkan/DX12 limits).
const PATCH_UNIFORM_STRIDE: usize = 256;
const MAX_GPU_PATCHES: usize = 256;
const MAX_GPU_SATELLITES: usize = 16_000;
const MAX_GPU_FLIGHTS: usize = 12_000;
const MAX_GPU_MISSIONS: usize = 64;
const MAX_GPU_NEBULAE: usize = 64;
const MAX_GPU_BLACK_HOLES: usize = 32;
/// Maximum GPU-instanced full lit 3D PBR spacecraft + airliner models drawn simultaneously per frame.
const MAX_GPU_3D_CRAFT: usize = 2_048;
/// Synthetic slot ID used when elevating a nearby identified star into a resolved 3D star sphere.
const RESOLVED_STAR_SLOT_ID: i32 = 90_001;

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
    cam_pos_pc_fade: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SolarUniforms {
    /// x = active_region_count, y = solar_time_days, z = shader_lod (0..3), w = star_teff_k
    params: [f32; 4],
    /// rgb = Planckian star photosphere tint, w = corona_strength
    star_tint_corona: [f32; 4],
    /// Up to 16 live NOAA active regions: [lat_rad, lon_bf_rad, ang_radius_rad, magnetic_activity]
    regions: [[f32; 4]; 16],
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
    zoom_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PatchUniforms {
    lat_lon_rad: [f32; 4],
    imagery_uv: [f32; 4],
    dem_uv: [f32; 4],
    atlas_params: [f32; 4],
    body_center_virt: [f32; 4],
    patch_flags: [f32; 4],
}

/// Real DE440-sampled 3D orbital curve for one Solar System planet.
#[derive(Debug, Clone)]
pub struct OrbitPolyline {
    pub naif_id: i32,
    pub color: [f32; 4],
    pub points_ssb_m: Vec<[f64; 3]>,
}

/// One confirmed planet inside an active 3D Exoplanet System view (`Pillar D`).
#[derive(Debug, Clone)]
pub struct ExoplanetPlanetRenderItem {
    pub name: String,
    pub pos_au: [f64; 3],
    pub vel_m_s: [f64; 3],
    pub semi_major_axis_au: f64,
    pub eccentricity: f64,
    pub inclination_deg: f64,
    pub radius_earth: f64,
    pub mass_earth: Option<f64>,
    pub eq_temp_k: f64,
    pub period_days: f64,
    pub in_habitable_zone: bool,
    pub orbit_points_au: Vec<[f64; 3]>,
}

/// Resolved nearby identified star promoted into a 3D boiling photosphere + corona sphere
/// whenever the FreeFlight or TargetStarOrbit camera approaches within `< 0.05 ly` (`~3,162 AU`).
#[derive(Debug, Clone)]
pub struct ResolvedStarRenderItem {
    pub name: String,
    pub pos_pc: [f64; 3],
    pub radius_m: f64,
    pub teff_k: f64,
    pub rgb: [f32; 3],
}

/// Complete live 3D render description of one of the `4,877` real NASA Exoplanet Host Systems.
#[derive(Debug, Clone)]
pub struct ExoplanetSystemRenderView {
    pub hostname: String,
    pub spectral_type: String,
    pub distance_ly: f64,
    pub host_pos_pc: [f64; 3],
    pub st_teff_k: f64,
    pub st_rad_solar: f64,
    pub st_mass_solar: f64,
    pub hz_inner_au: f64,
    pub hz_outer_au: f64,
    pub planets: Vec<ExoplanetPlanetRenderItem>,
    pub cam_distance_au: f64,
    pub cam_yaw_rad: f64,
    pub cam_pitch_rad: f64,
    pub focused_planet_idx: Option<usize>,
}

/// Projected 2D screen-space metadata emitted per body for crisp scientific HUD reticles & click-to-lock.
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

/// Active cosmic scale rendered by `BrahmandRenderer` across `1 m -> 10^26 m`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CosmicSceneMode {
    /// Milestone 1: 1:1 True-Scale Solar System + 60,000 JPL SBDB Asteroids + Live Earth Sky.
    SolarSystem,
    /// Milestone 2.01: 10^21 m 3D Milky Way Galaxy (Reid 2019 4-Arm Spiral + OpenNGC + 4,877 Exo Systems).
    MilkyWayGalaxy { cam_pos_kpc: [f32; 3] },
    /// Milestone 3.01: 10^26 m 3D Extragalactic Cosmic Web (25,000 Cosmicflows + 13,970 OpenNGC Galaxies).
    ExtragalacticCosmos { cam_pos_mpc: [f32; 3] },
    /// Pillar D: Live 3D Multi-Planet Exoplanet System view (any of the 4,877 NASA host systems!).
    ExoplanetSystem,
}

/// Per-frame scene inputs passed from `OmniverseKernel` into `BrahmandRenderer`.
pub struct RenderSceneInput<'a> {
    pub bodies: &'a [BodyRenderSnapshot],
    pub orbits: &'a [OrbitPolyline],
    pub camera: &'a UniverseCamera,
    pub sun_apparent_alt_rad: f32,
    pub elapsed_time_s: f32,
    pub solar_time_days: f32,
    pub show_orbits: bool,
    pub show_gaia_stars: bool,
    pub show_milky_way_diffuse: bool,
    pub show_asteroids: bool,
    pub show_satellites: bool,
    pub show_flights: bool,
    /// Toggle active multi-country deep-space missions, planetary orbiters & Voyagers 1 & 2.
    pub show_missions: bool,
    /// Toggle Milky Way star-forming nebulae, planetary nebulae, SNRs & dark molecular dust clouds.
    pub show_nebulae: bool,
    /// Toggle real identified black holes (relativistic accretion disks, photon rings & jets).
    pub show_black_holes: bool,
    /// Toggle orbital wake streaks, contrail trails, and focused satellite 3D orbit/ground paths.
    pub show_craft_trails: bool,
    pub show_velocity_vectors: bool,
    pub selected_body: i32,
    pub performance_tier: PerformanceTier,
    pub cosmic_mode: CosmicSceneMode,
    pub exoplanet_system: Option<&'a ExoplanetSystemRenderView>,
    pub live_satellites: &'a [LiveSatelliteState],
    pub live_flights: &'a [LiveFlightState],
    pub live_missions: &'a [LiveDeepSpaceMissionState],
    pub mission_orbits: &'a [OrbitPolyline],
    pub focused_sat_track: Option<&'a SatelliteOrbitTrack>,
    pub focused_sat_norad: Option<u64>,
    pub focused_flight_icao24: Option<&'a str>,
    pub focused_mission_id: Option<&'a str>,
    pub nebulae: &'a [NebulaRecord],
    pub black_holes: &'a [BlackHoleRecord],
    pub sgr_a_s_stars: &'a [SgrAStarOrbit],
    pub focused_nebula_id: Option<&'a str>,
    pub focused_black_hole_id: Option<&'a str>,
    pub named_extragalactic: Option<&'a NamedExtragalacticCatalog>,
    pub nearby_resolved_star: Option<&'a ResolvedStarRenderItem>,
    pub tile_cache: Option<&'a mut TileCacheManager>,
    /// True only in deterministic headless `--verify-*` captures; interactive mode is strictly async (`<= 2` tiles/frame).
    pub sync_tile_uploads: bool,
}

/// Frame statistics reported to HUD, Efficiency Governor, and `--verify-realism-leap` harness.
#[derive(Debug, Clone, Default)]
pub struct RenderStats {
    pub bodies_drawn: usize,
    pub orbit_vertices: usize,
    pub stars_drawn: usize,
    pub asteroids_drawn: usize,
    pub satellites_drawn: usize,
    pub flights_drawn: usize,
    pub cosmic_points_drawn: usize,
    pub real_textures_loaded: usize,
    pub draw_calls_total: usize,
    pub active_quadtree_patches: usize,
    pub deepest_quadtree_zoom: u8,
    pub tile_atlas_used_slots: usize,
    pub projections: Vec<ScreenProjection>,
}

struct BodyGpuSlot {
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Pure-Rust `wgpu 30` Hyper-Realistic Universe Renderer (Apple Silicon Metal / Vulkan / DX12).
pub struct BrahmandRenderer {
    color_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    depth_view: wgpu::TextureView,
    frame_uniform_buf: wgpu::Buffer,
    solar_uniform_buf: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    body_bgl: wgpu::BindGroupLayout,
    body_slots: HashMap<i32, BodyGpuSlot>,

    sky_pipeline: wgpu::RenderPipeline,
    planet_pipeline: wgpu::RenderPipeline,
    corona_pipeline: wgpu::RenderPipeline,
    prominence_pipeline: wgpu::RenderPipeline,
    patch_pipeline: wgpu::RenderPipeline,
    ring_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    star_pipeline: wgpu::RenderPipeline,
    asteroid_pipeline: wgpu::RenderPipeline,
    cosmic_pipeline: wgpu::RenderPipeline,
    marker_pipeline: wgpu::RenderPipeline,
    craft_pipeline: wgpu::RenderPipeline,
    mw_disk_pipeline: wgpu::RenderPipeline,
    nebula_pipeline: wgpu::RenderPipeline,
    bh_pipeline: wgpu::RenderPipeline,

    sphere_vb: wgpu::Buffer,
    sphere_ib: wgpu::Buffer,
    sphere_index_count: u32,

    patch_vb: wgpu::Buffer,
    patch_ib: wgpu::Buffer,
    patch_index_count: u32,
    patch_uniform_buf: wgpu::Buffer,
    patch_bind_group: wgpu::BindGroup,
    tile_atlas: TileAtlasGpu,
    quadtree: SphericalQuadtreeSelector,

    prominence_vb: Option<wgpu::Buffer>,
    prominence_ib: Option<wgpu::Buffer>,
    prominence_index_count: u32,
    noaa_regions: Vec<SolarActiveRegionSnapshot>,

    ring_vb: wgpu::Buffer,
    ring_ib: wgpu::Buffer,
    ring_index_count: u32,
    uranus_ring_vb: wgpu::Buffer,
    uranus_ring_ib: wgpu::Buffer,
    uranus_ring_index_count: u32,

    craft_meshes: [(wgpu::Buffer, wgpu::Buffer, u32); CraftClass::COUNT],
    craft_inst_vb: wgpu::Buffer,

    line_vb: wgpu::Buffer,
    line_capacity: usize,

    star_vb: Option<wgpu::Buffer>,
    star_count: u32,
    asteroid_vb: Option<wgpu::Buffer>,
    asteroid_count: u32,
    asteroid_scratch: Vec<PointInstance>,
    galaxy_vb: Option<wgpu::Buffer>,
    galaxy_count: u32,
    cosmos_vb: Option<wgpu::Buffer>,
    cosmos_count: u32,

    sat_vb: wgpu::Buffer,
    flight_vb: wgpu::Buffer,
    mission_marker_vb: wgpu::Buffer,
    nebula_vb: wgpu::Buffer,
    bh_vb: wgpu::Buffer,
    // Pre-allocated per-frame scratch buffers (zero heap churn at 120 FPS!)
    line_verts_scratch: Vec<LineVertex>,
    sat_markers_scratch: Vec<MarkerInstance>,
    flight_markers_scratch: Vec<MarkerInstance>,
    mission_markers_scratch: Vec<MarkerInstance>,
    nebula_scratch: Vec<NebulaInstance>,
    bh_scratch: Vec<BlackHoleInstance>,
    craft_buckets_scratch: [Vec<CraftInstance>; CraftClass::COUNT],
    craft_packed_scratch: Vec<CraftInstance>,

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
        let tile_atlas = TileAtlasGpu::new(device, queue);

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
        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("brahmand_clamp_tile_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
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

        let patch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("patch_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<PatchUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_uniform_buf"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let solar_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solar_uniform_buf"),
            size: std::mem::size_of::<SolarUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let patch_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cdlod_patch_uniform_buf"),
            size: (MAX_GPU_PATCHES * PATCH_UNIFORM_STRIDE) as u64,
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
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: solar_uniform_buf.as_entire_binding(),
                },
            ],
        });

        let patch_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("patch_bg"),
            layout: &patch_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &patch_uniform_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<PatchUniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&tile_atlas.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&clamp_sampler),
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
        let patch_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("patch_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&body_bgl), Some(&patch_bgl)],
            immediate_size: 0,
        });

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };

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
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let corona_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("solar_corona_pipeline"),
            layout: Some(&body_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("corona_vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("corona_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(additive_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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

        let prominence_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("solar_prominence_pipeline"),
            layout: Some(&body_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("prominence_vs"),
                buffers: &[Some(SphereVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("prominence_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(additive_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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

        let patch_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cdlod_patch_pipeline"),
            layout: Some(&patch_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("patch_vs"),
                buffers: &[Some(SphereVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("patch_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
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
                cull_mode: None,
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
                entry_point: Some("star_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(additive_blend),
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
                    blend: Some(additive_blend),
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

        let marker_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("live_satellite_flight_marker_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("marker_vs"),
                buffers: &[Some(MarkerInstance::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("marker_fs"),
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

        let craft_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("live_3d_pbr_craft_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("craft_vs"),
                buffers: &[Some(CraftVertex::layout()), Some(CraftInstance::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("craft_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let mw_disk_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("milky_way_barred_spiral_disk_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("mw_disk_vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("mw_disk_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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

        let nebula_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("volumetric_nebula_dust_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("nebula_vs"),
                buffers: &[Some(NebulaInstance::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("nebula_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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

        let bh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relativistic_black_hole_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("bh_vs"),
                buffers: &[Some(BlackHoleInstance::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("bh_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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

        let (sphere_verts, sphere_idx) = build_unit_sphere(128, 80);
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

        let (patch_verts, patch_idx) = build_cdlod_patch_grid(16);
        let patch_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cdlod_patch_vb"),
            contents: bytemuck::cast_slice(&patch_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let patch_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cdlod_patch_ib"),
            contents: bytemuck::cast_slice(&patch_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (ring_verts, ring_idx) = build_saturn_ring_disk(220, 1.110, 2.327);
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

        // Authentic Uranian ring system (6/5/4/alpha/beta/eta/gamma/delta/epsilon: 41,837..51,149 km = 1.635..2.005 R_U)
        let (uring_verts, uring_idx) = build_saturn_ring_disk(180, 1.635, 2.005);
        let uranus_ring_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uranus_ring_vb"),
            contents: bytemuck::cast_slice(&uring_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let uranus_ring_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uranus_ring_ib"),
            contents: bytemuck::cast_slice(&uring_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Upload all 11 multi-part parametric lit PBR 3D spacecraft & airliner meshes once!
        let all_craft_classes = [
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
        let craft_meshes = all_craft_classes.map(|cls| {
            let (cv, ci) = build_craft_mesh(cls);
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("craft_mesh_vb"),
                contents: bytemuck::cast_slice(&cv),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("craft_mesh_ib"),
                contents: bytemuck::cast_slice(&ci),
                usage: wgpu::BufferUsages::INDEX,
            });
            (vb, ib, ci.len() as u32)
        });
        let craft_inst_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("craft_instance_vb"),
            size: (MAX_GPU_3D_CRAFT * std::mem::size_of::<CraftInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let line_capacity = 98_304usize;
        let line_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orbit_line_vb"),
            size: (line_capacity * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sat_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("live_satellites_vb"),
            size: (MAX_GPU_SATELLITES * std::mem::size_of::<MarkerInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let flight_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("live_flights_vb"),
            size: (MAX_GPU_FLIGHTS * std::mem::size_of::<MarkerInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mission_marker_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deep_space_missions_vb"),
            size: (MAX_GPU_MISSIONS * std::mem::size_of::<MarkerInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let nebula_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volumetric_nebula_vb"),
            size: (MAX_GPU_NEBULAE * std::mem::size_of::<NebulaInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bh_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relativistic_bh_vb"),
            size: (MAX_GPU_BLACK_HOLES * std::mem::size_of::<BlackHoleInstance>()) as u64,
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
            solar_uniform_buf,
            frame_bind_group,
            body_bgl,
            body_slots: HashMap::new(),
            sky_pipeline,
            planet_pipeline,
            corona_pipeline,
            prominence_pipeline,
            patch_pipeline,
            ring_pipeline,
            line_pipeline,
            star_pipeline,
            asteroid_pipeline,
            cosmic_pipeline,
            marker_pipeline,
            craft_pipeline,
            mw_disk_pipeline,
            nebula_pipeline,
            bh_pipeline,
            sphere_vb,
            sphere_ib,
            sphere_index_count: sphere_idx.len() as u32,
            patch_vb,
            patch_ib,
            patch_index_count: patch_idx.len() as u32,
            patch_uniform_buf,
            patch_bind_group,
            tile_atlas,
            quadtree: SphericalQuadtreeSelector::new(),
            prominence_vb: None,
            prominence_ib: None,
            prominence_index_count: 0,
            noaa_regions: Vec::new(),
            ring_vb,
            ring_ib,
            ring_index_count: ring_idx.len() as u32,
            uranus_ring_vb,
            uranus_ring_ib,
            uranus_ring_index_count: uring_idx.len() as u32,
            craft_meshes,
            craft_inst_vb,
            line_vb,
            line_capacity,
            star_vb: None,
            star_count: 0,
            asteroid_vb: None,
            asteroid_count: 0,
            asteroid_scratch: Vec::new(),
            galaxy_vb: None,
            galaxy_count: 0,
            cosmos_vb: None,
            cosmos_count: 0,
            sat_vb,
            flight_vb,
            mission_marker_vb,
            nebula_vb,
            bh_vb,
            line_verts_scratch: Vec::with_capacity(16_384),
            sat_markers_scratch: Vec::with_capacity(4_096),
            flight_markers_scratch: Vec::with_capacity(4_096),
            mission_markers_scratch: Vec::with_capacity(MAX_GPU_MISSIONS),
            nebula_scratch: Vec::with_capacity(MAX_GPU_NEBULAE),
            bh_scratch: Vec::with_capacity(MAX_GPU_BLACK_HOLES),
            craft_buckets_scratch: std::array::from_fn(|_| Vec::with_capacity(512)),
            craft_packed_scratch: Vec::with_capacity(MAX_GPU_3D_CRAFT),
            textures,
        }
    }

    /// Upload live NOAA SWPC solar active regions (`noaa-swpc-solar-regions.json`) and build
    /// matching 3D magnetic coronal loop prominence arches anchored to each active sunspot group!
    pub fn upload_noaa_solar_regions(
        &mut self,
        device: &wgpu::Device,
        regions: &[SolarActiveRegionSnapshot],
    ) {
        self.noaa_regions = regions.to_vec();
        let arch_specs: Vec<(f32, f32, f32, f32)> = regions
            .iter()
            .take(16)
            .map(|r| {
                (
                    r.latitude_deg.to_radians() as f32,
                    (-r.longitude_deg).to_radians() as f32,
                    r.angular_radius_rad() as f32,
                    r.magnetic_activity_intensity(),
                )
            })
            .collect();
        let (p_verts, p_idx) = build_solar_prominence_arches(&arch_specs);
        if p_idx.is_empty() {
            self.prominence_vb = None;
            self.prominence_ib = None;
            self.prominence_index_count = 0;
            return;
        }
        self.prominence_vb = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solar_prominence_vb"),
            contents: bytemuck::cast_slice(&p_verts),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.prominence_ib = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solar_prominence_ib"),
            contents: bytemuck::cast_slice(&p_idx),
            usage: wgpu::BufferUsages::INDEX,
        }));
        self.prominence_index_count = p_idx.len() as u32;
    }

    /// Register exact JPL SSD geometric-albedo solid fallback maps for any planetary moons
    /// without dedicated global equirectangular maps.
    pub fn register_moon_catalog(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        moons: &PlanetaryMoonCatalog,
    ) {
        self.textures.register_moon_albedo_fallbacks(device, queue, moons);
    }

    /// Upload ALL `100%` real identified stars (`HYG v4.2` + `Gaia DR3 <100pc` + `NASA Exoplanet Hosts`)
    /// in TRUE 3D ICRS parsec-space (`[x_pc, y_pc, z_pc, M_V]`) plus Sol (`[0, 0, 0, +4.83]`) so
    /// unrestricted interstellar flight renders live 3D constellation parallax & inverse-square
    /// brightness in ONE GPU draw call with ZERO procedural stars!
    pub fn upload_identified_stars(
        &mut self,
        device: &wgpu::Device,
        catalog: &IdentifiedStarCatalog,
        target_year: f64,
    ) {
        if catalog.stars.is_empty() {
            self.star_vb = None;
            self.star_count = 0;
            return;
        }
        let mut instances = Vec::with_capacity(catalog.stars.len() + 1);
        // Include Sol at `[0, 0, 0]` (`M_V = +4.83`, `T_eff = 5778 K`) — automatically culled when
        // camera is within 1 AU (where `NAIF_SUN` 3D photosphere renders) and shines back as a real
        // star when exploring Alpha Centauri, Sirius, or the Milky Way!
        let sol_rgb = blackbody_rgb_from_teff(5_778.0);
        instances.push(PointInstance {
            pos_size: [0.0, 0.0, 0.0, 4.83],
            color_alpha: [sol_rgb[0], sol_rgb[1], sol_rgb[2], 1.0],
        });
        for s in &catalog.stars {
            let p_pc = s.position_icrs_pc_at_year(target_year);
            let rgb = s.blackbody_rgb();
            instances.push(PointInstance {
                pos_size: [p_pc[0] as f32, p_pc[1] as f32, p_pc[2] as f32, s.abs_mag],
                color_alpha: [rgb[0], rgb[1], rgb[2], 1.0],
            });
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("identified_3d_star_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.star_count = instances.len() as u32;
        self.star_vb = Some(buf);
    }

    /// Upload real 3D ESA Gaia DR3 stars propagated via exact proper motion to `epoch_year`
    /// in true 3D parsec-space (`[x_pc, y_pc, z_pc, M_V]`) onto GPU VRAM!
    pub fn upload_gaia_stars(&mut self, device: &wgpu::Device, stars: &[GaiaStarRecord]) {
        self.upload_gaia_stars_at_year(device, stars, 2027.0);
    }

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
        let mut instances = Vec::with_capacity(stars.len() + 1);
        let sol_rgb = blackbody_rgb_from_teff(5_778.0);
        instances.push(PointInstance {
            pos_size: [0.0, 0.0, 0.0, 4.83],
            color_alpha: [sol_rgb[0], sol_rgb[1], sol_rgb[2], 1.0],
        });
        for s in stars {
            let dir64 = propagate_gaia_star_icrs_at_year(s, target_year);
            let dist_pc = (1_000.0 / s.parallax_mas.max(0.2)).clamp(1.2, 5_000.0);
            let abs_mag = s.phot_g_mean_mag - 5.0 * (dist_pc / 10.0).log10();
            let rgb = blackbody_rgb_from_bp_rp(s.bp_rp);
            instances.push(PointInstance {
                pos_size: [
                    (dir64[0] * dist_pc) as f32,
                    (dir64[1] * dist_pc) as f32,
                    (dir64[2] * dist_pc) as f32,
                    abs_mag as f32,
                ],
                color_alpha: [rgb[0], rgb[1], rgb[2], 1.0],
            });
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaia_dr3_3d_star_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.star_count = instances.len() as u32;
        self.star_vb = Some(buf);
    }

    /// Upload 3D Milky Way Galaxy strictly from **100% REAL** astronomical catalogs (ZERO procedural
    /// or random filler dots!):
    /// - Real identified 3D stars from `IdentifiedStarCatalog` (`HYG v4.2` + `Gaia DR3`)
    /// - Distance-verified `OpenNGC` galactic nebulae & clusters (`known_galactic_landmark_distance_kpc`)
    /// - ALL `4,877` real NASA Exoplanet Host Systems + `Sagittarius A*` + `Sol`!
    pub fn upload_milky_way_galaxy(
        &mut self,
        device: &wgpu::Device,
        identified_stars: &[IdentifiedStarRecord],
        openngc: &[OpenNgcObject],
        exo_systems: &[ExoplanetHostSystem],
    ) {
        let mut instances =
            Vec::with_capacity(identified_stars.len().min(65_000) + exo_systems.len() + 256);

        // 1. Real identified 3D stars across the local & extended Milky Way disk (kpc)
        for s in identified_stars.iter().take(65_000) {
            let rgb = s.blackbody_rgb();
            let mag = s.abs_mag.clamp(-8.0, 12.0);
            let sz = (1.35 + (2.0 - mag).clamp(0.0, 9.0) * 0.34).clamp(1.25, 4.4);
            let alpha = (0.28 + (4.0 - mag).clamp(0.0, 10.0) * 0.06).clamp(0.22, 0.88);
            instances.push(PointInstance {
                pos_size: [
                    (s.pos_icrs_pc[0] / 1_000.0) as f32,
                    (s.pos_icrs_pc[1] / 1_000.0) as f32,
                    (s.pos_icrs_pc[2] / 1_000.0) as f32,
                    sz,
                ],
                color_alpha: [rgb[0], rgb[1], rgb[2], alpha],
            });
        }

        // 2. ONLY OpenNGC galactic objects with verified published distances (zero constant-shell guesses!)
        for obj in openngc {
            let Some(dist_kpc) =
                known_galactic_landmark_distance_kpc(&obj.name, obj.messier.as_deref())
            else {
                continue;
            };
            let (rgb, size_px, alpha) = match obj.kind {
                DeepSkyKind::EmissionOrHiiNebula => ([1.0, 0.34, 0.56], 5.6, 0.86),
                DeepSkyKind::PlanetaryNebula => ([0.35, 0.92, 0.88], 4.6, 0.82),
                DeepSkyKind::SupernovaRemnant => ([1.0, 0.65, 0.28], 6.0, 0.88),
                DeepSkyKind::ReflectionOrDarkNebula => ([0.46, 0.74, 1.0], 5.0, 0.78),
                DeepSkyKind::GlobularCluster => ([1.0, 0.88, 0.58], 5.4, 0.86),
                DeepSkyKind::OpenCluster => ([0.76, 0.88, 1.0], 4.2, 0.74),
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

        // 3. Overlay ALL 4,877 real NASA Exoplanet Host Systems in exact 3D kpc around the Sun!
        for sys in exo_systems {
            let p_pc = sys.icrs_position_pc();
            let rgb = if sys.has_habitable_zone_planet {
                [0.50, 0.92, 0.44]
            } else {
                blackbody_rgb_from_teff(sys.st_teff_k)
            };
            let sz = if sys.planet_indices.len() >= 4 { 4.2 } else { 2.4 };
            instances.push(PointInstance {
                pos_size: [
                    (p_pc[0] / 1_000.0) as f32,
                    (p_pc[1] / 1_000.0) as f32,
                    (p_pc[2] / 1_000.0) as f32,
                    sz,
                ],
                color_alpha: [rgb[0], rgb[1], rgb[2], 0.78],
            });
        }

        // 4. Sagittarius A* (GRAVITY 2019 R0 = 8.178 kpc) and Sol
        let sgr_a = galactic_vec_to_icrs([SUN_GALACTOCENTRIC_R0_KPC, 0.0, -SUN_GALACTIC_Z0_KPC]);
        instances.push(PointInstance {
            pos_size: [sgr_a[0] as f32, sgr_a[1] as f32, sgr_a[2] as f32, 16.0],
            color_alpha: [1.0, 0.92, 0.72, 0.95],
        });
        instances.push(PointInstance {
            pos_size: [0.0, 0.0, 0.0, 8.0],
            color_alpha: [0.50, 0.88, 0.42, 0.95],
        });
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("milky_way_real_catalog_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.galaxy_count = instances.len() as u32;
        self.galaxy_vb = Some(buf);
    }

    /// Upload STRICTLY NAMED extragalactic galaxies & clusters (`1:1` with `NamedExtragalacticCatalog` —
    /// HARD INVARIANT: ZERO unnamed dots EVER uploaded to GPU!).
    pub fn upload_named_extragalactic_cosmos(
        &mut self,
        device: &wgpu::Device,
        catalog: &NamedExtragalacticCatalog,
    ) {
        let mut instances = Vec::with_capacity(catalog.records.len());
        for rec in &catalog.records {
            if rec.display_name.trim().is_empty() {
                continue; // Hard zero-unnamed-dots guard!
            }
            instances.push(PointInstance {
                pos_size: [
                    rec.pos_icrs_mpc[0] as f32,
                    rec.pos_icrs_mpc[1] as f32,
                    rec.pos_icrs_mpc[2] as f32,
                    rec.size_px,
                ],
                color_alpha: [
                    rec.color_rgb[0],
                    rec.color_rgb[1],
                    rec.color_rgb[2],
                    rec.alpha,
                ],
            });
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("named_extragalactic_cosmos_instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.cosmos_count = instances.len() as u32;
        self.cosmos_vb = Some(buf);
    }

    /// Upload ALL verified Cosmicflows-4 + real `OpenNGC` extragalactic galaxies via `NamedExtragalacticCatalog`
    /// enforcing the strict zero-unnamed-dots invariant!
    pub fn upload_extragalactic_cosmos(
        &mut self,
        device: &wgpu::Device,
        galaxies: &[ExtragalacticObject],
        openngc: &[OpenNgcObject],
    ) {
        let lms: Vec<(&str, f64, f64, f64, f64)> = EXTRAGALACTIC_LANDMARKS
            .iter()
            .map(|l| (l.name, l.ra_deg, l.dec_deg, l.distance_mpc, l.redshift_z))
            .collect();
        let strict = NamedExtragalacticCatalog::build_strict(galaxies, openngc, &lms);
        self.upload_named_extragalactic_cosmos(device, &strict);
    }

    pub fn loaded_galaxy_count(&self) -> usize {
        self.galaxy_count as usize
    }

    pub fn loaded_cosmos_count(&self) -> usize {
        self.cosmos_count as usize
    }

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
        self.fill_asteroid_scratch(asteroids, jd_tdb);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jpl_sbdb_asteroid_instances"),
            contents: bytemuck::cast_slice(&self.asteroid_scratch),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        self.asteroid_count = self.asteroid_scratch.len() as u32;
        self.asteroid_vb = Some(buf);
    }

    /// Zero-reallocation asteroid belt epoch update (`queue.write_buffer` into existing GPU VB — eliminates time-scrub hitches!).
    pub fn update_sbdb_asteroids_in_place(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        asteroids: &[SbdbAsteroidRecord],
        jd_tdb: f64,
    ) {
        if asteroids.is_empty() {
            return;
        }
        if self.asteroid_vb.is_none() || self.asteroid_count as usize != asteroids.len() {
            self.upload_sbdb_asteroids(device, asteroids, jd_tdb);
            return;
        }
        self.fill_asteroid_scratch(asteroids, jd_tdb);
        if let Some(vb) = &self.asteroid_vb {
            queue.write_buffer(vb, 0, bytemuck::cast_slice(&self.asteroid_scratch));
        }
    }

    fn fill_asteroid_scratch(&mut self, asteroids: &[SbdbAsteroidRecord], jd_tdb: f64) {
        self.asteroid_scratch.clear();
        self.asteroid_scratch.reserve(asteroids.len());
        for a in asteroids {
            let p_au = sbdb_asteroid_heliocentric_icrs_au(a, jd_tdb);
            let (rgb, size_px, alpha) = match a.orbit_class.as_str() {
                "APO" | "ATE" | "AMO" | "IEO" => ([0.50, 0.88, 0.42], 2.2, 0.78),
                "TJN" => ([0.95, 0.76, 0.46], 2.0, 0.62),
                "CEN" | "TNO" => ([0.62, 0.80, 0.98], 2.0, 0.56),
                _ => ([0.84, 0.79, 0.70], 1.65, 0.42),
            };
            self.asteroid_scratch.push(PointInstance {
                pos_size: [p_au[0] as f32, p_au[1] as f32, p_au[2] as f32, size_px],
                color_alpha: [rgb[0], rgb[1], rgb[2], alpha],
            });
        }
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
        mut scene: RenderSceneInput<'_>,
    ) -> RenderStats {
        let budget = scene.performance_tier.budget();
        let aspect = (self.width as f32) / (self.height as f32).max(1.0);
        let view = scene.camera.view_matrix_at_origin();
        let proj = scene.camera.reverse_z_projection(aspect);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        // Dispatch Live 3D Multi-Planet Exoplanet System view if active (`Pillar D`)!
        if scene.cosmic_mode == CosmicSceneMode::ExoplanetSystem
            && let Some(exo_sys) = scene.exoplanet_system
        {
            return self.encode_exoplanet_system_pass(
                device,
                queue,
                encoder,
                target_view,
                exo_sys,
                &scene,
                aspect,
            );
        }

        let sun_pos = find_body_ssb(scene.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
        let earth_pos = find_body_ssb(scene.bodies, NAIF_EARTH);
        let moon_pos = find_body_ssb(scene.bodies, NAIF_MOON);
        let moon_rad = scene
            .bodies
            .iter()
            .find(|b| b.naif_id == NAIF_MOON)
            .map(|b| b.radii_m[0])
            .unwrap_or(1_737_400.0);

        // Compute Sun Earth-facing Central-Meridian longitude in Sun body-fixed coordinates so
        // live NOAA SWPC sunspots appear at their EXACT observed heliographic locations!
        let sun_rot = scene
            .bodies
            .iter()
            .find(|b| b.naif_id == NAIF_SUN)
            .map(|b| b.icrf_to_body_fixed)
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let cm_lon_rad = if let Some(ep) = earth_pos {
            let to_e_bf = mat3_dvec_rowmajor(&sun_rot, ep - sun_pos);
            to_e_bf.y.atan2(to_e_bf.x) as f32
        } else {
            0.0_f32
        };

        let cam_pos_pc = scene.camera.position_icrs_pc();
        let cam_dist_sol_pc = cam_pos_pc.length();
        let in_interstellar = cam_dist_sol_pc > 0.001; // > ~206 AU from Sol

        let solar_u = if let Some(rs) = scene.nearby_resolved_star
            && in_interstellar
        {
            // Nearby resolved star uses its exact Planckian blackbody color & zero fake starspots!
            SolarUniforms {
                params: [0.0, scene.solar_time_days, budget.shader_lod, rs.teff_k as f32],
                star_tint_corona: [rs.rgb[0], rs.rgb[1], rs.rgb[2], 1.12],
                regions: [[0.0; 4]; 16],
            }
        } else {
            let mut s = SolarUniforms {
                params: [
                    self.noaa_regions.len().min(16) as f32,
                    scene.solar_time_days,
                    budget.shader_lod,
                    5_778.0,
                ],
                star_tint_corona: [1.0, 0.96, 0.88, if in_interstellar { 0.0 } else { 1.0 }],
                regions: [[0.0; 4]; 16],
            };
            for (i, r) in self.noaa_regions.iter().take(16).enumerate() {
                s.regions[i] = [
                    r.latitude_deg.to_radians() as f32,
                    cm_lon_rad - (r.longitude_deg.to_radians() as f32),
                    (r.angular_radius_rad() as f32).max(0.036),
                    r.magnetic_activity_intensity(),
                ];
            }
            s
        };
        queue.write_buffer(&self.solar_uniform_buf, 0, bytemuck::bytes_of(&solar_u));

        let cam_to_sun = (sun_pos - scene.camera.position_ssb_m).normalize_or_zero();
        let live_sky_flag = if matches!(scene.camera.mode, CameraMode::LiveEarthSky { .. }) {
            1.0_f32
        } else {
            0.0_f32
        };
        let cam_rel_sun_au = (scene.camera.position_ssb_m - sun_pos) / AU_METERS;
        let cam_dist_au = match scene.camera.mode {
            CameraMode::TargetOrbit { distance_m, .. } => distance_m / AU_METERS,
            CameraMode::LiveEarthSky { .. }
            | CameraMode::TargetStarOrbit { .. }
            | CameraMode::TargetDeepSkyOrbit { .. } => 0.0,
            CameraMode::FreeFlight { .. } => cam_rel_sun_au.length(),
        };
        let asteroid_vis = if scene.show_asteroids && live_sky_flag < 0.5 && !in_interstellar {
            ((cam_dist_au - 0.12) / 0.65).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        // Fade starless diffuse Milky Way band smoothly as camera leaves the local disk (> 1,500 pc)
        let mw_diffuse_opacity = if scene.show_milky_way_diffuse {
            (1.0 - ((cam_dist_sol_pc - 1_500.0) / 3_500.0).clamp(0.0, 1.0)) as f32
        } else {
            0.0
        };

        let (cam_rel_aux, is_cosmic_scale) = match scene.cosmic_mode {
            CosmicSceneMode::SolarSystem | CosmicSceneMode::ExoplanetSystem => (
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
            cam_pos_pc_fade: [
                cam_pos_pc.x as f32,
                cam_pos_pc.y as f32,
                cam_pos_pc.z as f32,
                mw_diffuse_opacity,
            ],
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u));

        // 3D Milky Way Galaxy (M2.01) or Extragalactic Cosmic Web (M3.01) + 3D Cosmic Velocity Vectors!
        if is_cosmic_scale {
            return self.encode_cosmic_scale_pass(
                queue,
                encoder,
                target_view,
                &scene,
                view_proj,
                budget.max_cosmic_points as u32,
            );
        }

        // Compute camera altitude above the focused body so we cleanly hide orbit curves
        // whenever zoomed close to a planet's surface (`alt_norm < 2.5`)!
        let selected_alt_norm = scene
            .bodies
            .iter()
            .find(|b| b.naif_id == scene.selected_body)
            .map(|b| {
                let d = (grid_to_dvec3(&b.ssb_grid_position) - scene.camera.position_ssb_m).length();
                let r = b.radii_m[0].max(1_000.0);
                (d - r).max(0.0) / r
            })
            .unwrap_or(100.0);

        // Build 1:1 orbital trajectories + Pillar 1 focused satellite 3D orbit & WGS84 ground track
        // + Glowing Satellite Orbital Wakes & Aircraft Contrails + Pillar C 3D Velocity Arrows!
        self.line_verts_scratch.clear();
        let line_cap = self.line_capacity;
        if scene.show_orbits && live_sky_flag < 0.5 && !in_interstellar {
            for orb in scene.orbits {
                if orb.points_ssb_m.len() < 2 {
                    continue;
                }
                let is_moon_orbit = is_planetary_moon(orb.naif_id) && orb.naif_id != NAIF_MOON;
                if !is_moon_orbit && selected_alt_norm < 1.2 {
                    continue;
                }
                if orb.naif_id == scene.selected_body && !is_moon_orbit && selected_alt_norm < 2.5 {
                    continue;
                }
                for seg in orb.points_ssb_m.windows(2) {
                    let p0 = to_virtual_camera_relative(
                        DVec3::from_array(seg[0]) - scene.camera.position_ssb_m,
                    );
                    let p1 = to_virtual_camera_relative(
                        DVec3::from_array(seg[1]) - scene.camera.position_ssb_m,
                    );
                    if self.line_verts_scratch.len() + 2 <= line_cap {
                        self.line_verts_scratch.push(LineVertex {
                            position: p0.0.to_array(),
                            color: orb.color,
                        });
                        self.line_verts_scratch.push(LineVertex {
                            position: p1.0.to_array(),
                            color: orb.color,
                        });
                    }
                }
            }
        }
        // Focused satellite 3D orbital ellipse + Earth WGS84 surface ground track!
        if scene.show_satellites
            && scene.show_craft_trails
            && live_sky_flag < 0.5
            && !in_interstellar
            && let (Some(ep), Some(track)) = (earth_pos, scene.focused_sat_track)
        {
            let orbit_col = [1.0, 0.88, 0.30, 0.90];
            for seg in track.icrs_rel_earth_pts_m.windows(2) {
                let p0 = to_virtual_camera_relative(
                    ep + DVec3::from_array(seg[0]) - scene.camera.position_ssb_m,
                );
                let p1 = to_virtual_camera_relative(
                    ep + DVec3::from_array(seg[1]) - scene.camera.position_ssb_m,
                );
                if self.line_verts_scratch.len() + 2 <= line_cap {
                    self.line_verts_scratch.push(LineVertex { position: p0.0.to_array(), color: orbit_col });
                    self.line_verts_scratch.push(LineVertex { position: p1.0.to_array(), color: orbit_col });
                }
            }
            let gnd_col = [0.24, 0.86, 0.98, 0.58];
            for seg in track.ground_track_icrs_pts_m.windows(2) {
                let p0 = to_virtual_camera_relative(
                    ep + DVec3::from_array(seg[0]) - scene.camera.position_ssb_m,
                );
                let p1 = to_virtual_camera_relative(
                    ep + DVec3::from_array(seg[1]) - scene.camera.position_ssb_m,
                );
                if self.line_verts_scratch.len() + 2 <= line_cap {
                    self.line_verts_scratch.push(LineVertex { position: p0.0.to_array(), color: gnd_col });
                    self.line_verts_scratch.push(LineVertex { position: p1.0.to_array(), color: gnd_col });
                }
            }
        }
        // Pillar C: 3D orbital velocity vector arrow on the selected body + Galactic Apex arrow on Sun!
        if scene.show_velocity_vectors
            && live_sky_flag < 0.5
            && !in_interstellar
            && let Some(sb) = scene.bodies.iter().find(|b| b.naif_id == scene.selected_body)
        {
            let b_ssb = grid_to_dvec3(&sb.ssb_grid_position);
            let rel_m = b_ssb - scene.camera.position_ssb_m;
            let (virt_c, scale_f) = to_virtual_camera_relative(rel_m);
            let r_virt = (sb.radii_m[0].max(1_000.0) * scale_f) as f32;
            let vel_dir = if sb.naif_id == NAIF_SUN {
                let cm = cosmic_motion_telemetry();
                Vec3::new(
                    cm.galactic_orbit_dir_icrs[0] as f32,
                    cm.galactic_orbit_dir_icrs[1] as f32,
                    cm.galactic_orbit_dir_icrs[2] as f32,
                )
            } else {
                let ref_parent_id = moon_parent_barycenter_id(sb.naif_id).unwrap_or(NAIF_SUN);
                let parent_v = scene
                    .bodies
                    .iter()
                    .find(|b| b.naif_id == ref_parent_id)
                    .map(|b| b.velocity_m_s)
                    .unwrap_or([0.0; 3]);
                let dv = DVec3::new(
                    sb.velocity_m_s[0] - parent_v[0],
                    sb.velocity_m_s[1] - parent_v[1],
                    sb.velocity_m_s[2] - parent_v[2],
                );
                dv.normalize_or_zero().as_vec3()
            };
            if vel_dir.length_squared() > 0.5 {
                let arrow_len = (r_virt * 1.45).max(virt_c.length() * 0.14);
                let start = virt_c + vel_dir * (r_virt * 1.12);
                let col = if sb.naif_id == NAIF_SUN {
                    [0.38, 0.72, 1.0, 0.92]
                } else {
                    [0.50, 0.88, 0.42, 0.95]
                };
                push_3d_arrow(&mut self.line_verts_scratch, line_cap, start, vel_dir, arrow_len, col);
            }
        }

        // Upload live 3D PBR spacecraft & airliners (seamless distance LOD!) + glowing wakes/contrails
        // + active multi-country deep-space missions & Voyagers 1 & 2 + distant background markers!
        let mut sat_draw_count = 0u32;
        let mut flight_draw_count = 0u32;
        let mut mission_marker_draw_count = 0u32;
        let mut craft_ranges: [(u32, u32); CraftClass::COUNT] = [(0, 0); CraftClass::COUNT];
        for b in &mut self.craft_buckets_scratch {
            b.clear();
        }
        self.sat_markers_scratch.clear();
        self.flight_markers_scratch.clear();
        self.mission_markers_scratch.clear();
        self.nebula_scratch.clear();
        self.bh_scratch.clear();

        let max_3d_per_group = match scene.performance_tier {
            PerformanceTier::Tier3Cinema => 512usize,
            PerformanceTier::Tier2High => 280usize,
            PerformanceTier::Tier1Balanced => 140usize,
            PerformanceTier::Tier0Legacy => 48usize,
        };

        if live_sky_flag < 0.5
            && !in_interstellar
            && let Some(ep) = earth_pos
        {
            let earth_cam_dist_m = (ep - scene.camera.position_ssb_m).length();
            if scene.show_satellites
                && !scene.live_satellites.is_empty()
                && earth_cam_dist_m < 0.35 * AU_METERS
            {
                let cap = scene
                    .live_satellites
                    .len()
                    .min(budget.max_satellites)
                    .min(MAX_GPU_SATELLITES);

                // Select nearest / priority satellites for full multi-part lit 3D PBR meshes
                let mut sat_3d_count = 0usize;
                let near_3d_dist_m = (earth_cam_dist_m * 0.92).max(12_000_000.0);

                for sat in scene.live_satellites.iter().take(cap) {
                    let rel_earth = DVec3::from_array(sat.icrs_rel_earth_m);
                    let sat_ssb = ep + rel_earth;
                    let rel_cam = sat_ssb - scene.camera.position_ssb_m;
                    let dist_cam_m = rel_cam.length();
                    let (virt_p, scale_f) = to_virtual_camera_relative(rel_cam);
                    let is_focused = scene.focused_sat_norad == Some(sat.norad_id);
                    let mut rgb = sat.regime.color_rgb();
                    if !sat.sunlit && !is_focused {
                        rgb = [rgb[0] * 0.68, rgb[1] * 0.72, rgb[2] * 0.85];
                    }

                    let vel_vec = DVec3::from_array(sat.vel_icrs_rel_earth_m_s);
                    let fwd = vel_vec.normalize_or_zero();
                    let up_rad = rel_earth.normalize_or_zero();

                    let promote_3d = sat_3d_count < max_3d_per_group
                        && (is_focused
                            || sat.craft_class == CraftClass::SpaceStation
                            || sat.craft_class == CraftClass::SpaceTelescope
                            || dist_cam_m < near_3d_dist_m);

                    if promote_3d && fwd.length_squared() > 0.25 && up_rad.length_squared() > 0.25 {
                        // True 1:1 physical meters right beside the spacecraft (`d_cam < 20 km`),
                        // smoothly blending to crisp readable 3D silhouette scale from orbital overview!
                        let phys_span_virt = (sat.craft_class.nominal_wingspan_m() * scale_f) as f32;
                        let virt_d = virt_p.length().max(0.01);
                        let min_readable = if is_focused {
                            if dist_cam_m < 25_000.0 {
                                phys_span_virt // true 1:1 meters for close-up fly-by!
                            } else {
                                (virt_d * 0.022).clamp(phys_span_virt, 420.0)
                            }
                        } else if sat.craft_class == CraftClass::SpaceStation
                            || sat.craft_class == CraftClass::SpaceTelescope
                        {
                            (virt_d * 0.014).clamp(phys_span_virt, 280.0)
                        } else {
                            (virt_d * 0.0075).clamp(phys_span_virt, 130.0)
                        };
                        let scale_virt = phys_span_virt.max(min_readable);
                        let cls_idx = (sat.craft_class as usize).min(4);
                        self.craft_buckets_scratch[cls_idx].push(CraftInstance {
                            pos_scale: [virt_p.x, virt_p.y, virt_p.z, scale_virt],
                            forward_focus: [
                                fwd.x as f32,
                                fwd.y as f32,
                                fwd.z as f32,
                                if is_focused { 1.0 } else { 0.0 },
                            ],
                            up_sunlit: [
                                up_rad.x as f32,
                                up_rad.y as f32,
                                up_rad.z as f32,
                                if sat.sunlit { 1.0 } else { 0.35 },
                            ],
                            tint_phase: [
                                rgb[0],
                                rgb[1],
                                rgb[2],
                                ((sat.norad_id % 997) as f32) / 997.0,
                            ],
                        });
                        sat_3d_count += 1;

                        // Glowing tapered orbital motion wake streak so smooth 60/120 Hz flight is unmistakable!
                        if scene.show_craft_trails && self.line_verts_scratch.len() + 4 <= line_cap {
                            let speed_m_s = vel_vec.length().clamp(1_000.0, 12_000.0);
                            // ~32 s wake at orbital view, tighter ~3 s wake up close beside the spacecraft
                            let wake_s = if dist_cam_m < 80_000.0 {
                                2.2
                            } else if is_focused {
                                42.0
                            } else {
                                26.0
                            };
                            let tail_mid_m = sat_ssb - fwd * (speed_m_s * wake_s * 0.45);
                            let tail_end_m = sat_ssb - fwd * (speed_m_s * wake_s);
                            let p_mid = to_virtual_camera_relative(tail_mid_m - scene.camera.position_ssb_m).0;
                            let p_end = to_virtual_camera_relative(tail_end_m - scene.camera.position_ssb_m).0;
                            let head_a = if is_focused { 0.85 } else { 0.48 };
                            self.line_verts_scratch.push(LineVertex {
                                position: virt_p.to_array(),
                                color: [rgb[0], rgb[1], rgb[2], head_a],
                            });
                            self.line_verts_scratch.push(LineVertex {
                                position: p_mid.to_array(),
                                color: [rgb[0], rgb[1], rgb[2], head_a * 0.45],
                            });
                            self.line_verts_scratch.push(LineVertex {
                                position: p_mid.to_array(),
                                color: [rgb[0], rgb[1], rgb[2], head_a * 0.45],
                            });
                            self.line_verts_scratch.push(LineVertex {
                                position: p_end.to_array(),
                                color: [rgb[0], rgb[1], rgb[2], 0.0],
                            });
                        }
                    } else {
                        let size_px = if sat.category == SatelliteCategory::Stations {
                            6.5
                        } else if sat.category == SatelliteCategory::Gnss
                            || sat.category == SatelliteCategory::Weather
                        {
                            4.2
                        } else {
                            3.0
                        };
                        self.sat_markers_scratch.push(MarkerInstance {
                            pos_size: [virt_p.x, virt_p.y, virt_p.z, size_px],
                            color_kind: [rgb[0], rgb[1], rgb[2], 0.0],
                            heading_alpha: [0.0, 0.0, 1.0, if sat.sunlit { 0.84 } else { 0.46 }],
                        });
                    }
                }
                if !self.sat_markers_scratch.is_empty() {
                    queue.write_buffer(&self.sat_vb, 0, bytemuck::cast_slice(&self.sat_markers_scratch));
                    sat_draw_count = self.sat_markers_scratch.len() as u32;
                }
            }

            if scene.show_flights && !scene.live_flights.is_empty() && earth_cam_dist_m < 80_000_000.0 {
                let cap = scene
                    .live_flights
                    .len()
                    .min(budget.max_flights)
                    .min(MAX_GPU_FLIGHTS);
                let alt_boost_m = if earth_cam_dist_m > 14_000_000.0 {
                    28_000.0
                } else if earth_cam_dist_m > 7_200_000.0 {
                    4_500.0
                } else {
                    0.0 // exact true WGS84 GPS altitude when zoomed close into airspace!
                };
                let mut air_3d_count = 0usize;
                for (f_idx, fl) in scene.live_flights.iter().take(cap).enumerate() {
                    let rel_e = DVec3::from_array(fl.icrs_rel_earth_m);
                    let outward = rel_e.normalize_or_zero();
                    let fl_ssb = ep + rel_e + outward * alt_boost_m;
                    if outward.dot((scene.camera.position_ssb_m - fl_ssb).normalize_or_zero()) < -0.05 {
                        continue;
                    }
                    let rel_cam = fl_ssb - scene.camera.position_ssb_m;
                    let dist_cam_m = rel_cam.length();
                    let (virt_p, scale_f) = to_virtual_camera_relative(rel_cam);
                    let is_focused = scene.focused_flight_icao24 == Some(fl.icao24.as_str());
                    let rgb = if is_focused {
                        [1.0, 0.96, 0.42]
                    } else if fl.altitude_m > 9_000.0 {
                        [0.42, 0.94, 1.0]
                    } else if fl.altitude_m > 3_000.0 {
                        [0.98, 0.80, 0.34]
                    } else {
                        [0.54, 0.96, 0.58]
                    };

                    let hdg = DVec3::from_array(fl.heading_icrs).normalize_or_zero();
                    // Apply realistic climb/descent pitch and turn bank to 3D airliner orientation!
                    let right_base = hdg.cross(outward).normalize_or_zero();
                    let pitch = fl.pitch_rad as f64;
                    let bank = fl.bank_rad as f64;
                    let fwd_3d = (hdg * pitch.cos() + outward * pitch.sin()).normalize_or_zero();
                    let up_pitched = right_base.cross(fwd_3d).normalize_or_zero();
                    let up_3d = (up_pitched * bank.cos() + right_base * bank.sin()).normalize_or_zero();

                    let promote_3d = air_3d_count < max_3d_per_group
                        && (is_focused || dist_cam_m < earth_cam_dist_m * 0.88);
                    if promote_3d && fwd_3d.length_squared() > 0.25 && up_3d.length_squared() > 0.25 {
                        let phys_span_virt = (CraftClass::Airliner.nominal_wingspan_m() * scale_f) as f32;
                        let virt_d = virt_p.length().max(0.01);
                        let min_readable = if is_focused {
                            if dist_cam_m < 8_000.0 {
                                phys_span_virt // exact 1:1 36 m wingspan when flying right beside the jet!
                            } else {
                                (virt_d * 0.020).clamp(phys_span_virt, 220.0)
                            }
                        } else if dist_cam_m < 40_000.0 {
                            (virt_d * 0.016).max(phys_span_virt)
                        } else {
                            (virt_d * 0.0085).clamp(phys_span_virt, 95.0)
                        };
                        let scale_virt = phys_span_virt.max(min_readable);
                        self.craft_buckets_scratch[CraftClass::Airliner as usize].push(CraftInstance {
                            pos_scale: [virt_p.x, virt_p.y, virt_p.z, scale_virt],
                            forward_focus: [
                                fwd_3d.x as f32,
                                fwd_3d.y as f32,
                                fwd_3d.z as f32,
                                if is_focused { 1.0 } else { 0.0 },
                            ],
                            up_sunlit: [up_3d.x as f32, up_3d.y as f32, up_3d.z as f32, 1.0],
                            tint_phase: [rgb[0], rgb[1], rgb[2], ((f_idx % 251) as f32) / 251.0],
                        });
                        air_3d_count += 1;

                        // Luminous twin-engine ice-crystal contrail wakes trailing behind airborne jetliners!
                        if scene.show_craft_trails
                            && !fl.on_ground
                            && fl.ground_speed.m_s > 35.0
                            && self.line_verts_scratch.len() + 8 <= line_cap
                        {
                            let contrail_m = if dist_cam_m < 15_000.0 {
                                (fl.ground_speed.m_s * 4.5).clamp(240.0, 2_500.0)
                            } else {
                                (fl.ground_speed.m_s * 480.0).clamp(25_000.0, 190_000.0)
                            };
                            let c_col = if fl.altitude_m > 7_500.0 {
                                [0.92, 0.97, 1.0]
                            } else {
                                rgb
                            };
                            let ha = if is_focused { 0.92 } else { 0.46 };
                            let lateral_offsets: &[f64] = if dist_cam_m < 12_000.0 {
                                &[-6.0, 6.0] // Dual twin-turbofan exhaust trails right behind engines!
                            } else {
                                &[0.0]
                            };
                            for &lat_m in lateral_offsets {
                                let start_m = fl_ssb + right_base * lat_m - hdg * (if dist_cam_m < 12_000.0 { 4.5 } else { 0.0 });
                                let mid_m = start_m - hdg * (contrail_m * 0.42);
                                let end_m = start_m - hdg * contrail_m;
                                let p_start = to_virtual_camera_relative(start_m - scene.camera.position_ssb_m).0;
                                let p_mid = to_virtual_camera_relative(mid_m - scene.camera.position_ssb_m).0;
                                let p_end = to_virtual_camera_relative(end_m - scene.camera.position_ssb_m).0;
                                self.line_verts_scratch.push(LineVertex {
                                    position: p_start.to_array(),
                                    color: [c_col[0], c_col[1], c_col[2], ha],
                                });
                                self.line_verts_scratch.push(LineVertex {
                                    position: p_mid.to_array(),
                                    color: [c_col[0], c_col[1], c_col[2], ha * 0.50],
                                });
                                self.line_verts_scratch.push(LineVertex {
                                    position: p_mid.to_array(),
                                    color: [c_col[0], c_col[1], c_col[2], ha * 0.50],
                                });
                                self.line_verts_scratch.push(LineVertex {
                                    position: p_end.to_array(),
                                    color: [c_col[0], c_col[1], c_col[2], 0.0],
                                });
                            }
                        }
                    } else {
                        let size_px = if earth_cam_dist_m < 9_500_000.0 { 7.5 } else { 5.0 };
                        self.flight_markers_scratch.push(MarkerInstance {
                            pos_size: [virt_p.x, virt_p.y, virt_p.z, size_px],
                            color_kind: [rgb[0], rgb[1], rgb[2], 1.0],
                            heading_alpha: [
                                fl.heading_icrs[0] as f32,
                                fl.heading_icrs[1] as f32,
                                fl.heading_icrs[2] as f32,
                                0.88,
                            ],
                        });
                    }
                }
                if !self.flight_markers_scratch.is_empty() {
                    queue.write_buffer(
                        &self.flight_vb,
                        0,
                        bytemuck::cast_slice(&self.flight_markers_scratch),
                    );
                    flight_draw_count = self.flight_markers_scratch.len() as u32;
                }
            }
        }

        // Build 209 (#3 & #4): Render ALL 26 Active Multi-Country Deep-Space Missions & Voyagers 1 & 2!
        let mut mission_projections: Vec<ScreenProjection> = Vec::new();
        if live_sky_flag < 0.5 && scene.show_missions && !scene.live_missions.is_empty() && cam_dist_sol_pc < 0.02 {
            // Optional curved mission trajectories when orbits are toggled ON or a mission is focused
            if scene.show_orbits || scene.focused_mission_id.is_some() {
                for orbit in scene.mission_orbits {
                    let is_focused_orb = scene
                        .focused_mission_id
                        .is_some_and(|fid| {
                            scene
                                .live_missions
                                .iter()
                                .position(|m| m.id == fid)
                                .is_some_and(|idx| orbit.naif_id == -500 - (idx as i32))
                        });
                    if !scene.show_orbits && !is_focused_orb {
                        continue;
                    }
                    let mut col = orbit.color;
                    if is_focused_orb {
                        col[3] = (col[3] * 2.2).min(0.92);
                    }
                    for pair in orbit.points_ssb_m.windows(2) {
                        if self.line_verts_scratch.len() + 2 > line_cap {
                            break;
                        }
                        let p0 = to_virtual_camera_relative(
                            DVec3::from_array(pair[0]) - scene.camera.position_ssb_m,
                        )
                        .0;
                        let p1 = to_virtual_camera_relative(
                            DVec3::from_array(pair[1]) - scene.camera.position_ssb_m,
                        )
                        .0;
                        self.line_verts_scratch.push(LineVertex {
                            position: p0.to_array(),
                            color: col,
                        });
                        self.line_verts_scratch.push(LineVertex {
                            position: p1.to_array(),
                            color: col,
                        });
                    }
                }
            }

            for m in scene.live_missions {
                let m_ssb = DVec3::from_array(m.pos_ssb_m);
                let rel_cam = m_ssb - scene.camera.position_ssb_m;
                let dist_cam_m = rel_cam.length();
                if dist_cam_m <= 0.1 {
                    continue;
                }
                let is_focused = scene.focused_mission_id == Some(m.id.as_str());
                let (virt_p, scale_f) = to_virtual_camera_relative(rel_cam);
                let cls = CraftClass::from_mission_mesh(m.mesh_class);
                let agency_rgb: [f32; 3] = match m.agency.as_str() {
                    "ISRO" => [1.0, 0.62, 0.22],
                    "ESA" | "ESA/JAXA" => [0.36, 0.78, 1.0],
                    "JAXA" => [0.98, 0.42, 0.56],
                    "KARI" => [0.46, 0.90, 0.96],
                    "UAE/MBRSC" => [0.98, 0.84, 0.34],
                    "CNSA" => [1.0, 0.40, 0.32],
                    _ => [0.56, 0.96, 0.68],
                };
                // Promote to full 3D lit PBR spacecraft mesh up close (< 0.08 AU) or whenever focused!
                let promote_3d = is_focused || dist_cam_m < 0.08 * AU_METERS;
                if promote_3d {
                    let vel = DVec3::from_array(m.vel_ssb_m_s);
                    let to_sun = (sun_pos - m_ssb).normalize_or_zero();
                    let fwd = if m.mesh_class == brahmand_kernel::MissionMeshKind::SolarProbe {
                        to_sun // Heat shield faces the Sun!
                    } else if vel.length_squared() > 1.0 {
                        vel.normalize()
                    } else {
                        to_sun
                    };
                    let ref_up = if fwd.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
                    let up = (ref_up - fwd * ref_up.dot(fwd)).normalize_or_zero();
                    let phys_span_virt = (m.wingspan_m.max(2.5) * scale_f) as f32;
                    let virt_d = virt_p.length().max(0.01);
                    let scale_virt = if dist_cam_m < 25_000.0 {
                        phys_span_virt // Exact 1:1 physical meter scale right beside JWST / Voyager / Chandrayaan-2!
                    } else if is_focused {
                        (virt_d * 0.032).clamp(phys_span_virt, 480.0)
                    } else {
                        (virt_d * 0.012).clamp(phys_span_virt, 180.0)
                    };
                    self.craft_buckets_scratch[cls as usize].push(CraftInstance {
                        pos_scale: [virt_p.x, virt_p.y, virt_p.z, scale_virt],
                        forward_focus: [
                            fwd.x as f32,
                            fwd.y as f32,
                            fwd.z as f32,
                            if is_focused { 1.0 } else { 0.0 },
                        ],
                        up_sunlit: [up.x as f32, up.y as f32, up.z as f32, 1.0],
                        tint_phase: [
                            agency_rgb[0],
                            agency_rgb[1],
                            agency_rgb[2],
                            (m.mission_idx as f32) * 0.037,
                        ],
                    });
                }
                if (!promote_3d || dist_cam_m > 50_000.0)
                    && self.mission_markers_scratch.len() < MAX_GPU_MISSIONS
                {
                    self.mission_markers_scratch.push(MarkerInstance {
                        pos_size: [
                            virt_p.x,
                            virt_p.y,
                            virt_p.z,
                            if is_focused { 9.5 } else { 6.2 },
                        ],
                        color_kind: [agency_rgb[0], agency_rgb[1], agency_rgb[2], 0.0],
                        heading_alpha: [0.0, 0.0, 1.0, if is_focused { 0.98 } else { 0.88 }],
                    });
                }

                // Emit crisp non-vague HUD projection (`Name · Agency · Distance`) for visible/nearby/landmark missions!
                let is_landmark_probe = matches!(
                    m.id.as_str(),
                    "voyager-1"
                        | "voyager-2"
                        | "jwst"
                        | "aditya-l1"
                        | "new-horizons"
                        | "parker-solar-probe"
                        | "chandrayaan-2"
                        | "juno"
                        | "europa-clipper"
                );
                let near_parent = m.center_naif_id == scene.selected_body && dist_cam_m < 0.06 * AU_METERS;
                if (is_focused || near_parent || (is_landmark_probe && dist_cam_m > 5_000.0))
                    && let Some((sx, sy, _)) = scene.camera.project_ssb_to_screen(
                        m_ssb,
                        self.width as f32,
                        self.height as f32,
                    )
                {
                    let dist_tag = if m.helio_dist_au >= 2.0 {
                        format!("{:.1} AU · {:.1} lh", m.helio_dist_au, m.earth_light_hours)
                    } else if dist_cam_m < 1_000_000.0 {
                        format!("{:.1} km", dist_cam_m / 1_000.0)
                    } else {
                        format!("{:.2}M km", dist_cam_m / 1_000_000_000.0)
                    };
                    mission_projections.push(ScreenProjection {
                        naif_id: -500 - (m.mission_idx as i32),
                        name: format!("{} ({}) · {}", m.short_name, m.agency, dist_tag),
                        screen_x: sx,
                        screen_y: sy,
                        distance_m: dist_cam_m,
                        apparent_radius_px: if is_focused { 10.0 } else { 5.0 },
                        apparent_magnitude: -2.0,
                        accent_rgb: [
                            (agency_rgb[0] * 255.0) as u8,
                            (agency_rgb[1] * 255.0) as u8,
                            (agency_rgb[2] * 255.0) as u8,
                        ],
                    });
                }
            }
            if !self.mission_markers_scratch.is_empty() {
                queue.write_buffer(
                    &self.mission_marker_vb,
                    0,
                    bytemuck::cast_slice(&self.mission_markers_scratch),
                );
                mission_marker_draw_count = self.mission_markers_scratch.len() as u32;
            }
        }

        // Build 209 (#7): Prepare Volumetric 3D Milky Way Nebulae & Dark Molecular Dust Clouds!
        if live_sky_flag < 0.5 && scene.show_nebulae && !scene.nebulae.is_empty() {
            for (idx, neb) in scene.nebulae.iter().take(MAX_GPU_NEBULAE).enumerate() {
                let neb_pc = DVec3::from_array(neb.pos_icrs_pc());
                let rel_m = scene.camera.relative_meters_from_pc(neb.pos_icrs_pc());
                let dist_m = rel_m.length();
                let dist_pc = dist_m / PARSEC_METERS;
                if dist_pc <= 1e-6 {
                    continue;
                }
                let (virt_p, scale_f) = to_virtual_camera_relative(rel_m);
                let virt_d = virt_p.length().max(1.0);
                // Real physical angular size `(radius_pc / dist_pc)` with gentle minimum sky visibility
                // so M42 Orion, M16 Eagle Pillars, Carina, Horsehead & Coalsack look rich from Earth AND explode in 3D up close!
                let ang_rad = (neb.radius_pc / dist_pc).atan();
                let is_focused = scene.focused_nebula_id == Some(neb.id.as_str());
                let min_ang = if is_focused { 0.06 } else { 0.014 };
                let eff_ang = ang_rad.max(min_ang).min(1.15);
                let ext = ((eff_ang.tan() as f32) * virt_d).clamp(0.5, virt_d * 1.45);
                let _ = scale_f;
                self.nebula_scratch.push(NebulaInstance {
                    pos_extent: [virt_p.x, virt_p.y, virt_p.z, ext],
                    primary_kind: [
                        neb.primary_rgb[0],
                        neb.primary_rgb[1],
                        neb.primary_rgb[2],
                        neb.kind.shader_kind_f32(),
                    ],
                    secondary_seed: [
                        neb.secondary_rgb[0],
                        neb.secondary_rgb[1],
                        neb.secondary_rgb[2],
                        (idx as f32 + 1.0) * 1.37,
                    ],
                });
                if (is_focused || dist_pc < 450.0)
                    && let Some((sx, sy, _)) = scene.camera.project_pc_to_screen(
                        neb_pc,
                        self.width as f32,
                        self.height as f32,
                    )
                {
                    mission_projections.push(ScreenProjection {
                        naif_id: -600 - (idx as i32),
                        name: format!("{} · {:.0} ly", neb.name, dist_pc * LY_PER_PARSEC),
                        screen_x: sx,
                        screen_y: sy,
                        distance_m: dist_pc * PARSEC_METERS,
                        apparent_radius_px: 8.0,
                        apparent_magnitude: -1.0,
                        accent_rgb: [
                            (neb.primary_rgb[0].max(0.35) * 255.0) as u8,
                            (neb.primary_rgb[1].max(0.35) * 255.0) as u8,
                            (neb.primary_rgb[2].max(0.45) * 255.0) as u8,
                        ],
                    });
                }
            }
            if !self.nebula_scratch.is_empty() {
                queue.write_buffer(&self.nebula_vb, 0, bytemuck::cast_slice(&self.nebula_scratch));
            }
        }

        // Build 209 (#9 & #10): Prepare Real Identified Black Holes (Relativistic Accretion Disk,
        // Photon Ring, Gravitational Lensing & Jets) + Sgr A* Orbiting Nuclear S-Stars (`S2`, `S0-102`, `S4716`)!
        if live_sky_flag < 0.5 && scene.show_black_holes && !scene.black_holes.is_empty() {
            for (idx, bh) in scene.black_holes.iter().take(MAX_GPU_BLACK_HOLES).enumerate() {
                let is_focused = scene.focused_black_hole_id == Some(bh.id.as_str());
                // Only render nearby Milky Way / focused black holes inside SolarSystem/Interstellar mode
                if !is_focused && !bh.is_milky_way_or_local() {
                    continue;
                }
                let bh_pc = DVec3::from_array(bh.pos_icrs_pc());
                let rel_m = scene.camera.relative_meters_from_pc(bh.pos_icrs_pc());
                let dist_m = rel_m.length();
                let dist_pc = dist_m / PARSEC_METERS;
                if dist_m <= 10.0 {
                    continue;
                }
                let (virt_p, scale_f) = to_virtual_camera_relative(rel_m);
                let virt_d = virt_p.length().max(0.05);
                // True physical accretion disk outer radius (`~24 * R_s`), boosted cleanly to dramatic
                // visible scale when inspecting a black hole so the horizon, photon ring & warped disk shine!
                let phys_disk_m = bh.schwarzschild_radius_m().max(30_000.0) * 24.0;
                let phys_disk_virt = (phys_disk_m * scale_f) as f32;
                let visual_r = if is_focused {
                    (virt_d * 0.28).max(phys_disk_virt)
                } else if dist_m < phys_disk_m * 150.0 {
                    (virt_d * 0.22).max(phys_disk_virt)
                } else {
                    (virt_d * 0.012).max(phys_disk_virt)
                };
                // Deterministic 3D spin axis tilted by real inclination!
                let incl = bh.disk_inclination_deg.to_radians() as f32;
                let phi = (idx as f32) * 1.13 + 0.4;
                let axis = Vec3::new(incl.sin() * phi.cos(), incl.sin() * phi.sin(), incl.cos()).normalize();
                self.bh_scratch.push(BlackHoleInstance {
                    pos_radius: [virt_p.x, virt_p.y, virt_p.z, visual_r],
                    axis_jet: [
                        axis.x,
                        axis.y,
                        axis.z,
                        if bh.has_relativistic_jet { 1.0 } else { 0.0 },
                    ],
                    params: [
                        bh.kerr_spin as f32,
                        incl,
                        if is_focused { 1.38 } else { 1.05 },
                        (idx as f32) * 0.71,
                    ],
                });

                // When flying close to Sagittarius A*, draw the real GRAVITY-measured orbiting S-stars (`S2`, `S0-102`, `S4716`)!
                if bh.id == "sgr-a-star" && dist_pc < 0.25 {
                    for (si, sstar) in scene.sgr_a_s_stars.iter().enumerate() {
                        let a_m = sstar.semi_major_au * AU_METERS;
                        let e = sstar.eccentricity;
                        let inc = sstar.inclination_deg.to_radians();
                        let om = (si as f64) * 1.45;
                        let segs = 64usize;
                        let mut prev_v: Option<Vec3> = None;
                        for k in 0..=segs {
                            let ea = (k as f64 / segs as f64) * std::f64::consts::TAU;
                            let x_orb = a_m * (ea.cos() - e);
                            let y_orb = a_m * (1.0 - e * e).sqrt() * ea.sin();
                            let p_rel = DVec3::new(
                                x_orb * om.cos() - y_orb * inc.cos() * om.sin(),
                                x_orb * om.sin() + y_orb * inc.cos() * om.cos(),
                                y_orb * inc.sin(),
                            );
                            let vp = to_virtual_camera_relative(rel_m + p_rel).0;
                            if let Some(pv) = prev_v
                                && self.line_verts_scratch.len() + 2 <= line_cap
                            {
                                self.line_verts_scratch.push(LineVertex {
                                    position: pv.to_array(),
                                    color: [0.62, 0.86, 1.0, 0.62],
                                });
                                self.line_verts_scratch.push(LineVertex {
                                    position: vp.to_array(),
                                    color: [0.62, 0.86, 1.0, 0.62],
                                });
                            }
                            prev_v = Some(vp);
                        }
                        // Live animated B-type orbiting S-star beacon along its Keplerian ellipse!
                        let phase_ea = (scene.elapsed_time_s as f64 * 0.28 / sstar.period_yr.max(4.0)
                            + (si as f64) * 1.7)
                            .rem_euclid(std::f64::consts::TAU);
                        let sx_orb = a_m * (phase_ea.cos() - e);
                        let sy_orb = a_m * (1.0 - e * e).sqrt() * phase_ea.sin();
                        let s_rel = DVec3::new(
                            sx_orb * om.cos() - sy_orb * inc.cos() * om.sin(),
                            sx_orb * om.sin() + sy_orb * inc.cos() * om.cos(),
                            sy_orb * inc.sin(),
                        );
                        let star_world_rel = rel_m + s_rel;
                        let vp_star = to_virtual_camera_relative(star_world_rel).0;
                        if self.mission_markers_scratch.len() < MAX_GPU_MISSIONS {
                            let srgb = blackbody_rgb_from_teff(sstar.teff_k);
                            self.mission_markers_scratch.push(MarkerInstance {
                                pos_size: [vp_star.x, vp_star.y, vp_star.z, 8.5],
                                color_kind: [srgb[0], srgb[1], srgb[2], 0.0],
                                heading_alpha: [0.0, 0.0, 1.0, 0.98],
                            });
                            mission_marker_draw_count = self.mission_markers_scratch.len() as u32;
                            queue.write_buffer(
                                &self.mission_marker_vb,
                                0,
                                bytemuck::cast_slice(&self.mission_markers_scratch),
                            );
                        }
                        let star_pc = bh_pc + s_rel / PARSEC_METERS;
                        if let Some((sx, sy, _)) = scene.camera.project_pc_to_screen(
                            star_pc,
                            self.width as f32,
                            self.height as f32,
                        ) {
                            mission_projections.push(ScreenProjection {
                                naif_id: -780 - (si as i32),
                                name: format!(
                                    "{} ({}) · P={:.1}yr · {:.0} km/s",
                                    sstar.name, sstar.spectral_type, sstar.period_yr, sstar.pericenter_speed_km_s
                                ),
                                screen_x: sx,
                                screen_y: sy,
                                distance_m: star_world_rel.length(),
                                apparent_radius_px: 5.0,
                                apparent_magnitude: -2.0,
                                accent_rgb: [148, 212, 255],
                            });
                        }
                    }
                }

                if (is_focused || bh.id == "sgr-a-star")
                    && let Some((sx, sy, _)) = scene.camera.project_pc_to_screen(
                        bh_pc,
                        self.width as f32,
                        self.height as f32,
                    )
                {
                    let d_txt = if dist_pc > 1_000_000.0 {
                        format!("{:.1} Mly", dist_pc * LY_PER_PARSEC / 1_000_000.0)
                    } else if dist_pc > 0.01 {
                        format!("{:.0} ly", dist_pc * LY_PER_PARSEC)
                    } else {
                        format!("{:.1} AU", dist_m / AU_METERS)
                    };
                    mission_projections.push(ScreenProjection {
                        naif_id: -700 - (idx as i32),
                        name: format!("{} · {} · {}", bh.short_name, bh.category, d_txt),
                        screen_x: sx,
                        screen_y: sy,
                        distance_m: dist_m,
                        apparent_radius_px: if is_focused && dist_pc < 1.0 { 16.0 } else { 6.5 },
                        apparent_magnitude: -5.0,
                        accent_rgb: [255, 196, 92],
                    });
                }
            }
            if !self.bh_scratch.is_empty() {
                queue.write_buffer(&self.bh_vb, 0, bytemuck::cast_slice(&self.bh_scratch));
            }
        }

        // Pack all 11 3D PBR craft class buckets contiguously into one GPU instance buffer!
        self.craft_packed_scratch.clear();
        for cls in 0..CraftClass::COUNT {
            let start = self.craft_packed_scratch.len() as u32;
            let remaining = MAX_GPU_3D_CRAFT.saturating_sub(self.craft_packed_scratch.len());
            let take_n = self.craft_buckets_scratch[cls].len().min(remaining);
            self.craft_packed_scratch
                .extend_from_slice(&self.craft_buckets_scratch[cls][..take_n]);
            craft_ranges[cls] = (start, take_n as u32);
        }
        if !self.craft_packed_scratch.is_empty() {
            queue.write_buffer(
                &self.craft_inst_vb,
                0,
                bytemuck::cast_slice(&self.craft_packed_scratch),
            );
        }
        let sat_3d_total: usize = craft_ranges[0..5].iter().map(|(_, c)| *c as usize).sum();
        let air_3d_total: usize = craft_ranges[5].1 as usize;

        if !self.line_verts_scratch.is_empty() {
            queue.write_buffer(&self.line_vb, 0, bytemuck::cast_slice(&self.line_verts_scratch));
        }

        // Prepare per-body uniforms & evaluate CDLOD spherical quadtree patches on focused planet!
        let mut draw_order: Vec<(i32, f64)> = Vec::with_capacity(scene.bodies.len() + 1);
        let mut projections = Vec::with_capacity(scene.bodies.len() + 1);
        let mut active_patch_draws: Vec<(i32, u32)> = Vec::new();
        let mut selected_qt_patches = 0usize;
        let mut deepest_qt_zoom = 0u8;
        let mut draw_resolved_star = false;

        // If camera is in interstellar space (`> 206 AU` from Sol), skip Solar System spheres
        // (Sol shines as a real 3D star in `star_vb`) and elevate any `< 0.05 ly` identified star!
        if in_interstellar {
            if let Some(rs) = scene.nearby_resolved_star {
                let rel_pc = DVec3::from_array(rs.pos_pc) - cam_pos_pc;
                let rel_m = rel_pc * PARSEC_METERS;
                let dist_m = rel_m.length();
                if dist_m > 1.0 && dist_m < 0.05 * 9.460_730_472_580_8e15 {
                    self.ensure_body_slot(device, RESOLVED_STAR_SLOT_ID);
                    let (virt_center, scale_factor) = to_virtual_camera_relative(rel_m);
                    let r_star = rs.radius_m.max(100_000_000.0);
                    let r_virt = ((r_star * scale_factor) as f32).max(virt_center.length() * 0.008);
                    let model = Mat4::from_translation(virt_center) * Mat4::from_scale(Vec3::splat(r_virt));
                    let su = BodyUniforms {
                        model: model.to_cols_array_2d(),
                        rot_icrs: Mat4::IDENTITY.to_cols_array_2d(),
                        sun_dir_kind: [0.0, 0.0, 1.0, 3.0],
                        atmo_color_strength: [rs.rgb[0], rs.rgb[1], rs.rgb[2], 0.0],
                        eclipse_moon: [0.0; 4],
                        extra_params: [0.00465, 0.0, 0.0, 1.0],
                        zoom_params: [((dist_m - r_star).max(0.0) / r_star) as f32, 1.0, 0.0, 0.0],
                    };
                    if let Some(slot) = self.body_slots.get(&RESOLVED_STAR_SLOT_ID) {
                        queue.write_buffer(&slot.uniform_buf, 0, bytemuck::bytes_of(&su));
                        draw_order.push((RESOLVED_STAR_SLOT_ID, dist_m));
                        draw_resolved_star = true;
                    }
                    if let Some((sx, sy, _)) = scene.camera.project_pc_to_screen(
                        DVec3::from_array(rs.pos_pc),
                        self.width as f32,
                        self.height as f32,
                    ) {
                        projections.push(ScreenProjection {
                            naif_id: -400,
                            name: rs.name.clone(),
                            screen_x: sx,
                            screen_y: sy,
                            distance_m: dist_m,
                            apparent_radius_px: 12.0,
                            apparent_magnitude: -20.0,
                            accent_rgb: [
                                (rs.rgb[0] * 255.0) as u8,
                                (rs.rgb[1] * 255.0) as u8,
                                (rs.rgb[2] * 255.0) as u8,
                            ],
                        });
                    }
                }
            }
        } else {
        for b in scene.bodies {
            if live_sky_flag > 0.5 && b.naif_id == NAIF_EARTH {
                continue;
            }
            let b_ssb = grid_to_dvec3(&b.ssb_grid_position);
            let rel_m = b_ssb - scene.camera.position_ssb_m;
            let dist_m = rel_m.length();
            if dist_m <= 1.0 {
                continue;
            }
            // Skip tiny distant planetary moons (`401..=998`) when camera is > 0.5 AU away unless selected
            let is_outer_moon = is_planetary_moon(b.naif_id) && b.naif_id != NAIF_MOON;
            if is_outer_moon && b.naif_id != scene.selected_body && dist_m > 0.5 * AU_METERS {
                continue;
            }

            self.ensure_body_slot(device, b.naif_id);

            let (virt_center, scale_factor) = to_virtual_camera_relative(rel_m);
            let r_eq = b.radii_m[0].max(1_000.0);
            let r_eq2 = b.radii_m[1].max(r_eq);
            let r_pol = b.radii_m[2].max(r_eq * 0.5);
            let c_over_a = (r_pol / r_eq) as f32;
            let alt_norm = ((dist_m - r_eq).max(0.0) / r_eq) as f32;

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

            let mut eclipse_moon = [0.0f32; 4];
            let mut sun_ang_rad = 0.00465_f32;
            if b.naif_id == NAIF_EARTH
                && let (Some(ep), Some(mp)) = (earth_pos, moon_pos)
            {
                let m_rel_icrs = mp - ep;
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

            let has_clouds = if b.naif_id == NAIF_EARTH && self.textures.earth_clouds.is_real_asset {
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
                zoom_params: [
                    alt_norm,
                    1.0,
                    if b.naif_id == NAIF_SUN { cm_lon_rad } else { 0.0 },
                    0.0,
                ],
            };

            if let Some(slot) = self.body_slots.get(&b.naif_id) {
                queue.write_buffer(&slot.uniform_buf, 0, bytemuck::bytes_of(&u));
                draw_order.push((b.naif_id, dist_m));
            }

            // Pillar A: Run Spherical Quadtree CDLOD patch selection & non-blocking tile streaming when zoomed close!
            let primary_layer = TileLayerKind::primary_for_body(b.naif_id);
            if b.naif_id == scene.selected_body
                && live_sky_flag < 0.5
                && alt_norm < 3.4
                && primary_layer != TileLayerKind::ProceduralPlanetDetail
            {
                let cam_bf = mat3_dvec_rowmajor(&b.icrf_to_body_fixed, scene.camera.position_ssb_m - b_ssb);
                let fwd_bf = mat3_dvec_rowmajor(&b.icrf_to_body_fixed, scene.camera.forward_icrs).normalize_or_zero();
                let patches = self.quadtree.select_patches(
                    b.naif_id,
                    primary_layer,
                    r_eq,
                    cam_bf.to_array(),
                    fwd_bf.to_array(),
                    scene.camera.fov_y_rad,
                    self.height as f64,
                    scene.performance_tier,
                );
                selected_qt_patches = patches.len();
                deepest_qt_zoom = patches.iter().map(|p| p.key.z).max().unwrap_or(0);
                if let Some(cache) = scene.tile_cache.as_deref_mut() {
                    cache.poll_completed();
                    // Non-blocking off-thread decoded tile uploads capped strictly to <= 2 tiles/frame (< 0.4 ms)!
                    if !scene.sync_tile_uploads {
                        self.tile_atlas.upload_ready_budget(queue, 2);
                    }
                    let r_virt = (r_eq * scale_factor) as f32;
                    let frame_patch_cap = MAX_GPU_PATCHES.min(128);
                    // Priority-replace worker queue with THIS frame's visible center-first tiles:
                    // queue ALL imagery tiles FIRST (eliminating corner holes!), then Earth Terrarium DEM!
                    let mut desired_keys = Vec::with_capacity(patches.len().min(frame_patch_cap) * 2);
                    for p in patches.iter().take(frame_patch_cap) {
                        desired_keys.push(p.key);
                    }
                    if b.naif_id == NAIF_EARTH {
                        for p in patches.iter().take(frame_patch_cap) {
                            let dz = p.key.z.min(15);
                            let shift = p.key.z.saturating_sub(dz);
                            desired_keys.push(TileKey {
                                body_naif_id: NAIF_EARTH,
                                layer: TileLayerKind::EarthElevationTerrarium,
                                z: dz,
                                x: p.key.x >> shift,
                                y: p.key.y >> shift,
                            });
                        }
                    }
                    cache.set_frame_requests(&desired_keys);

                    for p in patches.iter().take(frame_patch_cap) {
                        let dem_key = if b.naif_id == NAIF_EARTH {
                            let dz = p.key.z.min(15);
                            let shift = p.key.z.saturating_sub(dz);
                            Some(TileKey {
                                body_naif_id: NAIF_EARTH,
                                layer: TileLayerKind::EarthElevationTerrarium,
                                z: dz,
                                x: p.key.x >> shift,
                                y: p.key.y >> shift,
                            })
                        } else {
                            None
                        };

                        // Resolve imagery tile strictly non-blocking in interactive mode, falling back
                        // seamlessly to the sharpest already-uploaded GPU ancestor layer (zero hitches!)
                        let img_resolved = if let Some(res) = cache.resolve_with_fallback(p.key) {
                            let layer_opt = if scene.sync_tile_uploads {
                                self.tile_atlas
                                    .get_or_upload(queue, res.resolved_key, &res.bytes)
                            } else {
                                self.tile_atlas
                                    .lookup_or_queue_decode(res.resolved_key, &res.bytes)
                            };
                            if let Some(layer) = layer_opt {
                                Some((layer, res.uv_rect))
                            } else {
                                resolve_resident_ancestor(&mut self.tile_atlas, p.key)
                            }
                        } else {
                            resolve_resident_ancestor(&mut self.tile_atlas, p.key)
                        };

                        if let Some((img_layer, img_uv)) = img_resolved {
                            let (dem_layer, dem_uv, has_dem) = if let Some(dk) = dem_key {
                                let dem_res = if let Some(res_dem) = cache.resolve_with_fallback(dk) {
                                    let dl_opt = if scene.sync_tile_uploads {
                                        self.tile_atlas.get_or_upload(
                                            queue,
                                            res_dem.resolved_key,
                                            &res_dem.bytes,
                                        )
                                    } else {
                                        self.tile_atlas.lookup_or_queue_decode(
                                            res_dem.resolved_key,
                                            &res_dem.bytes,
                                        )
                                    };
                                    if let Some(dl) = dl_opt {
                                        Some((dl, res_dem.uv_rect))
                                    } else {
                                        resolve_resident_ancestor(&mut self.tile_atlas, dk)
                                    }
                                } else {
                                    resolve_resident_ancestor(&mut self.tile_atlas, dk)
                                };
                                if let Some((dl, duv)) = dem_res {
                                    (dl as f32, duv, 1.0_f32)
                                } else {
                                    (0.0_f32, [0.0, 0.0, 1.0, 1.0], 0.0_f32)
                                }
                            } else {
                                (0.0_f32, [0.0, 0.0, 1.0, 1.0], 0.0_f32)
                            };

                            let slot_idx = active_patch_draws.len();
                            if slot_idx < MAX_GPU_PATCHES {
                                let pu = PatchUniforms {
                                    lat_lon_rad: [
                                        p.lat_min_deg.to_radians() as f32,
                                        p.lat_max_deg.to_radians() as f32,
                                        p.lon_min_deg.to_radians() as f32,
                                        p.lon_max_deg.to_radians() as f32,
                                    ],
                                    imagery_uv: img_uv,
                                    dem_uv,
                                    atlas_params: [
                                        img_layer as f32,
                                        dem_layer,
                                        has_dem,
                                        (3.0 / r_eq) as f32, // crisp 3D mountain/valley relief scaling
                                    ],
                                    body_center_virt: [
                                        virt_center.x,
                                        virt_center.y,
                                        virt_center.z,
                                        r_virt,
                                    ],
                                    patch_flags: [
                                        if primary_layer.is_web_mercator() { 1.0 } else { 0.0 },
                                        0.0004,
                                        1.0,
                                        p.cdlod_morph,
                                    ],
                                };
                                let offset = (slot_idx * PATCH_UNIFORM_STRIDE) as u64;
                                queue.write_buffer(
                                    &self.patch_uniform_buf,
                                    offset,
                                    bytemuck::bytes_of(&pu),
                                );
                                active_patch_draws.push((b.naif_id, offset as u32));
                            }
                        }
                    }
                }
            }

            // Screen-space reticle projection (declutter outer moons unless near parent or focused!)
            let show_moon_label = if is_outer_moon {
                let parent_id = moon_parent_barycenter_id(b.naif_id);
                let sel_parent = moon_parent_barycenter_id(scene.selected_body);
                b.naif_id == scene.selected_body
                    || parent_id == Some(scene.selected_body)
                    || (parent_id.is_some() && parent_id == sel_parent)
                    || dist_m < 0.05 * AU_METERS
            } else {
                true
            };
            let dir_b = rel_m / dist_m;
            let occluded = !show_moon_label
                || scene.bodies.iter().any(|other| {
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
        } // end if !in_interstellar

        draw_order.sort_by(|a, b| b.1.total_cmp(&a.1));
        projections.extend(mission_projections);

        let mut draw_calls = 0usize;
        let mut stars_drawn = 0usize;
        let mut asteroids_drawn = 0usize;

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
                        load: wgpu::LoadOp::Clear(0.0),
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
            draw_calls += 1;

            // 1b. Batched GPU-Instanced Gaia DR3 Starfield (capped cleanly by PerformanceTier!)
            let capped_stars = self.star_count.min(budget.max_stars as u32);
            if scene.show_gaia_stars
                && capped_stars > 0
                && let Some(vb) = &self.star_vb
            {
                pass.set_pipeline(&self.star_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.draw(0..6, 0..capped_stars);
                stars_drawn = capped_stars as usize;
                draw_calls += 1;
            }

            // 1c. Build 209 (#7): Volumetric 3D Star-Forming Nebulae & Dark Molecular Dust Clouds!
            if !self.nebula_scratch.is_empty() {
                pass.set_pipeline(&self.nebula_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, self.nebula_vb.slice(..));
                pass.draw(0..6, 0..(self.nebula_scratch.len() as u32));
                draw_calls += 1;
            }

            // 1d. Build 209 (#9): Real Identified Black Holes (Relativistic Accretion Disk, Photon Ring & Jets!)
            if !self.bh_scratch.is_empty() {
                pass.set_pipeline(&self.bh_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, self.bh_vb.slice(..));
                pass.draw(0..6, 0..(self.bh_scratch.len() as u32));
                draw_calls += 1;
            }

            // 2. Real DE440 orbital polylines, mission paths, glowing wakes/contrails & 3D velocity arrows
            if !self.line_verts_scratch.is_empty() {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, self.line_vb.slice(..));
                pass.draw(0..(self.line_verts_scratch.len() as u32), 0..1);
                draw_calls += 1;
            }

            // 2b. Batched GPU-Instanced JPL SBDB Asteroid Belt (capped cleanly by PerformanceTier!)
            let capped_ast = self.asteroid_count.min(budget.max_asteroids as u32);
            if asteroid_vis > 0.001
                && capped_ast > 0
                && let Some(vb) = &self.asteroid_vb
            {
                pass.set_pipeline(&self.asteroid_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.draw(0..6, 0..capped_ast);
                asteroids_drawn = capped_ast as usize;
                draw_calls += 1;
            }

            // 3. All 1:1 Physically-Based Oblate Planets, Moons & Hyper-Realistic Sun
            pass.set_pipeline(&self.planet_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_vertex_buffer(0, self.sphere_vb.slice(..));
            pass.set_index_buffer(self.sphere_ib.slice(..), wgpu::IndexFormat::Uint32);
            for &(naif_id, _) in &draw_order {
                if let Some(slot) = self.body_slots.get(&naif_id) {
                    pass.set_bind_group(1, &slot.bind_group, &[]);
                    pass.draw_indexed(0..self.sphere_index_count, 0, 0..1);
                    draw_calls += 1;
                }
            }

            // 3b. Pillar A: Streamed Spherical Quadtree CDLOD Patches + 3D Terrarium DEM Relief!
            if !active_patch_draws.is_empty() {
                pass.set_pipeline(&self.patch_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, self.patch_vb.slice(..));
                pass.set_index_buffer(self.patch_ib.slice(..), wgpu::IndexFormat::Uint32);
                for &(body_id, dyn_off) in &active_patch_draws {
                    if let Some(slot) = self.body_slots.get(&body_id) {
                        pass.set_bind_group(1, &slot.bind_group, &[]);
                        pass.set_bind_group(2, &self.patch_bind_group, &[dyn_off]);
                        pass.draw_indexed(0..self.patch_index_count, 0, 0..1);
                        draw_calls += 1;
                    }
                }
            }

            // 3c. Volumetric Corona (Sun inside Solar System, or elevated nearby star in Free Flight!)
            if live_sky_flag < 0.5 {
                if draw_resolved_star
                    && let Some(rs_slot) = self.body_slots.get(&RESOLVED_STAR_SLOT_ID)
                {
                    pass.set_pipeline(&self.corona_pipeline);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.set_bind_group(1, &rs_slot.bind_group, &[]);
                    pass.draw(0..6, 0..1);
                    draw_calls += 1;
                } else if !in_interstellar
                    && let Some(sun_slot) = self.body_slots.get(&NAIF_SUN)
                {
                    pass.set_pipeline(&self.corona_pipeline);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.set_bind_group(1, &sun_slot.bind_group, &[]);
                    pass.draw(0..6, 0..1);
                    draw_calls += 1;

                    if budget.shader_lod >= 1.0
                        && self.prominence_index_count > 0
                        && let (Some(pvb), Some(pib)) = (&self.prominence_vb, &self.prominence_ib)
                    {
                        pass.set_pipeline(&self.prominence_pipeline);
                        pass.set_bind_group(0, &self.frame_bind_group, &[]);
                        pass.set_bind_group(1, &sun_slot.bind_group, &[]);
                        pass.set_vertex_buffer(0, pvb.slice(..));
                        pass.set_index_buffer(pib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..self.prominence_index_count, 0, 0..1);
                        draw_calls += 1;
                    }
                }
            }

            // 4. Saturn Translucent Cassini Rings + Uranus 97.77° Sideways Icy Rings!
            if !in_interstellar
                && let Some(sat_slot) = self.body_slots.get(&NAIF_SATURN_BARYCENTER)
            {
                pass.set_pipeline(&self.ring_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &sat_slot.bind_group, &[]);
                pass.set_vertex_buffer(0, self.ring_vb.slice(..));
                pass.set_index_buffer(self.ring_ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.ring_index_count, 0, 0..1);
                draw_calls += 1;
            }
            if !in_interstellar
                && let Some(ura_slot) = self.body_slots.get(&NAIF_URANUS_BARYCENTER)
            {
                pass.set_pipeline(&self.ring_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &ura_slot.bind_group, &[]);
                pass.set_vertex_buffer(0, self.uranus_ring_vb.slice(..));
                pass.set_index_buffer(self.uranus_ring_ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.uranus_ring_index_count, 0, 0..1);
                draw_calls += 1;
            }

            // 5a. Multi-Part Lit PBR 3D Spacecraft & Commercial Airliners (6 GPU-instanced classes!)
            if !self.craft_packed_scratch.is_empty() {
                pass.set_pipeline(&self.craft_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(1, self.craft_inst_vb.slice(..));
                for (cls, &(start, count)) in craft_ranges.iter().enumerate() {
                    if count > 0 {
                        let (vb, ib, idx_count) = &self.craft_meshes[cls];
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..*idx_count, 0, start..(start + count));
                        draw_calls += 1;
                    }
                }
            }

            // 5b. Distant Background Satellite Glints, Deep-Space Mission Markers & Far Aircraft Chevrons
            if sat_draw_count > 0 || flight_draw_count > 0 || mission_marker_draw_count > 0 {
                pass.set_pipeline(&self.marker_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                if sat_draw_count > 0 {
                    pass.set_vertex_buffer(0, self.sat_vb.slice(..));
                    pass.draw(0..6, 0..sat_draw_count);
                    draw_calls += 1;
                }
                if flight_draw_count > 0 {
                    pass.set_vertex_buffer(0, self.flight_vb.slice(..));
                    pass.draw(0..6, 0..flight_draw_count);
                    draw_calls += 1;
                }
                if mission_marker_draw_count > 0 {
                    pass.set_vertex_buffer(0, self.mission_marker_vb.slice(..));
                    pass.draw(0..6, 0..mission_marker_draw_count);
                    draw_calls += 1;
                }
            }
        }

        RenderStats {
            bodies_drawn: draw_order.len(),
            orbit_vertices: self.line_verts_scratch.len(),
            stars_drawn,
            asteroids_drawn,
            satellites_drawn: sat_3d_total + (sat_draw_count as usize),
            flights_drawn: air_3d_total + (flight_draw_count as usize),
            cosmic_points_drawn: 0,
            real_textures_loaded: self.textures.loaded_real_count,
            draw_calls_total: draw_calls,
            active_quadtree_patches: selected_qt_patches,
            deepest_quadtree_zoom: deepest_qt_zoom,
            tile_atlas_used_slots: self.tile_atlas.used_slots(),
            projections,
        }
    }

    /// Encode Milky Way Galaxy (`10^21 m`) & Extragalactic Cosmic Web (`10^26 m`) passes with
    /// batched 1-draw-call GPU instancing + 3D Galactic/CMB velocity vectors!
    fn encode_cosmic_scale_pass(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        scene: &RenderSceneInput<'_>,
        view_proj: Mat4,
        max_points: u32,
    ) -> RenderStats {
        let mut projections = Vec::new();
        let mut line_verts: Vec<LineVertex> = Vec::new();
        let cm = cosmic_motion_telemetry();

        let project_cosmic =
            |world_pt: [f64; 3], cam_pt: [f32; 3], scale: f32| -> Option<(f32, f32, f64)> {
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

        // Build 3D Galactic / M31 / CMB Dipole motion vectors directly in cosmic space!
        if scene.show_velocity_vectors {
            match scene.cosmic_mode {
                CosmicSceneMode::MilkyWayGalaxy { cam_pos_kpc } => {
                    let origin = Vec3::new(-cam_pos_kpc[0], -cam_pos_kpc[1], -cam_pos_kpc[2]) * 1_000.0;
                    let g_dir = Vec3::new(
                        cm.galactic_orbit_dir_icrs[0] as f32,
                        cm.galactic_orbit_dir_icrs[1] as f32,
                        cm.galactic_orbit_dir_icrs[2] as f32,
                    );
                    let cmb_dir = Vec3::new(
                        cm.cmb_dipole_dir_icrs[0] as f32,
                        cm.cmb_dipole_dir_icrs[1] as f32,
                        cm.cmb_dipole_dir_icrs[2] as f32,
                    );
                    push_3d_arrow(&mut line_verts, self.line_capacity, origin, g_dir, 4_200.0, [0.38, 0.80, 1.0, 0.95]);
                    push_3d_arrow(&mut line_verts, self.line_capacity, origin, cmb_dir, 5_600.0, [0.98, 0.76, 0.18, 0.92]);
                }
                CosmicSceneMode::ExtragalacticCosmos { cam_pos_mpc } => {
                    let origin = Vec3::new(-cam_pos_mpc[0], -cam_pos_mpc[1], -cam_pos_mpc[2]) * 150.0;
                    let cmb_dir = Vec3::new(
                        cm.cmb_dipole_dir_icrs[0] as f32,
                        cm.cmb_dipole_dir_icrs[1] as f32,
                        cm.cmb_dipole_dir_icrs[2] as f32,
                    );
                    let m31_dir = Vec3::new(
                        cm.m31_dir_icrs[0] as f32,
                        cm.m31_dir_icrs[1] as f32,
                        cm.m31_dir_icrs[2] as f32,
                    );
                    push_3d_arrow(&mut line_verts, self.line_capacity, origin, cmb_dir, 8_200.0, [0.98, 0.76, 0.18, 0.96]);
                    push_3d_arrow(&mut line_verts, self.line_capacity, origin, m31_dir, 4_400.0, [0.50, 0.90, 0.44, 0.92]);
                }
                _ => {}
            }
            if !line_verts.is_empty() {
                queue.write_buffer(&self.line_vb, 0, bytemuck::cast_slice(&line_verts));
            }
        }

        // Build 209 (#5, #7, #9, #10): Populate volumetric Milky Way nebulae for cosmic pass!
        // Note: Relativistic black hole accretion disk billboards (`bh_pipeline`) render strictly
        // at true close-up inspection scale (never as unphysical kpc/Mpc-wide cartoon circles!).
        // In Galaxy & Extragalactic views, Sgr A* shines naturally via the golden Nuclear Star
        // Cluster core and extragalactic SMBH hosts shine via crisp labeled galactic nodes!
        self.nebula_scratch.clear();
        self.bh_scratch.clear();
        if let CosmicSceneMode::MilkyWayGalaxy { cam_pos_kpc } = scene.cosmic_mode
            && scene.show_nebulae
        {
            for (idx, neb) in scene.nebulae.iter().take(MAX_GPU_NEBULAE).enumerate() {
                let p = neb.pos_icrs_kpc();
                let rel = Vec3::new(
                    (p[0] as f32 - cam_pos_kpc[0]) * 1_000.0,
                    (p[1] as f32 - cam_pos_kpc[1]) * 1_000.0,
                    (p[2] as f32 - cam_pos_kpc[2]) * 1_000.0,
                );
                let ext = ((neb.radius_pc as f32) * 14.0).clamp(180.0, 1_450.0);
                self.nebula_scratch.push(NebulaInstance {
                    pos_extent: [rel.x, rel.y, rel.z, ext],
                    primary_kind: [
                        neb.primary_rgb[0],
                        neb.primary_rgb[1],
                        neb.primary_rgb[2],
                        neb.kind.shader_kind_f32(),
                    ],
                    secondary_seed: [
                        neb.secondary_rgb[0],
                        neb.secondary_rgb[1],
                        neb.secondary_rgb[2],
                        (idx as f32 + 1.0) * 1.37,
                    ],
                });
            }
            if !self.nebula_scratch.is_empty() {
                queue.write_buffer(
                    &self.nebula_vb,
                    0,
                    bytemuck::cast_slice(&self.nebula_scratch),
                );
            }
        }

        let mut cosmic_points_drawn = 0usize;
        let mut draw_calls = 0usize;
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
                    // Pass 9A: Crisp 3D Physically Structured Barred-Spiral Milky Way Disk & Blazing Galactic Center!
                    pass.set_pipeline(&self.mw_disk_pipeline);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.draw(0..6, 0..5);
                    draw_calls += 1;

                    let count = self.galaxy_count.min(max_points);
                    if count > 0
                        && let Some(vb) = &self.galaxy_vb
                    {
                        pass.set_pipeline(&self.cosmic_pipeline);
                        pass.set_bind_group(0, &self.frame_bind_group, &[]);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.draw(0..6, 0..count);
                        cosmic_points_drawn = count as usize;
                        draw_calls += 1;
                    }
                    if !self.nebula_scratch.is_empty() {
                        pass.set_pipeline(&self.nebula_pipeline);
                        pass.set_bind_group(0, &self.frame_bind_group, &[]);
                        pass.set_vertex_buffer(0, self.nebula_vb.slice(..));
                        pass.draw(0..6, 0..(self.nebula_scratch.len() as u32));
                        draw_calls += 1;
                    }
                    if !self.bh_scratch.is_empty() {
                        pass.set_pipeline(&self.bh_pipeline);
                        pass.set_bind_group(0, &self.frame_bind_group, &[]);
                        pass.set_vertex_buffer(0, self.bh_vb.slice(..));
                        pass.draw(0..6, 0..(self.bh_scratch.len() as u32));
                        draw_calls += 1;
                    }
                    let sgr_a = galactic_vec_to_icrs([SUN_GALACTOCENTRIC_R0_KPC, 0.0, -SUN_GALACTIC_Z0_KPC]);
                    let perseus = galactic_vec_to_icrs([-2.2, 5.2, 0.0]);
                    let scutum = galactic_vec_to_icrs([5.0, -3.5, 0.0]);
                    let sag_car = galactic_vec_to_icrs([2.8, 4.4, 0.0]);
                    let apex_pt = [
                        cm.galactic_orbit_dir_icrs[0] * 4.4,
                        cm.galactic_orbit_dir_icrs[1] * 4.4,
                        cm.galactic_orbit_dir_icrs[2] * 4.4,
                    ];
                    let landmarks: &[(&str, [f64; 3], [u8; 3])] = &[
                        ("Sagittarius A* · Milky Way Galactic Center · 4.30M Msun · 26,673 ly", sgr_a, [255, 220, 128]),
                        ("Solar System · Orion Spur · 8.18 kpc · 828,000 km/h", [0.0, 0.0, 0.0], [127, 217, 107]),
                        ("Perseus Spiral Arm · Outer Major Arm", perseus, [140, 200, 255]),
                        ("Scutum-Centaurus Arm · Inner Major Arm", scutum, [155, 195, 255]),
                        ("Sagittarius-Carina Arm · Star-Forming Arm", sag_car, [245, 150, 210]),
                        ("Solar Apex -> Cygnus · 828,000 km/h (514,495 mph)", apex_pt, [96, 185, 255]),
                    ];
                    for (idx, &(lbl, pt, rgb)) in landmarks.iter().enumerate() {
                        if let Some((sx, sy, dkpc)) = project_cosmic(pt, cam_pos_kpc, 1_000.0) {
                            projections.push(ScreenProjection {
                                naif_id: -100 - idx as i32,
                                name: format!("{lbl} ({dkpc:.1} kpc)"),
                                screen_x: sx,
                                screen_y: sy,
                                distance_m: dkpc * 3.085_677_58e19,
                                apparent_radius_px: 4.0,
                                apparent_magnitude: -2.0,
                                accent_rgb: rgb,
                            });
                        }
                    }
                    // Also label iconic Milky Way nebulae & local black holes cleanly in Galaxy view!
                    if scene.show_nebulae {
                        for (idx, neb) in scene.nebulae.iter().enumerate() {
                            if matches!(neb.id.as_str(), "orion-m42" | "eagle-m16" | "carina-ngc3372" | "tarantula-ngc2070")
                                && let Some((sx, sy, dkpc)) = project_cosmic(neb.pos_icrs_kpc(), cam_pos_kpc, 1_000.0)
                            {
                                projections.push(ScreenProjection {
                                    naif_id: -600 - idx as i32,
                                    name: format!("{} · {:.0} ly", neb.name, neb.distance_ly()),
                                    screen_x: sx,
                                    screen_y: sy,
                                    distance_m: dkpc * 3.085_677_58e19,
                                    apparent_radius_px: 4.0,
                                    apparent_magnitude: -1.0,
                                    accent_rgb: [255, 130, 175],
                                });
                            }
                        }
                    }
                    if scene.show_black_holes {
                        for (idx, bh) in scene.black_holes.iter().enumerate() {
                            if matches!(bh.id.as_str(), "cygnus-x1" | "gaia-bh1" | "gaia-bh3")
                                && let Some((sx, sy, dkpc)) = project_cosmic(bh.pos_icrs_kpc(), cam_pos_kpc, 1_000.0)
                            {
                                projections.push(ScreenProjection {
                                    naif_id: -700 - idx as i32,
                                    name: format!("{} · Black Hole · {:.0} ly", bh.short_name, bh.distance_ly()),
                                    screen_x: sx,
                                    screen_y: sy,
                                    distance_m: dkpc * 3.085_677_58e19,
                                    apparent_radius_px: 4.0,
                                    apparent_magnitude: -1.5,
                                    accent_rgb: [255, 188, 92],
                                });
                            }
                        }
                    }
                }
                CosmicSceneMode::ExtragalacticCosmos { cam_pos_mpc } => {
                    let count = self.cosmos_count.min(max_points);
                    if count > 0
                        && let Some(vb) = &self.cosmos_vb
                    {
                        pass.set_pipeline(&self.cosmic_pipeline);
                        pass.set_bind_group(0, &self.frame_bind_group, &[]);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.draw(0..6, 0..count);
                        cosmic_points_drawn = count as usize;
                        draw_calls += 1;
                    }
                    if !self.bh_scratch.is_empty() {
                        pass.set_pipeline(&self.bh_pipeline);
                        pass.set_bind_group(0, &self.frame_bind_group, &[]);
                        pass.set_vertex_buffer(0, self.bh_vb.slice(..));
                        pass.draw(0..6, 0..(self.bh_scratch.len() as u32));
                        draw_calls += 1;
                    }
                    if let Some((sx, sy, dmpc)) = project_cosmic([0.0, 0.0, 0.0], cam_pos_mpc, 150.0) {
                        projections.push(ScreenProjection {
                            naif_id: -200,
                            name: format!("Milky Way · Local Group · {:.1} Mly", dmpc * LY_PER_PARSEC),
                            screen_x: sx,
                            screen_y: sy,
                            distance_m: dmpc * 3.085_677_58e22,
                            apparent_radius_px: 4.5,
                            apparent_magnitude: -3.0,
                            accent_rgb: [127, 217, 107],
                        });
                    }
                    for (idx, lm) in EXTRAGALACTIC_LANDMARKS.iter().enumerate() {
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
                            projections.push(ScreenProjection {
                                naif_id: -201 - idx as i32,
                                name: format!(
                                    "{} · {:.1} Mly (z={:.4})",
                                    lm.name,
                                    lm.distance_mpc * LY_PER_PARSEC,
                                    lm.redshift_z
                                ),
                                screen_x: sx,
                                screen_y: sy,
                                distance_m: lm.distance_mpc * 3.085_677_58e22,
                                apparent_radius_px: 3.5,
                                apparent_magnitude: -1.5,
                                accent_rgb: [120, 216, 255],
                            });
                        }
                    }
                    // Label major extragalactic black holes (`M87*`, `Centaurus A*`, `TON 618`) cleanly!
                    if scene.show_black_holes {
                        for (idx, bh) in scene.black_holes.iter().enumerate() {
                            if matches!(bh.id.as_str(), "m87-star" | "centaurus-a-star" | "ton-618" | "holmberg-15a-star")
                                && let Some((sx, sy, _)) = project_cosmic(bh.pos_icrs_mpc(), cam_pos_mpc, 150.0)
                            {
                                projections.push(ScreenProjection {
                                    naif_id: -700 - idx as i32,
                                    name: format!("{} · SMBH · {:.0} Mly", bh.short_name, bh.distance_ly() / 1_000_000.0),
                                    screen_x: sx,
                                    screen_y: sy,
                                    distance_m: bh.dist_pc * PARSEC_METERS,
                                    apparent_radius_px: 4.5,
                                    apparent_magnitude: -2.0,
                                    accent_rgb: [255, 192, 96],
                                });
                            }
                        }
                    }
                    // Surface additional nearest named OpenNGC / Cosmicflows galaxies when zoomed into filaments!
                    if let Some(named_cat) = scene.named_extragalactic {
                        let mut added = 0usize;
                        for (gi, rec) in named_cat.records.iter().enumerate().skip(1) {
                            if !rec.is_landmark && rec.group_members < 15 {
                                continue;
                            }
                            if let Some((sx, sy, dmpc)) = project_cosmic(rec.pos_icrs_mpc, cam_pos_mpc, 150.0)
                                && dmpc < 120.0
                            {
                                projections.push(ScreenProjection {
                                    naif_id: -2000 - (gi as i32),
                                    name: format!("{} · {:.1} Mly", rec.display_name, rec.distance_mly()),
                                    screen_x: sx,
                                    screen_y: sy,
                                    distance_m: rec.distance_mpc * 3.085_677_58e22,
                                    apparent_radius_px: 3.0,
                                    apparent_magnitude: 0.0,
                                    accent_rgb: [176, 214, 245],
                                });
                                added += 1;
                                if added >= 28 {
                                    break;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }

            if !line_verts.is_empty() {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, self.line_vb.slice(..));
                pass.draw(0..(line_verts.len() as u32), 0..1);
                draw_calls += 1;
            }
        }

        RenderStats {
            bodies_drawn: 0,
            orbit_vertices: line_verts.len(),
            stars_drawn: 0,
            asteroids_drawn: 0,
            satellites_drawn: 0,
            flights_drawn: 0,
            cosmic_points_drawn,
            real_textures_loaded: self.textures.loaded_real_count,
            draw_calls_total: draw_calls,
            active_quadtree_patches: 0,
            deepest_quadtree_zoom: 0,
            tile_atlas_used_slots: self.tile_atlas.used_slots(),
            projections,
        }
    }

    /// Pillar D: Live 3D Multi-Planet Exoplanet Solar System Pass (any of the `4,877` NASA host systems!).
    #[allow(clippy::too_many_arguments)]
    fn encode_exoplanet_system_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        sys: &ExoplanetSystemRenderView,
        scene: &RenderSceneInput<'_>,
        aspect: f32,
    ) -> RenderStats {
        let budget = scene.performance_tier.budget();
        let max_orbit_au = sys
            .planets
            .iter()
            .map(|p| p.semi_major_axis_au)
            .fold(0.06_f64, f64::max)
            .max(sys.hz_outer_au * 1.1);
        let focus_center_au = sys
            .focused_planet_idx
            .and_then(|i| sys.planets.get(i))
            .map(|p| DVec3::from_array(p.pos_au))
            .unwrap_or(DVec3::ZERO);

        let cam_dist_au = sys.cam_distance_au.max(0.002);
        let (sp, cp) = sys.cam_pitch_rad.sin_cos();
        let (sy, cy) = sys.cam_yaw_rad.sin_cos();
        let offset_dir = DVec3::new(cp * cy, cp * sy, sp).normalize();
        let cam_pos_au = focus_center_au + offset_dir * cam_dist_au;
        let fwd = (-offset_dir).normalize();
        let right = fwd.cross(DVec3::Z).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();

        let view = Mat4::look_to_rh(Vec3::ZERO, fwd.as_vec3(), up.as_vec3());
        let fov_y = 45.0_f64.to_radians();
        let proj = {
            let f = 1.0_f32 / (0.5 * fov_y as f32).tan();
            Mat4::from_cols_array(&[
                f / aspect.max(0.1), 0.0, 0.0, 0.0,
                0.0, f, 0.0, 0.0,
                0.0, 0.0, 0.0, -1.0,
                0.0, 0.0, 1.0, 0.0,
            ])
        };
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let unit_scale = (2_200.0 / cam_dist_au.max(0.002)) as f32;

        // Upload host star Planckian blackbody color + boiling convection (ZERO fabricated starspots —
        // real measured active regions come strictly from NOAA SWPC for the Sun!)
        let star_rgb = blackbody_rgb_from_teff(sys.st_teff_k);
        let solar_u = SolarUniforms {
            params: [0.0, scene.solar_time_days, budget.shader_lod, sys.st_teff_k as f32],
            star_tint_corona: [star_rgb[0], star_rgb[1], star_rgb[2], 1.15],
            regions: [[0.0; 4]; 16],
        };
        queue.write_buffer(&self.solar_uniform_buf, 0, bytemuck::bytes_of(&solar_u));

        let to_star = (-cam_pos_au).normalize_or_zero();
        let frame_u = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            cam_forward: [fwd.x as f32, fwd.y as f32, fwd.z as f32, (0.5 * fov_y).tan() as f32],
            cam_right: [right.x as f32, right.y as f32, right.z as f32, aspect],
            cam_up: [up.x as f32, up.y as f32, up.z as f32, 0.0],
            zenith_sun: [0.0, 0.0, 1.0, -1.0],
            sun_dir_time: [to_star.x as f32, to_star.y as f32, to_star.z as f32, scene.elapsed_time_s],
            viewport_px: [
                self.width as f32,
                self.height as f32,
                1.0 / (self.width.max(1) as f32),
                1.0 / (self.height.max(1) as f32),
            ],
            cam_rel_sun_au: [0.0; 4],
            cam_pos_pc_fade: [
                sys.host_pos_pc[0] as f32,
                sys.host_pos_pc[1] as f32,
                sys.host_pos_pc[2] as f32,
                if scene.show_milky_way_diffuse { 0.85 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u));

        // Build Keplerian orbital ellipses + Emerald Kopparapu Habitable Zone rings + 3D velocity arrows!
        let mut line_verts: Vec<LineVertex> = Vec::with_capacity(8_192);
        let au_to_virt = |pt_au: [f64; 3]| -> Vec3 {
            Vec3::new(
                (pt_au[0] - cam_pos_au.x) as f32 * unit_scale,
                (pt_au[1] - cam_pos_au.y) as f32 * unit_scale,
                (pt_au[2] - cam_pos_au.z) as f32 * unit_scale,
            )
        };

        // Concentric Kopparapu (2013) Habitable Zone emerald boundary rings
        for &(hz_r, alpha) in &[
            (sys.hz_inner_au, 0.55_f32),
            (0.5 * (sys.hz_inner_au + sys.hz_outer_au), 0.28_f32),
            (sys.hz_outer_au, 0.55_f32),
        ] {
            if hz_r > 1e-4 && hz_r < max_orbit_au * 3.0 {
                let segs = 96usize;
                for s in 0..segs {
                    let a0 = (s as f64 / segs as f64) * std::f64::consts::TAU;
                    let a1 = ((s + 1) as f64 / segs as f64) * std::f64::consts::TAU;
                    let p0 = au_to_virt([hz_r * a0.cos(), hz_r * a0.sin(), 0.0]);
                    let p1 = au_to_virt([hz_r * a1.cos(), hz_r * a1.sin(), 0.0]);
                    if line_verts.len() + 2 <= self.line_capacity {
                        let col = [0.35, 0.90, 0.45, alpha];
                        line_verts.push(LineVertex { position: p0.to_array(), color: col });
                        line_verts.push(LineVertex { position: p1.to_array(), color: col });
                    }
                }
            }
        }

        // Planet Keplerian orbits + velocity vectors
        for (idx, p) in sys.planets.iter().enumerate() {
            let col = if p.in_habitable_zone {
                [0.50, 0.92, 0.44, 0.72]
            } else if p.eq_temp_k > 650.0 {
                [0.98, 0.52, 0.24, 0.58]
            } else {
                [0.55, 0.78, 0.98, 0.55]
            };
            for seg in p.orbit_points_au.windows(2) {
                if line_verts.len() + 2 <= self.line_capacity {
                    line_verts.push(LineVertex { position: au_to_virt(seg[0]).to_array(), color: col });
                    line_verts.push(LineVertex { position: au_to_virt(seg[1]).to_array(), color: col });
                }
            }
            if scene.show_velocity_vectors {
                let v = DVec3::from_array(p.vel_m_s);
                let vdir = v.normalize_or_zero().as_vec3();
                let pos_v = au_to_virt(p.pos_au);
                let arrow_len = (max_orbit_au as f32 * unit_scale * 0.14).clamp(40.0, 280.0);
                let acol = if Some(idx) == sys.focused_planet_idx {
                    [0.98, 0.80, 0.25, 0.96]
                } else {
                    [col[0], col[1], col[2], 0.85]
                };
                push_3d_arrow(&mut line_verts, self.line_capacity, pos_v, vdir, arrow_len, acol);
            }
        }
        if !line_verts.is_empty() {
            queue.write_buffer(&self.line_vb, 0, bytemuck::cast_slice(&line_verts));
        }

        // Prepare Host Star slot (NAIF_SUN slot) + Exoplanet slots (`10_000 + idx`)
        self.ensure_body_slot(device, NAIF_SUN);
        let star_r_au = (sys.st_rad_solar * 695_700_000.0) / AU_METERS;
        // True physical radius at close zoom; smooth legible visual minimum at wide system overview
        let star_r_virt = ((star_r_au as f32) * unit_scale).max(cam_dist_au as f32 * unit_scale * 0.045);
        let star_center = au_to_virt([0.0, 0.0, 0.0]);
        let star_model = Mat4::from_translation(star_center) * Mat4::from_scale(Vec3::splat(star_r_virt));
        let star_u = BodyUniforms {
            model: star_model.to_cols_array_2d(),
            rot_icrs: Mat4::IDENTITY.to_cols_array_2d(),
            sun_dir_kind: [0.0, 0.0, 1.0, 3.0],
            atmo_color_strength: [star_rgb[0], star_rgb[1], star_rgb[2], 0.0],
            eclipse_moon: [0.0; 4],
            extra_params: [0.00465, 0.0, 0.0, 1.0],
            zoom_params: [2.0, 1.0, 0.0, 0.0],
        };
        if let Some(slot) = self.body_slots.get(&NAIF_SUN) {
            queue.write_buffer(&slot.uniform_buf, 0, bytemuck::bytes_of(&star_u));
        }

        let mut projections = Vec::with_capacity(sys.planets.len() + 1);
        let mut draw_planets: Vec<(i32, f32)> = Vec::with_capacity(sys.planets.len());

        let vp_w = self.width as f32;
        let vp_h = self.height as f32;
        let project_pt = |virt_p: Vec3| -> Option<(f32, f32)> {
            let clip = view_proj * Vec4::new(virt_p.x, virt_p.y, virt_p.z, 1.0);
            if clip.w <= 0.0 {
                return None;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.x.abs() > 1.05 || ndc.y.abs() > 1.05 {
                return None;
            }
            Some((
                (ndc.x * 0.5 + 0.5) * vp_w,
                (0.5 - ndc.y * 0.5) * vp_h,
            ))
        };

        if let Some((sx, sy)) = project_pt(star_center) {
            projections.push(ScreenProjection {
                naif_id: -300,
                name: format!("★ {} ({}, {:.0} K · {:.1} ly)", sys.hostname, sys.spectral_type, sys.st_teff_k, sys.distance_ly),
                screen_x: sx,
                screen_y: sy,
                distance_m: cam_pos_au.length() * AU_METERS,
                apparent_radius_px: 2.0,
                apparent_magnitude: -5.0,
                accent_rgb: [
                    (star_rgb[0] * 255.0) as u8,
                    (star_rgb[1] * 255.0) as u8,
                    (star_rgb[2] * 255.0) as u8,
                ],
            });
        }

        for (idx, p) in sys.planets.iter().enumerate() {
            let slot_id = 10_000 + idx as i32;
            self.ensure_body_slot(device, slot_id);
            let p_virt = au_to_virt(p.pos_au);
            let dist_v = p_virt.length().max(1.0);
            let true_r_au = (p.radius_earth * 6_378_137.0) / AU_METERS;
            let visual_min = (max_orbit_au as f32 * unit_scale * 0.018) * (p.radius_earth.sqrt() as f32).clamp(0.7, 2.6);
            let p_r_virt = ((true_r_au as f32) * unit_scale).max(visual_min);
            let spin_mat = Mat4::from_rotation_z(scene.elapsed_time_s * 0.12 + idx as f32);
            let model = Mat4::from_translation(p_virt) * spin_mat * Mat4::from_scale(Vec3::splat(p_r_virt));
            let to_host = (star_center - p_virt).normalize_or_zero();
            let atmo_col = if p.in_habitable_zone {
                [0.24, 0.62, 1.0]
            } else if p.eq_temp_k > 850.0 {
                [1.0, 0.42, 0.14]
            } else {
                [0.58, 0.78, 0.96]
            };
            let pu = BodyUniforms {
                model: model.to_cols_array_2d(),
                rot_icrs: spin_mat.to_cols_array_2d(),
                sun_dir_kind: [to_host.x, to_host.y, to_host.z, 5.0],
                atmo_color_strength: [atmo_col[0], atmo_col[1], atmo_col[2], 0.75],
                eclipse_moon: [
                    p.eq_temp_k as f32,
                    p.radius_earth as f32,
                    (idx as f32) * 1.7 + 0.5,
                    if p.in_habitable_zone { 1.0 } else { 0.0 },
                ],
                extra_params: [0.00465, 0.0, 0.0, 1.0],
                zoom_params: [((dist_v - p_r_virt).max(0.0) / p_r_virt.max(1.0)), 1.0, 0.0, 0.0],
            };
            if let Some(slot) = self.body_slots.get(&slot_id) {
                queue.write_buffer(&slot.uniform_buf, 0, bytemuck::bytes_of(&pu));
                draw_planets.push((slot_id, dist_v));
            }
            if let Some((sx, sy)) = project_pt(p_virt) {
                let sp = SpeedTelemetry::from_m_s(DVec3::from_array(p.vel_m_s).length());
                let hz_tag = if p.in_habitable_zone { " [HZ]" } else { "" };
                projections.push(ScreenProjection {
                    naif_id: -301 - idx as i32,
                    name: format!(
                        "{}{} · {:.2} R⊕ · {}",
                        p.name,
                        hz_tag,
                        p.radius_earth,
                        sp.format_dual_kmh_mph()
                    ),
                    screen_x: sx,
                    screen_y: sy,
                    distance_m: p.semi_major_axis_au * AU_METERS,
                    apparent_radius_px: 3.0,
                    apparent_magnitude: 0.0,
                    accent_rgb: if p.in_habitable_zone {
                        [127, 217, 107]
                    } else if p.eq_temp_k > 650.0 {
                        [251, 146, 60]
                    } else {
                        [125, 211, 252]
                    },
                });
            }
        }
        draw_planets.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut draw_calls = 0usize;
        let mut stars_drawn = 0usize;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("brahmand_exoplanet_system_pass"),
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
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 1. Milky Way Sky + Gaia DR3 Starfield
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.draw(0..3, 0..1);
            draw_calls += 1;

            let capped_stars = self.star_count.min(budget.max_stars as u32);
            if capped_stars > 0
                && let Some(vb) = &self.star_vb
            {
                pass.set_pipeline(&self.star_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.draw(0..6, 0..capped_stars);
                stars_drawn = capped_stars as usize;
                draw_calls += 1;
            }

            // 2. Keplerian Orbits + Emerald Habitable Zone + 3D Velocity Vectors
            if !line_verts.is_empty() {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, self.line_vb.slice(..));
                pass.draw(0..(line_verts.len() as u32), 0..1);
                draw_calls += 1;
            }

            // 3. Host Star + All Confirmed Planets
            pass.set_pipeline(&self.planet_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_vertex_buffer(0, self.sphere_vb.slice(..));
            pass.set_index_buffer(self.sphere_ib.slice(..), wgpu::IndexFormat::Uint32);
            if let Some(slot) = self.body_slots.get(&NAIF_SUN) {
                pass.set_bind_group(1, &slot.bind_group, &[]);
                pass.draw_indexed(0..self.sphere_index_count, 0, 0..1);
                draw_calls += 1;
            }
            for &(pid, _) in &draw_planets {
                if let Some(slot) = self.body_slots.get(&pid) {
                    pass.set_bind_group(1, &slot.bind_group, &[]);
                    pass.draw_indexed(0..self.sphere_index_count, 0, 0..1);
                    draw_calls += 1;
                }
            }

            // 4. Host Star Volumetric Corona
            if let Some(sun_slot) = self.body_slots.get(&NAIF_SUN) {
                pass.set_pipeline(&self.corona_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &sun_slot.bind_group, &[]);
                pass.draw(0..6, 0..1);
                draw_calls += 1;
            }
        }

        RenderStats {
            bodies_drawn: draw_planets.len() + 1,
            orbit_vertices: line_verts.len(),
            stars_drawn,
            asteroids_drawn: 0,
            satellites_drawn: 0,
            flights_drawn: 0,
            cosmic_points_drawn: 0,
            real_textures_loaded: self.textures.loaded_real_count,
            draw_calls_total: draw_calls,
            active_quadtree_patches: 0,
            deepest_quadtree_zoom: 0,
            tile_atlas_used_slots: self.tile_atlas.used_slots(),
            projections,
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
        let albedo_view = if naif_id == RESOLVED_STAR_SLOT_ID {
            &self.textures.albedo_for(NAIF_SUN).view
        } else {
            &self.textures.albedo_for(naif_id).view
        };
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

/// Append a crisp 3D shaft + 4-fin arrowhead vector into `line_verts` for velocity visualization.
fn push_3d_arrow(
    out: &mut Vec<LineVertex>,
    capacity: usize,
    origin: Vec3,
    dir: Vec3,
    length: f32,
    color: [f32; 4],
) {
    if out.len() + 10 > capacity || length <= 1e-4 {
        return;
    }
    let d = dir.normalize_or_zero();
    if d.length_squared() < 0.5 {
        return;
    }
    let tip = origin + d * length;
    out.push(LineVertex { position: origin.to_array(), color });
    out.push(LineVertex { position: tip.to_array(), color });

    let up_ref = if d.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let u = d.cross(up_ref).normalize_or_zero();
    let v = d.cross(u).normalize_or_zero();
    let head_back = tip - d * (length * 0.18);
    let head_w = length * 0.065;
    for fin in [u, -u, v, -v] {
        let p = head_back + fin * head_w;
        out.push(LineVertex { position: tip.to_array(), color });
        out.push(LineVertex { position: p.to_array(), color });
    }
}

/// Depth-preserving logarithmic camera-relative compression (`1 m -> 120 AU`) preserving exact
/// 1:1 physical angular diameter AND exact Reverse-Z depth ordering with zero float32 jitter!
fn to_virtual_camera_relative(rel_m: DVec3) -> (Vec3, f64) {
    let d = rel_m.length();
    if d <= 1.0 {
        return (Vec3::ZERO, 1.0 / 1_000.0);
    }
    const LINEAR_MAX_M: f64 = 50_000_000.0;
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

/// Walk up quadtree ancestors to find the sharpest already-uploaded GPU atlas layer (zero decode hitches!).
fn resolve_resident_ancestor(atlas: &mut TileAtlasGpu, key: TileKey) -> Option<(u32, [f32; 4])> {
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
        if let Some(layer) = atlas.lookup_resident(parent) {
            return Some((layer, [u0, v0, u0 + scale, v0 + scale]));
        }
        cur = parent;
    }
    None
}

fn transpose_mat4(m: &[[f64; 3]; 3]) -> Mat4 {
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

fn body_optical_profile(naif_id: i32) -> (f32, [f32; 3], f32) {
    match naif_id {
        NAIF_SUN | RESOLVED_STAR_SLOT_ID => (3.0, [1.0, 0.82, 0.45], 0.0),
        NAIF_EARTH => (1.0, [0.24, 0.56, 1.0], 0.92),
        NAIF_VENUS_BARYCENTER => (2.0, [0.95, 0.78, 0.46], 0.78),
        NAIF_MARS_BARYCENTER => (0.0, [0.88, 0.46, 0.28], 0.36),
        NAIF_JUPITER_BARYCENTER => (2.0, [0.86, 0.76, 0.62], 0.24),
        NAIF_SATURN_BARYCENTER => (4.0, [0.90, 0.82, 0.62], 0.28),
        NAIF_TITAN => (0.0, [0.94, 0.66, 0.26], 0.88),
        NAIF_URANUS_BARYCENTER => (2.0, [0.52, 0.86, 0.92], 0.45),
        NAIF_NEPTUNE_BARYCENTER => (2.0, [0.24, 0.48, 0.98], 0.52),
        NAIF_TRITON => (0.0, [0.76, 0.84, 0.96], 0.22),
        _ => (0.0, [0.0, 0.0, 0.0], 0.0),
    }
}

fn body_hud_rgb(naif_id: i32) -> [u8; 3] {
    match naif_id {
        NAIF_SUN => [255, 224, 140],
        NAIF_MERCURY_BARYCENTER => [186, 194, 204],
        NAIF_VENUS_BARYCENTER => [236, 206, 148],
        NAIF_EARTH => [127, 217, 107],
        NAIF_MOON => [206, 212, 220],
        NAIF_MARS_BARYCENTER => [232, 128, 92],
        NAIF_JUPITER_BARYCENTER => [226, 190, 146],
        NAIF_SATURN_BARYCENTER => [238, 216, 162],
        NAIF_TITAN => [245, 186, 98],
        NAIF_URANUS_BARYCENTER => [146, 224, 232],
        NAIF_NEPTUNE_BARYCENTER => [114, 164, 248],
        NAIF_TRITON => [196, 212, 242],
        NAIF_PLUTO_BARYCENTER => [206, 186, 174],
        401..=498 => [222, 176, 152],
        501..=598 => [238, 216, 164],
        601..=605 | 607..=698 => [228, 218, 186],
        701..=798 => [174, 228, 236],
        802..=898 => [164, 196, 244],
        901..=998 => [196, 186, 180],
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
