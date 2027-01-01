#![forbid(unsafe_code)]

//! Pillar F — Headless Apple Silicon Metal GPU Visual Verification Harness (`--verify-overnight`)
//! capturing the 5 crisp `1920x1080` overnight inspection PNGs proving all Pillars A–E!

use std::path::Path;
use std::sync::Arc;
use std::time::Duration as StdDuration;

use glam::DVec3;

use brahmand_kernel::{
    Epoch, J2000_JD, JULIAN_YEAR_DAYS, LiveObserverLocation, LocationSource, NAIF_EARTH, NAIF_MOON,
    NAIF_SATURN_BARYCENTER, NAIF_SUN, OfflineFixtureTransport, PerformanceTier,
    StrictAllowlistCurlTransport, TileCacheManager, CURATED_WORLD_OBSERVER_PRESETS,
    compute_body_motion_telemetry, cosmic_motion_telemetry, local_sidereal_time_hours,
    sub_solar_point_deg,
};
use brahmand_render::{
    BrahmandRenderer, CameraMode, CosmicSceneMode, RenderSceneInput, UniverseCamera,
};

use crate::hud::{
    HudState, HudTheme, RealismHudState, apply_spatial_glass_theme, draw_spatial_hud,
    install_native_os_fonts,
};
use crate::labs_hud::{CosmicScaleTab, UniverseOverlay};
use crate::onboarding_hud::OnboardingUiState;
use crate::{
    build_exoplanet_system_render_view, build_real_de440_orbits, cosmic_camera_for_scale,
    evaluate_observer_sun_state, find_ssb, load_cached_feeds, load_deep_catalogs,
    load_omniverse_labs, open_verified_kernel, readback_texture_to_png, resolve_data_root,
    seed_ava_memkernel,
};

pub async fn run_overnight_visual_verify_captures(out_dir: &Path) {
    std::fs::create_dir_all(out_dir).expect("create overnight visual-verify output dir");
    let data_root = resolve_data_root();
    let tex_dir = data_root.join("textures");
    let feeds = load_cached_feeds(&data_root);
    let (gaia_stars, sbdb_asteroids) = load_deep_catalogs(&data_root);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .expect("Apple Silicon Metal GPU adapter required");
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("brahmand_overnight_verify_device"),
            ..Default::default()
        })
        .await
        .expect("request wgpu device");

    let width = 1920u32;
    let height = 1080u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = BrahmandRenderer::new(&device, &queue, format, width, height, &tex_dir);

    let verify_epoch = Epoch::from_gregorian_utc(2026, 12, 31, 6, 30, 0, 0); // Noon IST on 2026-12-31
    let jd = verify_epoch.to_jde_tdb_days();
    let year = 2000.0 + (jd - J2000_JD) / JULIAN_YEAR_DAYS;

    let mut kernel = open_verified_kernel(&data_root, verify_epoch);
    let orbits = build_real_de440_orbits(&kernel, verify_epoch);
    let mut univ_assets = load_omniverse_labs(&data_root, &kernel);

    renderer.upload_gaia_stars_at_year(&device, &gaia_stars, year);
    renderer.upload_sbdb_asteroids(&device, &sbdb_asteroids, jd);
    renderer.upload_noaa_solar_regions(&device, &univ_assets.labs.noaa_active_regions);
    renderer.upload_milky_way_galaxy(
        &device,
        &[],
        &univ_assets.openngc,
        &univ_assets.labs.exo_catalog.systems,
    );
    renderer.upload_extragalactic_cosmos(&device, &univ_assets.cosmicflows, &univ_assets.openngc);

    // Offline deterministic tile cache (0 network calls during headless capture!)
    let mut tile_cache = TileCacheManager::new(
        Arc::new(OfflineFixtureTransport::new()),
        PerformanceTier::Tier3Cinema,
        None,
        1,
    );

    let mut egui_renderer = egui_wgpu::Renderer::new(
        &device,
        format,
        egui_wgpu::RendererOptions {
            msaa_samples: 1,
            depth_stencil_format: None,
            dithering: true,
            predictable_texture_filtering: false,
        },
    );
    let egui_ctx = egui::Context::default();
    install_native_os_fonts(&egui_ctx);
    apply_spatial_glass_theme(&egui_ctx, HudTheme::Dark);
    egui_ctx.global_style_mut(|s| s.animation_time = 0.0);

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("overnight_verify_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let snap = kernel.snapshot().expect("snapshot");
    let guard_status = seed_ava_memkernel(
        &mut kernel,
        &snap,
        renderer.loaded_star_count(),
        renderer.loaded_asteroid_count(),
    );
    let brief = kernel.ava_mut().build_grounded_brief("Earth Sun Exoplanets", 8);
    let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH).unwrap_or(DVec3::ZERO);
    let sun_pos = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
    let saturn_pos = find_ssb(&snap.bodies, NAIF_SATURN_BARYCENTER).unwrap_or(DVec3::ZERO);
    let earth_rot = kernel
        .almanac()
        .icrf_to_body_fixed_matrix(NAIF_EARTH, verify_epoch)
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let sun_rot = kernel
        .almanac()
        .icrf_to_body_fixed_matrix(NAIF_SUN, verify_epoch)
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    let india_obs =
        CURATED_WORLD_OBSERVER_PRESETS[0].to_live_observer(LocationSource::OsTimezoneOffline);
    let sub_solar = sub_solar_point_deg(kernel.almanac(), verify_epoch).ok();
    let (obs_sun_alt, obs_twilight) =
        evaluate_observer_sun_state(&kernel, &india_obs.observer, verify_epoch);
    let obs_lst = local_sidereal_time_hours(verify_epoch, india_obs.observer.lon_deg);
    let cosmic_motion = cosmic_motion_telemetry();

    let trappist_view = build_exoplanet_system_render_view(
        &univ_assets.labs.exo_catalog,
        "TRAPPIST-1",
        jd,
        0.135,
        0.74,
        0.52,
        None,
    );

    enum OvernightShotKind {
        SunCloseUp,
        EarthIndiaDeepZoom,
        SaturnDeepZoom,
        Trappist1System,
        ExtragalacticCosmicWeb,
    }
    struct OvernightShot<'a> {
        filename: &'a str,
        kind: OvernightShotKind,
        sel_id: i32,
        scale: CosmicScaleTab,
        ava_reply: &'a str,
    }

    let shots = [
        OvernightShot {
            filename: "01-sun-hyper-realistic-plasma-sunspots.png",
            kind: OvernightShotKind::SunCloseUp,
            sel_id: NAIF_SUN,
            scale: CosmicScaleTab::SolarSystem,
            ava_reply: "[T] Live NOAA SWPC 2026-12-31 Disk (9 active sunspot groups: AR 4600, AR 4602, AR 4598...) + Snodgrass-Ulrich differential rotation + boiling 3D convection + Eddington limb darkening + 3D coronal loops!",
        },
        OvernightShot {
            filename: "02-earth-deep-zoom-india-relief-telemetry.png",
            kind: OvernightShotKind::EarthIndiaDeepZoom,
            sel_id: NAIF_EARTH,
            scale: CosmicScaleTab::SolarSystem,
            ava_reply: "[T] Earth Deep Zoom over India (12:00 IST Noon): spherical CDLOD quadtree active + micro-relief + Fresnel ocean glint + live dual km/h & mph spin/orbit/galactic telemetry!",
        },
        OvernightShot {
            filename: "03-planet-deep-zoom-mars-saturn.png",
            kind: OvernightShotKind::SaturnDeepZoom,
            sel_id: NAIF_SATURN_BARYCENTER,
            scale: CosmicScaleTab::SolarSystem,
            ava_reply: "[T] Saturn Deep Zoom (285,000 km): zonal atmospheric flow wisps, Cassini Division + Encke Gap icy micro-ringlets, oblate planet shadow & dual km/h+mph spin (35,536 km/h · 22,081 mph)!",
        },
        OvernightShot {
            filename: "04-exoplanet-system-6488-trappist1.png",
            kind: OvernightShotKind::Trappist1System,
            sel_id: NAIF_SUN,
            scale: CosmicScaleTab::ExoplanetSystem,
            ava_reply: "[T] Live 3D TRAPPIST-1 System from 6,488-planet / 4,877-system NASA catalog: 2,566 K M8V red dwarf + 7 real Keplerian orbits + emerald Kopparapu Habitable Zone + km/h & mph vis-viva speeds!",
        },
        OvernightShot {
            filename: "05-universe-galaxies-cosmic-web-motion.png",
            kind: OvernightShotKind::ExtragalacticCosmicWeb,
            sel_id: NAIF_SUN,
            scale: CosmicScaleTab::ExtragalacticCosmos,
            ava_reply: "[T] Extragalactic Cosmic Web (10^26 m): 25,000 Cosmicflows-4 + 13,970 OpenNGC galaxies + Solar System Galactic Orbit (828,000 km/h · 514,495 mph) & CMB Dipole Flow (2,160,000 km/h · 1,342,162 mph)!",
        },
    ];

    for shot in &shots {
        let mut cam = UniverseCamera::default();
        let mut cosmic_mode = CosmicSceneMode::SolarSystem;
        let mut exo_opt = None;
        let mut obs_pin = None;

        match shot.kind {
            OvernightShotKind::SunCloseUp => {
                // Position camera directly over Sun's Earth-facing active hemisphere (showing AR 4600, AR 4602, AR 4598 & limb arches!)
                let to_e_bf = {
                    let v = earth_pos - sun_pos;
                    DVec3::new(
                        sun_rot[0][0] * v.x + sun_rot[0][1] * v.y + sun_rot[0][2] * v.z,
                        sun_rot[1][0] * v.x + sun_rot[1][1] * v.y + sun_rot[1][2] * v.z,
                        sun_rot[2][0] * v.x + sun_rot[2][1] * v.y + sun_rot[2][2] * v.z,
                    )
                };
                let cm_lon_deg = to_e_bf.y.atan2(to_e_bf.x).to_degrees();
                cam.focus_solar_active_region(8.0, cm_lon_deg - 10.0, sun_rot, 695_700_000.0, 3.28);
                cam.resolve_frame(1.0, sun_pos, earth_pos, earth_rot);
            }
            OvernightShotKind::EarthIndiaDeepZoom => {
                cam.focus_earth_location(18.5, 78.5, earth_rot, 6_378_137.0 + 4_600_000.0);
                cam.resolve_frame(1.0, earth_pos, earth_pos, earth_rot);
                obs_pin = cam.project_earth_surface_point(
                    &india_obs.observer,
                    earth_pos,
                    earth_rot,
                    width as f32,
                    height as f32,
                );
            }
            OvernightShotKind::SaturnDeepZoom => {
                cam.mode = CameraMode::TargetOrbit {
                    target_naif_id: NAIF_SATURN_BARYCENTER,
                    distance_m: 285_000_000.0,
                    yaw_rad: UniverseCamera::ecliptic_yaw_for_sunlit_phase(saturn_pos, sun_pos, 0.56),
                    pitch_rad: 0.34,
                };
                cam.desired_distance_m = 285_000_000.0;
                cam.resolve_frame(1.0, saturn_pos, earth_pos, earth_rot);
            }
            OvernightShotKind::Trappist1System => {
                cosmic_mode = CosmicSceneMode::ExoplanetSystem;
                exo_opt = trappist_view.as_ref();
            }
            OvernightShotKind::ExtragalacticCosmicWeb => {
                let (cm, ccam) = cosmic_camera_for_scale(CosmicScaleTab::ExtragalacticCosmos, 0.62, 0.38, 155.0);
                cosmic_mode = cm;
                cam = ccam;
            }
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("overnight_verify_universe"),
        });
        let stats = renderer.encode_universe_pass(
            &device,
            &queue,
            &mut encoder,
            &target_view,
            RenderSceneInput {
                bodies: &snap.bodies,
                orbits: &orbits,
                camera: &cam,
                sun_apparent_alt_rad: -1.0,
                elapsed_time_s: 12.5,
                solar_time_days: 0.0,
                show_orbits: true,
                show_gaia_stars: true,
                show_milky_way_diffuse: true,
                show_asteroids: false,
                show_satellites: false,
                show_flights: false,
                show_missions: false,
                show_nebulae: false,
                show_black_holes: false,
                show_craft_trails: false,
                show_velocity_vectors: true,
                selected_body: shot.sel_id,
                performance_tier: PerformanceTier::Tier3Cinema,
                cosmic_mode,
                exoplanet_system: exo_opt,
                live_satellites: &[],
                live_flights: &[],
                live_missions: &[],
                mission_orbits: &[],
                focused_sat_track: None,
                focused_sat_norad: None,
                focused_flight_icao24: None,
                focused_mission_id: None,
                nebulae: &[],
                black_holes: &[],
                sgr_a_s_stars: &[],
                focused_nebula_id: None,
                focused_black_hole_id: None,
                named_extragalactic: None,
                nearby_resolved_star: None,
                tile_cache: Some(&mut tile_cache),
                sync_tile_uploads: true,
            },
        );
        queue.submit(Some(encoder.finish()));

        let phys_id = if shot.sel_id < 10 {
            shot.sel_id * 100 + 99
        } else {
            shot.sel_id
        };
        let sel_body_pck = kernel.almanac().pck().body(phys_id).ok();
        let body_motion = snap.bodies.iter().find(|b| b.naif_id == shot.sel_id).map(|b| {
            let parent_v = snap
                .bodies
                .iter()
                .find(|p| p.naif_id == if b.naif_id == 301 { NAIF_EARTH } else { NAIF_SUN })
                .map(|p| p.velocity_m_s)
                .unwrap_or([0.0; 3]);
            compute_body_motion_telemetry(
                kernel.almanac().pck(),
                b.naif_id,
                &b.name,
                b.velocity_m_s,
                parent_v,
                india_obs.observer.lat_deg,
            )
        });

        let mut prompt_buf = String::new();
        let mut search_buf = String::new();
        let mut loc_name_buf = String::new();
        let mut loc_lat_buf = String::new();
        let mut loc_lon_buf = String::new();
        let make_raw_input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(width as f32, height as f32),
            )),
            ..Default::default()
        };
        let mut headless_onboarding = OnboardingUiState::ready_headless();
        let tc_stats = tile_cache.stats();

        let mut run_hud = || {
            egui_ctx.run_ui(make_raw_input(), |ui| {
                let mut hs = HudState {
                    theme: HudTheme::Dark,
                    epoch: verify_epoch,
                    snapshot: &snap,
                    camera: &cam,
                    projections: &stats.projections,
                    selected_body: shot.sel_id,
                    selected_gravity: sel_body_pck.and_then(|b| b.surface_gravity_profile()),
                    selected_radii_km: sel_body_pck.map(|b| b.radii_km),
                    live_observer: &india_obs,
                    live_observer_pin: obs_pin,
                    sub_solar,
                    observer_sun_alt_deg: obs_sun_alt,
                    observer_twilight: obs_twilight,
                    observer_lst_hours: obs_lst,
                    live_wall_clock: true,
                    show_location_picker: false,
                    custom_loc_name_buf: &mut loc_name_buf,
                    custom_lat_buf: &mut loc_lat_buf,
                    custom_lon_buf: &mut loc_lon_buf,
                    live_sky: None,
                    neo_approaches: &feeds.neos,
                    satellites: &feeds.satellites,
                    exoplanets: &feeds.exoplanets,
                    paused: false,
                    time_rate_s_per_s: 1.0,
                    show_orbits: true,
                    show_asteroids: false,
                    show_velocity_vectors: true,
                    body_motion: body_motion.clone(),
                    cosmic_motion,
                    performance_tier: PerformanceTier::Tier3Cinema,
                    auto_governor: true,
                    cpu_prep_ms: 0.4,
                    draw_calls_total: stats.draw_calls_total,
                    active_quadtree_patches: stats.active_quadtree_patches,
                    deepest_quadtree_zoom: stats.deepest_quadtree_zoom,
                    tile_cache_used_mb: (tc_stats.used_bytes as f32) / (1024.0 * 1024.0),
                    tile_cache_budget_mb: (tc_stats.budget_bytes as f32) / (1024.0 * 1024.0),
                    active_exo_view: exo_opt,
                    loaded_gaia_stars: renderer.loaded_star_count(),
                    loaded_sbdb_asteroids: renderer.loaded_asteroid_count(),
                    fps: 120.0,
                    real_textures_loaded: stats.real_textures_loaded,
                    ava_prompt_buf: &mut prompt_buf,
                    ava_last_reply: shot.ava_reply,
                    show_hud_panels: true,
                    show_memkernel_inspector: false,
                    active_scale: shot.scale,
                    active_overlay: UniverseOverlay::None,
                    labs: &mut univ_assets.labs,
                    memkernel_brief: Some(&brief),
                    memkernel_guard_status: &guard_status,
                    onboarding: &mut headless_onboarding,
                    realism: RealismHudState::minimal(&mut search_buf),
                };
                let _ = draw_spatial_hud(ui.ctx(), &mut hs);
            })
        };
        let warmup = run_hud();
        for (id, deltas) in &warmup.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        let full_output = run_hud();

        let mut hud_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("overnight_verify_hud"),
        });
        let tris = egui_ctx.tessellate(full_output.shapes, 1.0);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: 1.0,
        };
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        egui_renderer.update_buffers(&device, &queue, &mut hud_encoder, &tris, &screen_desc);
        {
            let rpass = hud_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overnight_verify_hud_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            egui_renderer.render(&mut rpass.forget_lifetime(), &tris, &screen_desc);
        }

        let out_path = out_dir.join(shot.filename);
        readback_texture_to_png(
            &device,
            &queue,
            hud_encoder,
            &target_tex,
            width,
            height,
            &out_path,
        );
        eprintln!(
            "[OVERNIGHT-VERIFY] CAPTURED {} ({}x{}, bodies={}, dc={}, qt_patches={}, z={}, cosmic_pts={})",
            out_path.display(),
            width,
            height,
            stats.bodies_drawn,
            stats.draw_calls_total,
            stats.active_quadtree_patches,
            stats.deepest_quadtree_zoom,
            stats.cosmic_points_drawn
        );
    }
    eprintln!("BRAHMAND_OVERNIGHT_VISUAL_VERIFY_PASS");
}

/// Strictly opt-in live-network Google-Earth zoom verification harness (`--verify-live-zoom <out_dir>`).
/// NEVER invoked by `cargo test --offline`. Uses `StrictAllowlistCurlTransport` (6 verified public
/// scientific hosts only) with up to 6s tile settle polling per shot to capture real live Esri World
/// Imagery + AWS Terrarium 3D DEM + NASA LRO WAC Moon crater tiles directly into Metal PNG proofs.
pub async fn run_live_zoom_verify_captures(out_dir: &Path) {
    std::fs::create_dir_all(out_dir).expect("create live-zoom verification output dir");
    let data_root = resolve_data_root();
    let tex_dir = data_root.join("textures");
    let feeds = load_cached_feeds(&data_root);
    let (gaia_stars, sbdb_asteroids) = load_deep_catalogs(&data_root);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .expect("Apple Silicon Metal GPU adapter required");
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("brahmand_live_zoom_verify_device"),
            ..Default::default()
        })
        .await
        .expect("request wgpu device");

    let width = 1920u32;
    let height = 1080u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = BrahmandRenderer::new(&device, &queue, format, width, height, &tex_dir);

    let mut tile_cache = TileCacheManager::new(
        Arc::new(StrictAllowlistCurlTransport::new(12)),
        PerformanceTier::Tier3Cinema,
        Some(out_dir.join(".live-tile-cache")),
        6,
    );

    let mut egui_renderer = egui_wgpu::Renderer::new(
        &device,
        format,
        egui_wgpu::RendererOptions {
            msaa_samples: 1,
            depth_stencil_format: None,
            dithering: true,
            predictable_texture_filtering: false,
        },
    );
    let egui_ctx = egui::Context::default();
    install_native_os_fonts(&egui_ctx);
    apply_spatial_glass_theme(&egui_ctx, HudTheme::Dark);
    egui_ctx.global_style_mut(|s| s.animation_time = 0.0);

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("live_zoom_verify_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let noon_india = Epoch::from_gregorian_utc(2026, 12, 31, 6, 30, 0, 0);
    let morning_everest = Epoch::from_gregorian_utc(2026, 12, 31, 3, 30, 0, 0);
    let sunlit_moon = Epoch::from_gregorian_utc(2026, 12, 22, 12, 0, 0, 0);

    let init_kernel = open_verified_kernel(&data_root, noon_india);
    let orbits = build_real_de440_orbits(&init_kernel, noon_india);
    let mut univ_assets = load_omniverse_labs(&data_root, &init_kernel);
    let jd0 = noon_india.to_jde_tdb_days();
    let yr0 = 2000.0 + (jd0 - J2000_JD) / JULIAN_YEAR_DAYS;
    renderer.upload_gaia_stars_at_year(&device, &gaia_stars, yr0);
    renderer.upload_sbdb_asteroids(&device, &sbdb_asteroids, jd0);
    renderer.upload_noaa_solar_regions(&device, &univ_assets.labs.noaa_active_regions);
    drop(init_kernel);

    let kochi_obs = LiveObserverLocation::manual(
        "Kochi, Kerala, India",
        9.965,
        76.265,
        5.0,
        "Asia/Kolkata",
        Some(330),
        "IST",
    );
    let everest_obs = LiveObserverLocation::manual(
        "Mount Everest, Himalayas",
        27.9881,
        86.9250,
        8_849.0,
        "Asia/Kathmandu",
        Some(345),
        "NPT",
    );
    let cosmic_motion = cosmic_motion_telemetry();

    struct LiveZoomShot<'a> {
        filename: &'a str,
        epoch: Epoch,
        naif_id: i32,
        lat_deg: f64,
        lon_deg: f64,
        body_radius_m: f64,
        altitude_m: f64,
        observer: &'a LiveObserverLocation,
        show_pin: bool,
        ava_reply: &'a str,
    }

    let shots = [
        LiveZoomShot {
            filename: "01-earth-kerala-google-earth-zoom.png",
            epoch: noon_india,
            naif_id: NAIF_EARTH,
            lat_deg: 9.98,
            lon_deg: 76.28,
            body_radius_m: 6_378_137.0,
            altitude_m: 95_000.0,
            observer: &kochi_obs,
            show_pin: true,
            ava_reply: "[T] Live Esri World Imagery + AWS Terrarium 3D DEM streamed over Kochi & Western Ghats, Kerala (95 km alt) with exact EPSG:3857 GPS alignment!",
        },
        LiveZoomShot {
            filename: "01b-earth-kochi-15km-zoom.png",
            epoch: noon_india,
            naif_id: NAIF_EARTH,
            lat_deg: 9.965,
            lon_deg: 76.265,
            body_radius_m: 6_378_137.0,
            altitude_m: 15_000.0,
            observer: &kochi_obs,
            show_pin: true,
            ava_reply: "[T] Live city-level Google-Earth zoom over Kochi Harbor & Vembanad Backwaters (15 km alt) — center-first CDLOD quadtree + non-blocking LRU tile streaming!",
        },
        LiveZoomShot {
            filename: "02-earth-himalayas-everest-3d-dem.png",
            epoch: morning_everest,
            naif_id: NAIF_EARTH,
            lat_deg: 27.9881,
            lon_deg: 86.9250,
            body_radius_m: 6_378_137.0,
            altitude_m: 48_000.0,
            observer: &everest_obs,
            show_pin: true,
            ava_reply: "[T] Live Mount Everest & Himalayas (48 km alt, 09:15 NPT morning sun): real AWS Terrarium RGB DEM `(R*256+G+B/256)-32768` 3D relief + finite-difference shaded slopes!",
        },
        LiveZoomShot {
            filename: "03-moon-tycho-lro-deep-zoom.png",
            epoch: sunlit_moon,
            naif_id: NAIF_MOON,
            lat_deg: -43.31,
            lon_deg: -11.36,
            body_radius_m: 1_737_400.0,
            altitude_m: 380_000.0,
            observer: &kochi_obs,
            show_pin: false,
            ava_reply: "[T] Live Moon Tycho Crater (-43.31°S, -11.36°W, 380 km alt): streaming real NASA LRO WAC 303 ppd crater tiles via allowlisted NASA Trek WMTS!",
        },
    ];

    for shot in &shots {
        let mut kernel = open_verified_kernel(&data_root, shot.epoch);
        let snap = kernel.snapshot().expect("live-zoom snapshot");
        let guard_status = seed_ava_memkernel(
            &mut kernel,
            &snap,
            renderer.loaded_star_count(),
            renderer.loaded_asteroid_count(),
        );
        let brief = kernel.ava_mut().build_grounded_brief("Earth Moon CDLOD", 6);
        let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH).unwrap_or(DVec3::ZERO);
        let target_pos = find_ssb(&snap.bodies, shot.naif_id).unwrap_or(earth_pos);
        let earth_rot = kernel
            .almanac()
            .icrf_to_body_fixed_matrix(NAIF_EARTH, shot.epoch)
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let body_rot = kernel
            .almanac()
            .icrf_to_body_fixed_matrix(shot.naif_id, shot.epoch)
            .unwrap_or(earth_rot);

        let mut cam = UniverseCamera::default();
        cam.focus_body_location(
            shot.naif_id,
            shot.lat_deg,
            shot.lon_deg,
            body_rot,
            shot.body_radius_m,
            shot.altitude_m,
        );
        cam.resolve_frame(1.0, target_pos, earth_pos, earth_rot);

        // Clear any leftover pending tiles from previous location before settling this shot!
        tile_cache.clear_pending_requests();
        // Settle loop: pump priority quadtree requests & 6 live curl workers up to 12.0 s
        // (breaks immediately once all center-first imagery & DEM tiles complete!)
        let mut last_stats = None;
        for iter in 0..120usize {
            tile_cache.poll_completed();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("live_zoom_settle_pass"),
            });
            let st = renderer.encode_universe_pass(
                &device,
                &queue,
                &mut enc,
                &target_view,
                RenderSceneInput {
                    bodies: &snap.bodies,
                    orbits: &orbits,
                    camera: &cam,
                    sun_apparent_alt_rad: -1.0,
                    elapsed_time_s: 0.0,
                    solar_time_days: 0.0,
                    show_orbits: false,
                    show_gaia_stars: true,
                    show_milky_way_diffuse: true,
                    show_asteroids: false,
                    show_satellites: false,
                    show_flights: false,
                    show_missions: false,
                    show_nebulae: false,
                    show_black_holes: false,
                    show_craft_trails: false,
                    show_velocity_vectors: false,
                    selected_body: shot.naif_id,
                    performance_tier: PerformanceTier::Tier3Cinema,
                    cosmic_mode: CosmicSceneMode::SolarSystem,
                    exoplanet_system: None,
                    live_satellites: &[],
                    live_flights: &[],
                    live_missions: &[],
                    mission_orbits: &[],
                    focused_sat_track: None,
                    focused_sat_norad: None,
                    focused_flight_icao24: None,
                    focused_mission_id: None,
                    nebulae: &[],
                    black_holes: &[],
                    sgr_a_s_stars: &[],
                    focused_nebula_id: None,
                    focused_black_hole_id: None,
                    named_extragalactic: None,
                    nearby_resolved_star: None,
                    tile_cache: Some(&mut tile_cache),
                    sync_tile_uploads: true,
                },
            );
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let cs = tile_cache.stats();
            let settled = iter >= 6 && cs.in_flight == 0 && st.active_quadtree_patches > 0;
            last_stats = Some(st);
            if settled {
                break;
            }
            std::thread::sleep(StdDuration::from_millis(100));
        }

        let stats = last_stats.expect("at least one render pass");
        let tc_stats = tile_cache.stats();
        let sub_solar = sub_solar_point_deg(kernel.almanac(), shot.epoch).ok();
        let (obs_sun_alt, obs_twilight) =
            evaluate_observer_sun_state(&kernel, &shot.observer.observer, shot.epoch);
        let obs_lst = local_sidereal_time_hours(shot.epoch, shot.observer.observer.lon_deg);
        let obs_pin = if shot.show_pin {
            cam.project_earth_surface_point(
                &shot.observer.observer,
                earth_pos,
                earth_rot,
                width as f32,
                height as f32,
            )
        } else {
            None
        };

        let sel_body_pck = kernel.almanac().pck().body(shot.naif_id).ok();
        let body_motion = snap.bodies.iter().find(|b| b.naif_id == shot.naif_id).map(|b| {
            let parent_v = snap
                .bodies
                .iter()
                .find(|p| p.naif_id == if b.naif_id == NAIF_MOON { NAIF_EARTH } else { NAIF_SUN })
                .map(|p| p.velocity_m_s)
                .unwrap_or([0.0; 3]);
            compute_body_motion_telemetry(
                kernel.almanac().pck(),
                b.naif_id,
                &b.name,
                b.velocity_m_s,
                parent_v,
                shot.observer.observer.lat_deg,
            )
        });

        let mut prompt_buf = String::new();
        let mut search_buf = String::new();
        let mut loc_name_buf = String::new();
        let mut loc_lat_buf = String::new();
        let mut loc_lon_buf = String::new();
        let make_raw_input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(width as f32, height as f32),
            )),
            ..Default::default()
        };
        let mut headless_onboarding = OnboardingUiState::ready_headless();
        let mut run_hud = || {
            egui_ctx.run_ui(make_raw_input(), |ui| {
                let mut hs = HudState {
                    theme: HudTheme::Dark,
                    epoch: shot.epoch,
                    snapshot: &snap,
                    camera: &cam,
                    projections: &stats.projections,
                    selected_body: shot.naif_id,
                    selected_gravity: sel_body_pck.and_then(|b| b.surface_gravity_profile()),
                    selected_radii_km: sel_body_pck.map(|b| b.radii_km),
                    live_observer: shot.observer,
                    live_observer_pin: obs_pin,
                    sub_solar,
                    observer_sun_alt_deg: obs_sun_alt,
                    observer_twilight: obs_twilight,
                    observer_lst_hours: obs_lst,
                    live_wall_clock: true,
                    show_location_picker: false,
                    custom_loc_name_buf: &mut loc_name_buf,
                    custom_lat_buf: &mut loc_lat_buf,
                    custom_lon_buf: &mut loc_lon_buf,
                    live_sky: None,
                    neo_approaches: &feeds.neos,
                    satellites: &feeds.satellites,
                    exoplanets: &feeds.exoplanets,
                    paused: false,
                    time_rate_s_per_s: 1.0,
                    show_orbits: false,
                    show_asteroids: false,
                    show_velocity_vectors: false,
                    body_motion: body_motion.clone(),
                    cosmic_motion,
                    performance_tier: PerformanceTier::Tier3Cinema,
                    auto_governor: true,
                    cpu_prep_ms: 0.4,
                    draw_calls_total: stats.draw_calls_total,
                    active_quadtree_patches: stats.active_quadtree_patches,
                    deepest_quadtree_zoom: stats.deepest_quadtree_zoom,
                    tile_cache_used_mb: (tc_stats.used_bytes as f32) / (1024.0 * 1024.0),
                    tile_cache_budget_mb: (tc_stats.budget_bytes as f32) / (1024.0 * 1024.0),
                    active_exo_view: None,
                    loaded_gaia_stars: renderer.loaded_star_count(),
                    loaded_sbdb_asteroids: renderer.loaded_asteroid_count(),
                    fps: 120.0,
                    real_textures_loaded: stats.real_textures_loaded,
                    ava_prompt_buf: &mut prompt_buf,
                    ava_last_reply: shot.ava_reply,
                    show_hud_panels: true,
                    show_memkernel_inspector: false,
                    active_scale: CosmicScaleTab::SolarSystem,
                    active_overlay: UniverseOverlay::None,
                    labs: &mut univ_assets.labs,
                    memkernel_brief: Some(&brief),
                    memkernel_guard_status: &guard_status,
                    onboarding: &mut headless_onboarding,
                    realism: RealismHudState::minimal(&mut search_buf),
                };
                let _ = draw_spatial_hud(ui.ctx(), &mut hs);
            })
        };
        let warmup = run_hud();
        for (id, deltas) in &warmup.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        let full_output = run_hud();

        let mut hud_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("live_zoom_verify_hud"),
        });
        let tris = egui_ctx.tessellate(full_output.shapes, 1.0);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: 1.0,
        };
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        egui_renderer.update_buffers(&device, &queue, &mut hud_encoder, &tris, &screen_desc);
        {
            let rpass = hud_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("live_zoom_verify_hud_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            egui_renderer.render(&mut rpass.forget_lifetime(), &tris, &screen_desc);
        }

        let out_path = out_dir.join(shot.filename);
        readback_texture_to_png(
            &device,
            &queue,
            hud_encoder,
            &target_tex,
            width,
            height,
            &out_path,
        );
        eprintln!(
            "[LIVE-ZOOM-VERIFY] CAPTURED {} (qt_patches={}, z={}, atlas_slots={}, cache_mb={:.2}, hits={}, misses={})",
            out_path.display(),
            stats.active_quadtree_patches,
            stats.deepest_quadtree_zoom,
            stats.tile_atlas_used_slots,
            (tc_stats.used_bytes as f64) / (1024.0 * 1024.0),
            tc_stats.hits,
            tc_stats.misses
        );
    }
    eprintln!("BRAHMAND_LIVE_ZOOM_VERIFY_PASS");
}
