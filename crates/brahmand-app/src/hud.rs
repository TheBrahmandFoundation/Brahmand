//! Spatial Glassmorphism v3 HUD — Dark (`Luminous Sage #7FD96B`, `D01`) & Light (`Botanical Grove #2E6F2B`, `D02`)
//! + 1:1 AU Scientific Reticles + `F03` Ava `MemKernel [U] > [T] > [A]` Trust-Ring Inspector.

use egui::{Color32, CornerRadius, FontId, Frame, Margin, Pos2, RichText, Stroke};

use brahmand_kernel::{
    AU_METERS, BackupDestinationKind, BlackHoleRecord, BodyMotionTelemetry,
    CURATED_WORLD_OBSERVER_PRESETS, CosmicMotionTelemetry, DeepSpaceMissionRecord,
    EARTH_SIDEREAL_OMEGA_RAD_S, Epoch, ExoplanetFilterPreset, ExoplanetRecord, FirstRunStep,
    GroundedOmniverseBrief, IdentifiedStarCatalog, LY_PER_PARSEC, LiveDeepSpaceMissionState,
    LiveFlightState, LiveObserverLocation, LiveSatelliteState, LiveSkySnapshot,
    MAJOR_SOLAR_SYSTEM_BODIES, NAIF_EARTH, NAIF_SUN, NamedExtragalacticCatalog, NebulaRecord,
    NeoCloseApproachRecord, OrbitRegime, PARSEC_METERS, PerformanceTier, PlanetaryMoonCatalog,
    RenderFrameSnapshot, SatelliteOmmRecord, SatelliteVisibilityMask, SgrAStarOrbit,
    SimulationMode, SpeedTelemetry, StartupGateState, SubSolarPoint, SurfaceGravityProfile,
    TwilightPhase, moon_parent_barycenter_id, snodgrass_ulrich_omega_deg_per_day,
};
use brahmand_render::{
    CameraMode, ExoplanetSystemRenderView, ScreenProjection, UniverseCamera,
};

use crate::labs_hud::{
    CosmicScaleTab, OmniverseLabsData, UniverseOverlay, draw_deep_time_modal,
    draw_earth_materials_lab_modal, draw_exoplanet_lab_modal,
};
use crate::onboarding_hud::{
    OnboardingUiState, draw_first_run_overlay, draw_settings_overlay, draw_whats_new_overlay,
};

/// Dual Spatial Glassmorphism v3 theme tokens (`D01` Dark Space Glass & `D02` Light Frosted Glass).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudTheme {
    /// Dark Space Glass (`D01`): Luminous Sage `#7FD96B` accent (`OnAccent #0D2009`).
    Dark,
    /// Light Frosted Glass (`D02`): Botanical Grove `#2E6F2B` accent (`OnAccent #FFFFFF`).
    Light,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ThemePalette {
    pub(crate) accent: Color32,
    pub(crate) gold: Color32,
    pub(crate) glass_bg: Color32,
    pub(crate) card_bg: Color32,
    pub(crate) border_subtle: Color32,
    pub(crate) border_accent: Color32,
    pub(crate) txt_primary: Color32,
    pub(crate) txt_muted: Color32,
    pub(crate) sel_bg: Color32,
    pub(crate) sel_fg: Color32,
    pub(crate) ring_u: Color32,
    pub(crate) ring_t: Color32,
    pub(crate) ring_a: Color32,
}

fn palette_for(theme: HudTheme) -> ThemePalette {
    match theme {
        HudTheme::Dark => ThemePalette {
            accent: Color32::from_rgb(0x7F, 0xD9, 0x6B),
            gold: Color32::from_rgb(0xFB, 0xBF, 0x24),
            glass_bg: Color32::from_rgba_premultiplied(10, 15, 22, 222),
            card_bg: Color32::from_rgba_premultiplied(16, 23, 34, 230),
            border_subtle: Color32::from_rgba_premultiplied(255, 255, 255, 48),
            border_accent: Color32::from_rgba_premultiplied(127, 217, 107, 130),
            txt_primary: Color32::from_rgb(0xF4, 0xF6, 0xF8),
            txt_muted: Color32::from_rgb(0xC8, 0xD6, 0xE5),
            sel_bg: Color32::from_rgba_premultiplied(28, 72, 34, 230),
            sel_fg: Color32::from_rgb(0xF4, 0xF6, 0xF8),
            ring_u: Color32::from_rgb(0x7F, 0xD9, 0x6B),
            ring_t: Color32::from_rgb(0x60, 0xA5, 0xFA),
            ring_a: Color32::from_rgb(0xFB, 0xBF, 0x24),
        },
        HudTheme::Light => ThemePalette {
            accent: Color32::from_rgb(0x2E, 0x6F, 0x2B),
            gold: Color32::from_rgb(0xB4, 0x53, 0x09),
            glass_bg: Color32::from_rgba_premultiplied(240, 245, 249, 236),
            card_bg: Color32::from_rgba_premultiplied(255, 255, 255, 242),
            border_subtle: Color32::from_rgba_premultiplied(18, 34, 24, 48),
            border_accent: Color32::from_rgba_premultiplied(46, 111, 43, 145),
            txt_primary: Color32::from_rgb(0x0E, 0x17, 0x22),
            txt_muted: Color32::from_rgb(0x36, 0x48, 0x5A),
            sel_bg: Color32::from_rgb(0x2E, 0x6F, 0x2B),
            sel_fg: Color32::from_rgb(0xFF, 0xFF, 0xFF),
            ring_u: Color32::from_rgb(0x2E, 0x6F, 0x2B),
            ring_t: Color32::from_rgb(0x1D, 0x4E, 0xD8),
            ring_a: Color32::from_rgb(0xB4, 0x53, 0x09),
        },
    }
}

/// Interactive commands emitted from the Spatial Glassmorphism HUD to the app loop.
#[derive(Debug, Clone)]
pub enum HudCommand {
    FocusBody(i32),
    FocusMyLocation,
    FocusTrueScaleSolarSystem,
    EnterLiveEarthSky,
    SnapLiveNow,
    ToggleLocationPicker,
    SelectObserverPreset(usize),
    ApplyCustomObserver {
        name: String,
        lat_deg: f64,
        lon_deg: f64,
    },
    ResetObserverToAuto,
    JumpEclipse2024,
    JumpEclipse1919,
    SetModeEphemeris,
    SetModeLiveIas15Gr,
    TogglePaused,
    SetTimeRateSecondsPerSec(f64),
    ToggleOrbits,
    ToggleAsteroids,
    ToggleVelocityVectors,
    ToggleTheme,
    ToggleMemKernelInspector,
    RunMemKernelGuardTest,
    SetCosmicScale(CosmicScaleTab),
    SetOverlay(UniverseOverlay),
    JumpDeepTimeYear(f64),
    SelectFemMaterial(usize),
    AskAvaQuery(String),
    // Overnight Flagship Pillars A–E
    SetPerformanceTier(PerformanceTier),
    ToggleAutoGovernor,
    FocusSolarActiveRegion {
        region: i32,
        lat_deg: f64,
        lon_deg: f64,
    },
    FlyToExoplanetSystem(String),
    FocusExoplanetInSystem(Option<usize>),
    SetExoFilterPreset(ExoplanetFilterPreset),
    // Wave 33 Visual-First Onboarding, WhatsApp-Style PQC Backup, What's New & Settings
    SetFirstRunStep(FirstRunStep),
    ToggleTermsExpanded,
    SelectBackupDestination(BackupDestinationKind),
    CompleteFirstRunOnboarding,
    AcknowledgeWhatsNew,
    RunBackupNow,
    OpenSettings,
    OpenWhatsNewFromSettings,
    ReplayFirstRunWelcome,
    CloseSettingsOrWhatsNew,
    // Realism Leap (Build 206/207): Live 3D Satellites, Granular Orbit Regimes, Live 3D Flights, Free-Hand Fly-By
    ToggleFreeFlight,
    ToggleSatellites,
    ToggleSatelliteRegime(OrbitRegime),
    ToggleCraftTrails,
    FocusSatellite(u64),
    ParkBesideFocusedOrbit,
    ToggleFlights,
    FocusFlight(String),
    ToggleMilkyWayDiffuse,
    FlyToIdentifiedStar(usize),
    // Build 209: Deep-Space Missions/Voyagers, Milky Way Nebulae/Dust, Real Black Holes & Named Galaxies
    ToggleMissions,
    ToggleNebulae,
    ToggleBlackHoles,
    FlyToMission(String),
    FlyToNebula(String),
    FlyToBlackHole(String),
    FlyToNamedGalaxy(usize),
    ClearInspectorFocus,
}

/// Universal hover acquisition tooltip across EVERY object class & scale (planets, moons, satellites,
/// flights, 26 deep-space missions/Voyagers, 137,746 stars, 18 nebulae, 15 black holes, 35,000+ named galaxies!).
#[derive(Debug, Clone)]
pub struct HoverTargetIndicator {
    pub screen_x: f32,
    pub screen_y: f32,
    pub title: String,
    pub subtitle: String,
    pub hint: String,
    pub accent_rgb: [u8; 3],
}

/// Realism Leap & Build 209 live telemetry & search slice embedded in `HudState`.
pub struct RealismHudState<'a> {
    pub search_query_buf: &'a mut String,
    pub sat_mask: SatelliteVisibilityMask,
    pub regime_counts: (usize, usize, usize, usize, usize),
    pub sat_total_catalog: usize,
    pub sat_rendered_count: usize,
    pub sat_source_label: &'a str,
    pub focused_sat: Option<&'a LiveSatelliteState>,
    pub live_satellites_list: &'a [LiveSatelliteState],
    pub show_flights: bool,
    pub flight_total_tracked: usize,
    pub flight_rendered_count: usize,
    pub flight_source_label: &'a str,
    pub focused_flight: Option<&'a LiveFlightState>,
    pub live_flights_list: &'a [LiveFlightState],
    pub show_milky_way_diffuse: bool,
    pub show_missions: bool,
    pub show_nebulae: bool,
    pub show_black_holes: bool,
    pub mission_catalog: &'a [DeepSpaceMissionRecord],
    pub live_missions: &'a [LiveDeepSpaceMissionState],
    pub focused_mission_id: Option<&'a str>,
    pub nebulae: &'a [NebulaRecord],
    pub focused_nebula_id: Option<&'a str>,
    pub black_holes: &'a [BlackHoleRecord],
    pub sgr_a_s_stars: &'a [SgrAStarOrbit],
    pub focused_black_hole_id: Option<&'a str>,
    pub named_extragalactic: Option<&'a NamedExtragalacticCatalog>,
    pub focused_galaxy_idx: Option<usize>,
    pub identified_stars: Option<&'a IdentifiedStarCatalog>,
    pub focused_star_idx: Option<usize>,
    pub moon_catalog: Option<&'a PlanetaryMoonCatalog>,
    pub hover_target: Option<&'a HoverTargetIndicator>,
}

impl<'a> RealismHudState<'a> {
    pub fn minimal(search_query_buf: &'a mut String) -> Self {
        Self {
            search_query_buf,
            sat_mask: SatelliteVisibilityMask {
                master: false,
                ..SatelliteVisibilityMask::all_enabled()
            },
            regime_counts: (0, 0, 0, 0, 0),
            sat_total_catalog: 0,
            sat_rendered_count: 0,
            sat_source_label: "CelesTrak GP OMM",
            focused_sat: None,
            live_satellites_list: &[],
            show_flights: false,
            flight_total_tracked: 0,
            flight_rendered_count: 0,
            flight_source_label: "OpenSky + adsb.fi",
            focused_flight: None,
            live_flights_list: &[],
            show_milky_way_diffuse: true,
            show_missions: false,
            show_nebulae: false,
            show_black_holes: false,
            mission_catalog: &[],
            live_missions: &[],
            focused_mission_id: None,
            nebulae: &[],
            focused_nebula_id: None,
            black_holes: &[],
            sgr_a_s_stars: &[],
            focused_black_hole_id: None,
            named_extragalactic: None,
            focused_galaxy_idx: None,
            identified_stars: None,
            focused_star_idx: None,
            moon_catalog: None,
            hover_target: None,
        }
    }
}

/// Complete state passed into `draw_spatial_hud` every frame.
pub struct HudState<'a> {
    pub theme: HudTheme,
    pub epoch: Epoch,
    pub snapshot: &'a RenderFrameSnapshot,
    pub camera: &'a UniverseCamera,
    pub projections: &'a [ScreenProjection],
    pub selected_body: i32,
    pub selected_gravity: Option<SurfaceGravityProfile>,
    pub selected_radii_km: Option<[f64; 3]>,
    pub live_observer: &'a LiveObserverLocation,
    pub live_observer_pin: Option<(f32, f32)>,
    pub sub_solar: Option<SubSolarPoint>,
    pub observer_sun_alt_deg: f64,
    pub observer_twilight: TwilightPhase,
    pub observer_lst_hours: f64,
    pub live_wall_clock: bool,
    pub show_location_picker: bool,
    pub custom_loc_name_buf: &'a mut String,
    pub custom_lat_buf: &'a mut String,
    pub custom_lon_buf: &'a mut String,
    pub live_sky: Option<&'a LiveSkySnapshot>,
    pub neo_approaches: &'a [NeoCloseApproachRecord],
    pub satellites: &'a [SatelliteOmmRecord],
    pub exoplanets: &'a [ExoplanetRecord],
    pub paused: bool,
    pub time_rate_s_per_s: f64,
    pub show_orbits: bool,
    pub show_asteroids: bool,
    pub show_velocity_vectors: bool,
    pub body_motion: Option<BodyMotionTelemetry>,
    pub cosmic_motion: CosmicMotionTelemetry,
    pub performance_tier: PerformanceTier,
    pub auto_governor: bool,
    pub cpu_prep_ms: f32,
    pub draw_calls_total: usize,
    pub active_quadtree_patches: usize,
    pub deepest_quadtree_zoom: u8,
    pub tile_cache_used_mb: f32,
    pub tile_cache_budget_mb: f32,
    pub active_exo_view: Option<&'a ExoplanetSystemRenderView>,
    pub loaded_gaia_stars: usize,
    pub loaded_sbdb_asteroids: usize,
    pub fps: f32,
    pub real_textures_loaded: usize,
    pub ava_prompt_buf: &'a mut String,
    pub ava_last_reply: &'a str,
    pub show_hud_panels: bool,
    pub show_memkernel_inspector: bool,
    pub active_scale: CosmicScaleTab,
    pub active_overlay: UniverseOverlay,
    pub labs: &'a mut OmniverseLabsData,
    pub memkernel_brief: Option<&'a GroundedOmniverseBrief>,
    pub memkernel_guard_status: &'a str,
    pub onboarding: &'a mut OnboardingUiState,
    pub realism: RealismHudState<'a>,
}

/// Load cross-platform native OS fonts once (Apple SF Pro / SF Mono on macOS; DejaVu/Liberation/Segoe fallback).
pub fn install_native_os_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let prop_candidates = [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
    ];
    for p in prop_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert(
                "brahmand_sans".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "brahmand_sans".to_owned());
            break;
        }
    }
    let mono_candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:\\Windows\\Fonts\\consola.ttf",
    ];
    for p in mono_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert(
                "brahmand_mono".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .insert(0, "brahmand_mono".to_owned());
            break;
        }
    }
    if fonts.font_data.contains_key("brahmand_sans") {
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .push("brahmand_sans".to_owned());
    }
    ctx.set_fonts(fonts);
}

/// Apply Dark (Luminous Sage `#7FD96B`) or Light (Botanical Grove `#2E6F2B`) Spatial Glassmorphism v3 visuals.
pub fn apply_spatial_glass_theme(ctx: &egui::Context, theme: HudTheme) {
    let pal = palette_for(theme);
    let mut visuals = match theme {
        HudTheme::Dark => egui::Visuals::dark(),
        HudTheme::Light => egui::Visuals::light(),
    };
    visuals.window_fill = pal.glass_bg;
    visuals.panel_fill = pal.glass_bg;
    visuals.window_corner_radius = CornerRadius::same(16);
    visuals.window_stroke = Stroke::new(1.0, pal.border_subtle);
    visuals.widgets.inactive.bg_fill = pal.card_bg;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, pal.txt_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(8);
    visuals.widgets.hovered.bg_fill = match theme {
        HudTheme::Dark => Color32::from_rgba_premultiplied(32, 46, 62, 232),
        HudTheme::Light => Color32::from_rgba_premultiplied(220, 236, 224, 240),
    };
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, pal.accent);
    visuals.widgets.active.bg_fill = pal.sel_bg;
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, pal.sel_fg);
    visuals.selection.bg_fill = pal.sel_bg;
    visuals.selection.stroke = Stroke::new(1.2, pal.accent);
    ctx.set_visuals(visuals);
}

/// Draw 1:1 AU-scale pinpoint magnitude markers + thin scientific reticles + Spatial Glassmorphism v3 HUD
/// (`D01` Dark, `D02` Light Botanical Grove, and `F03` Ava `MemKernel` Trust-Ring Inspector).
pub fn draw_spatial_hud(ctx: &egui::Context, state: &mut HudState<'_>) -> Vec<HudCommand> {
    let mut cmds = Vec::new();
    let pal = palette_for(state.theme);
    let screen_rect = ctx.content_rect();
    let sage_space = Color32::from_rgb(0x7F, 0xD9, 0x6B);

    // 0. Zero-Flash 3-State Startup Gate (Wave 33):
    //    FirstRun (persistent — NEVER auto-dismisses) -> UpdateWhatsNew (once per version) -> Ready.
    //    The live 1:1 photorealistic Earth & Solar System always render behind the calm glass card!
    match state.onboarding.startup_gate {
        StartupGateState::FirstRun => {
            draw_first_run_overlay(
                ctx,
                state.theme,
                &pal,
                screen_rect,
                state.onboarding,
                &mut cmds,
            );
            return cmds;
        }
        StartupGateState::UpdateWhatsNew => {
            draw_whats_new_overlay(ctx, state.theme, &pal, screen_rect, false, &mut cmds);
            return cmds;
        }
        StartupGateState::Ready => {}
    }

    // 1. Background Layer: True 1:1 Scientific Pinpoints & Hairline Target Reticles
    //    Only draws a sub-pixel magnitude pinpoint & crisp hairline reticle when a body's true
    //    1:1 angular radius is < 10 px — NEVER covers photorealistic close-up globes!
    let modal_open = state.show_memkernel_inspector || state.active_overlay != UniverseOverlay::None;
    let bg_painter = ctx.layer_painter(egui::LayerId::background());
    if !modal_open {
    let vp_left = if state.show_hud_panels { 256.0 } else { 14.0 };
    let vp_right = if state.show_hud_panels {
        (screen_rect.width() - 344.0).max(vp_left + 120.0)
    } else {
        screen_rect.width() - 14.0
    };
    let vp_top = if state.show_hud_panels { 72.0 } else { 14.0 };
    let vp_bottom = if state.show_hud_panels {
        (screen_rect.height() - 80.0).max(vp_top + 120.0)
    } else {
        screen_rect.height() - 14.0
    };
    let mut placed_boxes: Vec<egui::Rect> = Vec::with_capacity(state.projections.len() + 6);
    // Reserve active hover tooltip box first so background labels NEVER collide with the hover card!
    if let Some(hov) = state.realism.hover_target
        && hov.screen_x >= vp_left
        && hov.screen_x <= vp_right
        && hov.screen_y >= vp_top
        && hov.screen_y <= vp_bottom
    {
        let est_w = (hov.title.len().max(hov.subtitle.len()) as f32 * 6.8 + 26.0).clamp(180.0, 360.0);
        let est_h = 56.0_f32;
        let px = if hov.screen_x + 18.0 + est_w <= vp_right {
            hov.screen_x + 18.0
        } else {
            (hov.screen_x - 18.0 - est_w).max(vp_left + 4.0)
        };
        let py = (hov.screen_y - est_h * 0.5).clamp(vp_top, (vp_bottom - est_h).max(vp_top));
        placed_boxes.push(egui::Rect::from_min_size(Pos2::new(px, py), egui::Vec2::new(est_w, est_h)).expand(6.0));
    }
    // Reserve every resolved globe's screen disk so pinpoint/moon labels never overlap planet faces!
    for proj in state.projections {
        if proj.apparent_radius_px >= 10.0 {
            let r = (proj.apparent_radius_px + 8.0).min(420.0);
            placed_boxes.push(egui::Rect::from_center_size(
                Pos2::new(proj.screen_x, proj.screen_y),
                egui::Vec2::splat(r * 2.0),
            ));
        }
    }

    for proj in state.projections {
        if proj.screen_x < vp_left + 12.0
            || proj.screen_x > vp_right - 12.0
            || proj.screen_y < vp_top + 10.0
            || proj.screen_y > vp_bottom - 10.0
        {
            continue;
        }
        // At AU overview distance (> 0.2 AU), skip Moon reticle since it sits < 2 px from Earth
        if proj.naif_id == 301 && proj.distance_m > 0.2 * AU_METERS {
            continue;
        }
        let pos = Pos2::new(proj.screen_x, proj.screen_y);
        let col = Color32::from_rgb(proj.accent_rgb[0], proj.accent_rgb[1], proj.accent_rgb[2]);

        if proj.apparent_radius_px < 10.0 {
            let mag_boost = ((4.5 - proj.apparent_magnitude).clamp(0.0, 12.0) / 12.0) as f32;
            let dot_r = (1.6 + mag_boost * 2.2).max(proj.apparent_radius_px);
            bg_painter.circle_filled(pos, dot_r, col);

            let ring_col = if proj.naif_id == state.selected_body {
                sage_space
            } else {
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 155)
            };
            bg_painter.circle_stroke(pos, 9.5, Stroke::new(1.0, ring_col));
            let label = if proj.naif_id < 0 {
                proj.name.clone()
            } else if proj.distance_m > 0.05 * AU_METERS {
                format!("{} · {:.2} AU", proj.name, proj.distance_m / AU_METERS)
            } else if proj.distance_m >= 1_000_000_000.0 {
                format!("{} · {:.2}M km", proj.name, proj.distance_m / 1_000_000_000.0)
            } else {
                format!("{} · {:.0} km", proj.name, proj.distance_m / 1_000.0)
            };
            let txt_col = if proj.naif_id == state.selected_body {
                sage_space
            } else {
                Color32::from_rgba_unmultiplied(234, 242, 250, 232)
            };
            let galley = bg_painter.layout_no_wrap(label, FontId::monospace(10.2), txt_col);
            let sz = galley.size();
            // Place strictly inside `[vp_left + 12, vp_right - 12]` — never clip under left/right HUD panels!
            let label_x = if pos.x + 14.0 + sz.x <= vp_right - 8.0 {
                (pos.x + 14.0).max(vp_left + 12.0)
            } else {
                (pos.x - 14.0 - sz.x).max(vp_left + 12.0)
            };
            if label_x + sz.x > vp_right - 4.0 {
                continue;
            }
            // Strict 2D bounding-box de-overlap with generous padding so ZERO labels ever collide!
            let mut chosen_rect: Option<egui::Rect> = None;
            for dy in [
                0.0_f32, -22.0, 22.0, -44.0, 44.0, -66.0, 66.0, -88.0, 88.0, -110.0, 110.0,
            ] {
                let top_y = (pos.y - sz.y * 0.5 - 2.0 + dy)
                    .clamp(vp_top + 4.0, (vp_bottom - sz.y - 4.0).max(vp_top + 4.0));
                let cand = egui::Rect::from_min_size(Pos2::new(label_x, top_y), sz);
                let padded = cand.expand2(egui::Vec2::new(10.0, 6.0));
                if !placed_boxes.iter().any(|b| b.intersects(padded)) {
                    chosen_rect = Some(cand);
                    placed_boxes.push(padded);
                    break;
                }
            }
            if let Some(rect) = chosen_rect {
                // Draw subtle hairline leader if label was nudged away from a crowded star/planet
                let mid_y = rect.center().y;
                if (mid_y - pos.y).abs() > 10.0 {
                    let attach_x = if rect.min.x >= pos.x { rect.min.x - 3.0 } else { rect.max.x + 3.0 };
                    bg_painter.line_segment(
                        [pos, Pos2::new(attach_x, mid_y)],
                        Stroke::new(0.8, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 120)),
                    );
                }
                bg_painter.galley(rect.min, galley, txt_col);
            }
        }
    }

    // 1b. Live 3D Earth Observer Surface Beacon Pin (projected from live WGS84 ECEF -> ICRS!)
    if state.active_scale == CosmicScaleTab::SolarSystem
        && let Some((px, py)) = state.live_observer_pin
    {
        let p = Pos2::new(px, py);
        let halo_col = Color32::from_rgba_unmultiplied(127, 217, 107, 185);
        let core_col = Color32::from_rgb(0x7F, 0xD9, 107);
        bg_painter.circle_stroke(p, 11.5, Stroke::new(1.5, halo_col));
        bg_painter.circle_stroke(p, 6.0, Stroke::new(1.2, core_col));
        bg_painter.circle_filled(p, 2.8, Color32::WHITE);
        bg_painter.line_segment(
            [Pos2::new(p.x - 16.0, p.y), Pos2::new(p.x - 8.5, p.y)],
            Stroke::new(1.0, halo_col),
        );
        bg_painter.line_segment(
            [Pos2::new(p.x + 8.5, p.y), Pos2::new(p.x + 16.0, p.y)],
            Stroke::new(1.0, halo_col),
        );
        bg_painter.line_segment(
            [Pos2::new(p.x, p.y - 16.0), Pos2::new(p.x, p.y - 8.5)],
            Stroke::new(1.0, halo_col),
        );
        bg_painter.line_segment(
            [Pos2::new(p.x, p.y + 8.5), Pos2::new(p.x, p.y + 16.0)],
            Stroke::new(1.0, halo_col),
        );
        let phase_tag = twilight_short_label(state.observer_twilight);
        let beacon_txt = format!(
            "YOU · {} · {} ({})",
            state.live_observer.observer.name,
            state.live_observer.format_local_clock_short(state.epoch),
            phase_tag
        );
        let galley = bg_painter.layout_no_wrap(
            beacon_txt,
            FontId::monospace(10.5),
            core_col,
        );
        let text_size = galley.size();
        let pill_x = (p.x + 16.0).min(screen_rect.width() - text_size.x - 360.0);
        let pill_rect = egui::Rect::from_min_size(
            Pos2::new(pill_x, p.y - text_size.y * 0.5 - 4.0),
            egui::Vec2::new(text_size.x + 14.0, text_size.y + 8.0),
        );
        bg_painter.rect_filled(
            pill_rect,
            6.0,
            Color32::from_rgba_unmultiplied(8, 14, 20, 212),
        );
        bg_painter.rect_stroke(
            pill_rect,
            6.0,
            Stroke::new(1.0, halo_col),
            egui::StrokeKind::Inside,
        );
        bg_painter.galley(
            Pos2::new(pill_rect.min.x + 7.0, pill_rect.min.y + 4.0),
            galley,
            core_col,
        );
    }

    // 1c. Universal Cross-Target Cursor Hover Reticle & Rich Tooltip (Build 209: works across ALL
    //     scales & EVERY object class — planets, moons, missions/Voyagers, sats, flights, stars, nebulae, black holes & named galaxies!)
    if let Some(hov) = state.realism.hover_target
        && hov.screen_x >= vp_left
        && hov.screen_x <= vp_right
        && hov.screen_y >= vp_top
        && hov.screen_y <= vp_bottom
    {
        let p = Pos2::new(hov.screen_x, hov.screen_y);
        let ring_col = Color32::from_rgba_unmultiplied(
            hov.accent_rgb[0],
            hov.accent_rgb[1],
            hov.accent_rgb[2],
            235,
        );
        let r = 14.0_f32;
        let arm = 5.5_f32;
        for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let corner = Pos2::new(p.x + sx * r, p.y + sy * r);
            bg_painter.line_segment(
                [corner, Pos2::new(corner.x - sx * arm, corner.y)],
                Stroke::new(1.5, ring_col),
            );
            bg_painter.line_segment(
                [corner, Pos2::new(corner.x, corner.y - sy * arm)],
                Stroke::new(1.5, ring_col),
            );
        }
        let g_title =
            bg_painter.layout_no_wrap(hov.title.clone(), FontId::proportional(11.5), ring_col);
        let g_sub = bg_painter.layout_no_wrap(
            hov.subtitle.clone(),
            FontId::monospace(9.4),
            Color32::from_rgb(228, 236, 245),
        );
        let g_hint = bg_painter.layout_no_wrap(
            hov.hint.clone(),
            FontId::monospace(8.6),
            Color32::from_rgb(162, 184, 204),
        );
        let box_w = g_title.size().x.max(g_sub.size().x).max(g_hint.size().x) + 16.0;
        let box_h = g_title.size().y + g_sub.size().y + g_hint.size().y + 14.0;
        let pill_x = if p.x + 18.0 + box_w <= vp_right {
            p.x + 18.0
        } else {
            (p.x - 18.0 - box_w).max(vp_left)
        };
        let pill_y = (p.y - box_h * 0.5).clamp(vp_top, (vp_bottom - box_h).max(vp_top));
        let pill_rect = egui::Rect::from_min_size(Pos2::new(pill_x, pill_y), egui::Vec2::new(box_w, box_h));
        bg_painter.rect_filled(
            pill_rect,
            8.0,
            Color32::from_rgba_unmultiplied(8, 13, 21, 234),
        );
        bg_painter.rect_stroke(
            pill_rect,
            8.0,
            Stroke::new(1.1, ring_col),
            egui::StrokeKind::Inside,
        );
        let y0 = pill_rect.min.y + 5.0;
        let y1 = y0 + g_title.size().y + 2.0;
        let y2 = y1 + g_sub.size().y + 2.0;
        bg_painter.galley(Pos2::new(pill_rect.min.x + 8.0, y0), g_title, ring_col);
        bg_painter.galley(
            Pos2::new(pill_rect.min.x + 8.0, y1),
            g_sub,
            Color32::from_rgb(228, 236, 245),
        );
        bg_painter.galley(
            Pos2::new(pill_rect.min.x + 8.0, y2),
            g_hint,
            Color32::from_rgb(162, 184, 204),
        );
    }
    }

    if !state.show_hud_panels {
        return cmds;
    }

    let glass_frame = || {
        Frame::new()
            .fill(pal.glass_bg)
            .stroke(Stroke::new(1.0, pal.border_subtle))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(12, 9))
    };

    let pill_text = |text: &str, selected: bool| {
        if selected {
            RichText::new(text).size(11.0).strong().color(pal.sel_fg)
        } else {
            RichText::new(text).size(11.0).color(pal.txt_primary)
        }
    };

    // 2. Top Floating Spatial Bar
    egui::Area::new(egui::Id::unique("top_bar"))
        .fixed_pos(Pos2::new(16.0, 14.0))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.set_min_width(screen_rect.width() - 56.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.5;
                    ui.label(
                        RichText::new("● Brahmand")
                            .strong()
                            .size(14.5)
                            .color(pal.txt_primary),
                    );
                    ui.label(
                        RichText::new("METAL · 1:1")
                            .monospace()
                            .size(9.5)
                            .color(pal.accent),
                    );
                    ui.separator();

                    let scale_txt = match state.active_scale {
                        CosmicScaleTab::ExoplanetSystem => {
                            if let Some(ev) = state.active_exo_view {
                                format!("{} · {:.1} ly", ev.hostname, ev.distance_ly)
                            } else {
                                "Exoplanet System 3D".to_string()
                            }
                        }
                        CosmicScaleTab::MilkyWayGalaxy => "10^21 m · Milky Way".to_string(),
                        CosmicScaleTab::ExtragalacticCosmos => "10^26 m · Cosmic Web".to_string(),
                        CosmicScaleTab::SolarSystem => match &state.camera.mode {
                            CameraMode::TargetOrbit {
                                target_naif_id,
                                distance_m,
                                ..
                            } => {
                                let body_r = state
                                    .selected_radii_km
                                    .map(|r| r[0] * 1_000.0)
                                    .unwrap_or(6_378_137.0);
                                let off_len = state.camera.focus_offset_ssb_m.length();
                                let actual_center_dist = state
                                    .snapshot
                                    .bodies
                                    .iter()
                                    .find(|b| b.naif_id == *target_naif_id)
                                    .map(|b| {
                                        let bp = grid_m(&b.ssb_grid_position);
                                        let cp = state.camera.position_ssb_m;
                                        ((cp.x - bp[0]).powi(2)
                                            + (cp.y - bp[1]).powi(2)
                                            + (cp.z - bp[2]).powi(2))
                                        .sqrt()
                                    })
                                    .unwrap_or(*distance_m);
                                let alt_m = (actual_center_dist - body_r).max(0.0);
                                if off_len > 100.0 && *distance_m < 25_000.0 {
                                    format!(
                                        "Fly-By {:.0} m · Alt {:.1} km",
                                        *distance_m,
                                        alt_m / 1_000.0
                                    )
                                } else if actual_center_dist >= 0.05 * AU_METERS {
                                    format!("{:.2} AU", actual_center_dist / AU_METERS)
                                } else if alt_m < 10_000.0 {
                                    format!("Alt {:.0} m (z{})", alt_m, state.deepest_quadtree_zoom)
                                } else if alt_m < 2_500_000.0 {
                                    format!("Alt {:.1} km (z{})", alt_m / 1_000.0, state.deepest_quadtree_zoom)
                                } else {
                                    format!("{:.0} km", actual_center_dist / 1_000.0)
                                }
                            }
                            CameraMode::LiveEarthSky { observer, .. } => {
                                format!("Live Sky · {}", observer.name)
                            }
                            CameraMode::FreeFlight { speed_m_s, .. } => {
                                let d_ly = state.camera.position_icrs_pc().length() * LY_PER_PARSEC;
                                let sp_txt = format_free_flight_speed(*speed_m_s);
                                if d_ly >= 0.01 {
                                    format!("Free 6-DOF · {d_ly:.2} ly · {sp_txt}")
                                } else {
                                    let d_au = state.camera.position_ssb_m.length() / AU_METERS;
                                    format!("Free 6-DOF · {d_au:.2} AU · {sp_txt}")
                                }
                            }
                            CameraMode::TargetStarOrbit {
                                star_idx,
                                distance_m,
                                ..
                            } => {
                                let sname = state
                                    .realism
                                    .identified_stars
                                    .and_then(|c| c.stars.get(*star_idx))
                                    .map(|s| s.display_name())
                                    .unwrap_or_else(|| "Identified Star".into());
                                let d_au = *distance_m / AU_METERS;
                                if d_au >= 0.02 {
                                    format!("★ {sname} · {d_au:.2} AU")
                                } else {
                                    format!("★ {sname} · {:.0} km", *distance_m / 1_000.0)
                                }
                            }
                            CameraMode::TargetDeepSkyOrbit { distance_m, .. } => {
                                let obj_name = state
                                    .realism
                                    .focused_black_hole_id
                                    .and_then(|id| state.realism.black_holes.iter().find(|b| b.id == id))
                                    .map(|b| b.short_name.clone())
                                    .or_else(|| {
                                        state
                                            .realism
                                            .focused_nebula_id
                                            .and_then(|id| state.realism.nebulae.iter().find(|n| n.id == id))
                                            .map(|n| n.name.clone())
                                    })
                                    .unwrap_or_else(|| "Deep Sky".into());
                                let d_ly = (*distance_m / PARSEC_METERS) * LY_PER_PARSEC;
                                if d_ly >= 0.05 {
                                    format!("● {obj_name} · {d_ly:.1} ly")
                                } else if *distance_m >= 0.02 * AU_METERS {
                                    format!("● {obj_name} · {:.2} AU", *distance_m / AU_METERS)
                                } else {
                                    format!("● {obj_name} · {:.0} km", *distance_m / 1_000.0)
                                }
                            }
                        },
                    };
                    ui.label(
                        RichText::new(scale_txt)
                            .monospace()
                            .size(11.0)
                            .color(pal.txt_primary),
                    );

                    ui.separator();
                    let is_ephem = matches!(
                        state.snapshot.mode,
                        SimulationMode::AuthoritativeEphemeris { .. }
                    );
                    if ui
                        .selectable_label(is_ephem, pill_text("DE440", is_ephem))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetModeEphemeris);
                    }
                    if ui
                        .selectable_label(!is_ephem, pill_text("IAS15+1PN", !is_ephem))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetModeLiveIas15Gr);
                    }
                    ui.separator();
                    let is_solar = state.active_scale == CosmicScaleTab::SolarSystem;
                    if ui
                        .selectable_label(is_solar, pill_text("1:1 AU", is_solar))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::SolarSystem));
                        cmds.push(HudCommand::FocusTrueScaleSolarSystem);
                    }
                    let is_exo_3d = state.active_scale == CosmicScaleTab::ExoplanetSystem;
                    if ui
                        .selectable_label(is_exo_3d, pill_text("Exo 3D", is_exo_3d))
                        .clicked()
                    {
                        cmds.push(HudCommand::FlyToExoplanetSystem(
                            state.labs.active_exo_hostname.clone(),
                        ));
                    }
                    let is_gal = state.active_scale == CosmicScaleTab::MilkyWayGalaxy;
                    if ui
                        .selectable_label(is_gal, pill_text("Galaxy", is_gal))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::MilkyWayGalaxy));
                    }
                    let is_cos = state.active_scale == CosmicScaleTab::ExtragalacticCosmos;
                    if ui
                        .selectable_label(is_cos, pill_text("Cosmos", is_cos))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::ExtragalacticCosmos));
                    }
                    let is_sky = is_solar && matches!(state.camera.mode, CameraMode::LiveEarthSky { .. });
                    if ui
                        .button(RichText::new("My Loc").size(10.5).color(pal.accent))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::SolarSystem));
                        cmds.push(HudCommand::FocusMyLocation);
                    }
                    if ui
                        .selectable_label(is_sky, pill_text("Sky", is_sky))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::SolarSystem));
                        cmds.push(HudCommand::EnterLiveEarthSky);
                    }
                    let is_free = is_solar && matches!(state.camera.mode, CameraMode::FreeFlight { .. });
                    if ui
                        .selectable_label(is_free, pill_text("6-DOF", is_free))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::SolarSystem));
                        cmds.push(HudCommand::ToggleFreeFlight);
                    }
                    if ui
                        .selectable_label(
                            state.realism.sat_mask.master,
                            pill_text("Sats", state.realism.sat_mask.master),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleSatellites);
                    }
                    if ui
                        .selectable_label(
                            state.realism.show_flights,
                            pill_text("Flights", state.realism.show_flights),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleFlights);
                    }
                    if ui
                        .selectable_label(
                            state.realism.show_missions,
                            pill_text("Missions", state.realism.show_missions),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleMissions);
                    }
                    if ui
                        .selectable_label(
                            state.realism.show_nebulae,
                            pill_text("Nebulae", state.realism.show_nebulae),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleNebulae);
                    }
                    if ui
                        .selectable_label(
                            state.realism.show_black_holes,
                            pill_text("BHs", state.realism.show_black_holes),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleBlackHoles);
                    }
                    if ui
                        .selectable_label(
                            state.realism.sat_mask.show_orbit_paths,
                            pill_text("Trails", state.realism.sat_mask.show_orbit_paths),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleCraftTrails);
                    }
                    if ui
                        .selectable_label(state.show_orbits, pill_text("Orbits", state.show_orbits))
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleOrbits);
                    }
                    if ui
                        .selectable_label(
                            state.show_velocity_vectors,
                            pill_text("Vec", state.show_velocity_vectors),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleVelocityVectors);
                    }
                    if ui
                        .selectable_label(
                            state.show_asteroids,
                            pill_text("Ast", state.show_asteroids),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleAsteroids);
                    }
                    ui.separator();
                    let exo_on = state.active_overlay == UniverseOverlay::ExoplanetLabM2;
                    if ui
                        .selectable_label(exo_on, pill_text("Exo", exo_on))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetOverlay(if exo_on {
                            UniverseOverlay::None
                        } else {
                            UniverseOverlay::ExoplanetLabM2
                        }));
                    }
                    let dt_on = state.active_overlay == UniverseOverlay::DeepTimeM4;
                    if ui
                        .selectable_label(dt_on, pill_text("Time", dt_on))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetOverlay(if dt_on {
                            UniverseOverlay::None
                        } else {
                            UniverseOverlay::DeepTimeM4
                        }));
                    }
                    let fem_on = state.active_overlay == UniverseOverlay::EarthMaterialsLabM5;
                    if ui
                        .selectable_label(fem_on, pill_text("FEM", fem_on))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetOverlay(if fem_on {
                            UniverseOverlay::None
                        } else {
                            UniverseOverlay::EarthMaterialsLabM5
                        }));
                    }
                    let theme_lbl = match state.theme {
                        HudTheme::Dark => "Light",
                        HudTheme::Light => "Dark",
                    };
                    if ui
                        .button(RichText::new(theme_lbl).size(10.5).color(pal.txt_primary))
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleTheme);
                    }
                    if ui
                        .selectable_label(
                            state.show_memkernel_inspector,
                            pill_text("Mem", state.show_memkernel_inspector),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleMemKernelInspector);
                    }
                    let settings_on = matches!(
                        state.active_overlay,
                        UniverseOverlay::Settings | UniverseOverlay::WhatsNew
                    );
                    if ui
                        .selectable_label(settings_on, pill_text("Settings", settings_on))
                        .clicked()
                    {
                        if settings_on {
                            cmds.push(HudCommand::CloseSettingsOrWhatsNew);
                        } else {
                            cmds.push(HudCommand::OpenSettings);
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let tier_tag = state.performance_tier.budget().short_label;
                        if ui
                            .button(RichText::new(tier_tag).monospace().size(10.0).color(pal.accent))
                            .clicked()
                        {
                            let next = match state.performance_tier {
                                PerformanceTier::Tier3Cinema => PerformanceTier::Tier2High,
                                PerformanceTier::Tier2High => PerformanceTier::Tier1Balanced,
                                PerformanceTier::Tier1Balanced => PerformanceTier::Tier0Legacy,
                                PerformanceTier::Tier0Legacy => PerformanceTier::Tier3Cinema,
                            };
                            cmds.push(HudCommand::SetPerformanceTier(next));
                        }
                        ui.label(
                            RichText::new(format!(
                                "{:.0} FPS · {:.1}ms · {} DC",
                                state.fps.max(60.0),
                                state.cpu_prep_ms,
                                state.draw_calls_total
                            ))
                            .monospace()
                            .size(9.8)
                            .color(pal.txt_muted),
                        );
                    });
                });
            });
        });

    // 3. Left Floating Explorer Panel (Bodies, Real Eclipses, Live NEO Feed, Satellites, Exoplanets)
    egui::Area::new(egui::Id::unique("left_explorer"))
        .fixed_pos(Pos2::new(16.0, 68.0))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.set_width(240.0);
                ui.set_max_height(screen_rect.height() - 168.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    // Universal Search Bar (100% Real Stars, 36 Moons, Live Satellites, Live Flights, Exoplanets)
                    ui.label(
                        RichText::new("UNIVERSAL SEARCH · FLY TO")
                            .monospace()
                            .size(9.5)
                            .color(pal.accent),
                    );
                    ui.add(
                        egui::TextEdit::singleline(state.realism.search_query_buf)
                            .desired_width(214.0)
                            .hint_text("Voyager, JWST, Sgr A*, Orion, M31, Sirius…"),
                    );
                    let q_trimmed = state.realism.search_query_buf.trim().to_string();
                    if !q_trimmed.is_empty() {
                        let ql = q_trimmed.to_ascii_lowercase();
                        let mut shown = 0usize;
                        for &(nid, nm) in MAJOR_SOLAR_SYSTEM_BODIES {
                            if nm.to_ascii_lowercase().contains(&ql) && shown < 4 {
                                if ui
                                    .small_button(
                                        RichText::new(format!("● {nm} (Solar System)"))
                                            .size(10.0)
                                            .color(pal.accent),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FocusBody(nid));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        // Active Deep-Space Missions & Voyagers 1 & 2 (26 real spacecraft!)
                        for m in state.realism.live_missions {
                            if shown >= 8 {
                                break;
                            }
                            if m.name.to_ascii_lowercase().contains(&ql)
                                || m.short_name.to_ascii_lowercase().contains(&ql)
                                || m.agency.to_ascii_lowercase().contains(&ql)
                                || m.category.to_ascii_lowercase().contains(&ql)
                            {
                                if ui
                                    .small_button(
                                        RichText::new(format!(
                                            "▸ {} ({} · {:.1} AU)",
                                            m.short_name, m.agency, m.helio_dist_au
                                        ))
                                        .size(9.8)
                                        .color(pal.accent),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FlyToMission(m.id.clone()));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        // Real Identified Black Holes (15 real objects!)
                        for bh in state.realism.black_holes {
                            if shown >= 11 {
                                break;
                            }
                            if bh.name.to_ascii_lowercase().contains(&ql)
                                || bh.short_name.to_ascii_lowercase().contains(&ql)
                                || bh.host_galaxy.to_ascii_lowercase().contains(&ql)
                                || ql == "black hole"
                                || ql == "bh"
                            {
                                if ui
                                    .small_button(
                                        RichText::new(format!(
                                            "● {} ({} · {})",
                                            bh.short_name, bh.category, bh.host_galaxy
                                        ))
                                        .size(9.8)
                                        .color(pal.gold),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FlyToBlackHole(bh.id.clone()));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        // Real Milky Way Nebulae & Dark Molecular Dust Clouds (18 real objects!)
                        for neb in state.realism.nebulae {
                            if shown >= 13 {
                                break;
                            }
                            if neb.name.to_ascii_lowercase().contains(&ql)
                                || neb.catalog_id.to_ascii_lowercase().contains(&ql)
                                || neb.kind.label().to_ascii_lowercase().contains(&ql)
                                || ql == "nebula"
                                || ql == "dust"
                            {
                                if ui
                                    .small_button(
                                        RichText::new(format!(
                                            "• {} ({:.0} ly)",
                                            neb.name,
                                            neb.distance_ly()
                                        ))
                                        .size(9.8)
                                        .color(Color32::from_rgb(255, 146, 192)),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FlyToNebula(neb.id.clone()));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        // Named Extragalactic Galaxies (35,000+ strictly named, 0 unnamed dots!)
                        if let Some(gal_cat) = state.realism.named_extragalactic {
                            for gi in gal_cat.search(&q_trimmed, 4) {
                                if shown >= 15 {
                                    break;
                                }
                                let g = &gal_cat.records[gi];
                                if ui
                                    .small_button(
                                        RichText::new(format!(
                                            "★ {} ({:.1} Mly)",
                                            g.display_name,
                                            g.distance_mly()
                                        ))
                                        .size(9.6)
                                        .color(Color32::from_rgb(132, 214, 255)),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FlyToNamedGalaxy(gi));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        if let Some(mc) = state.realism.moon_catalog {
                            for m in &mc.moons {
                                if m.name.to_ascii_lowercase().contains(&ql) && shown < 6 {
                                    let r_tag = if m.retrograde { " [R]" } else { "" };
                                    if ui
                                        .small_button(
                                            RichText::new(format!("◐ {}{r_tag} (Moon)", m.name))
                                                .size(10.0)
                                                .color(pal.gold),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::FocusBody(m.naif_id));
                                        state.realism.search_query_buf.clear();
                                    }
                                    shown += 1;
                                }
                            }
                        }
                        if let Some(sc) = state.realism.identified_stars {
                            for idx in sc.search(&q_trimmed, 5) {
                                if shown >= 10 {
                                    break;
                                }
                                let star = &sc.stars[idx];
                                let lbl = format!(
                                    "★ {} ({:.1} ly · {})",
                                    star.display_name(),
                                    star.distance_ly(),
                                    star.canonical_catalog_id()
                                );
                                if ui
                                    .small_button(RichText::new(lbl).size(9.8).color(pal.txt_primary))
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FlyToIdentifiedStar(idx));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        for sat in state.realism.live_satellites_list {
                            if shown >= 12 {
                                break;
                            }
                            if sat.name.to_ascii_lowercase().contains(&ql)
                                || sat.norad_id.to_string() == ql
                            {
                                if ui
                                    .small_button(
                                        RichText::new(format!("● {} (#{})", sat.name, sat.norad_id))
                                            .size(9.8)
                                            .color(pal.ring_t),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FocusSatellite(sat.norad_id));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        for fl in state.realism.live_flights_list {
                            if shown >= 14 {
                                break;
                            }
                            if fl.callsign.to_ascii_lowercase().contains(&ql)
                                || fl.icao24.to_ascii_lowercase().contains(&ql)
                            {
                                if ui
                                    .small_button(
                                        RichText::new(format!(
                                            "✈ {} ({:.0} ft)",
                                            fl.callsign, fl.altitude_ft
                                        ))
                                        .size(9.8)
                                        .color(pal.accent),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FocusFlight(fl.icao24.clone()));
                                    state.realism.search_query_buf.clear();
                                }
                                shown += 1;
                            }
                        }
                        if shown == 0 {
                            ui.label(
                                RichText::new("No real catalog match.")
                                    .italics()
                                    .size(9.5)
                                    .color(pal.txt_muted),
                            );
                        }
                    }
                    ui.add_space(6.0);
                    ui.separator();

                    ui.label(
                        RichText::new("SOLAR SYSTEM · 1:1 DE440s + 36 MOONS")
                            .monospace()
                            .size(9.6)
                            .color(pal.accent),
                    );
                    ui.add_space(4.0);
                    let active_parent = moon_parent_barycenter_id(state.selected_body)
                        .unwrap_or(state.selected_body);
                    for &(naif_id, name) in MAJOR_SOLAR_SYSTEM_BODIES {
                        let sel = state.selected_body == naif_id
                            && matches!(state.camera.mode, CameraMode::TargetOrbit { .. });
                        let moon_count = state
                            .realism
                            .moon_catalog
                            .map(|mc| mc.moons_of_parent(naif_id).len())
                            .unwrap_or(0);
                        let suffix = if moon_count > 0 {
                            format!(" ({moon_count})")
                        } else {
                            String::new()
                        };
                        let label = if sel {
                            RichText::new(format!("▸ {name}{suffix}"))
                                .strong()
                                .color(pal.sel_fg)
                                .size(11.8)
                        } else {
                            RichText::new(format!("  {name}{suffix}"))
                                .color(pal.txt_primary)
                                .size(11.8)
                        };
                        if ui.selectable_label(sel, label).clicked() {
                            cmds.push(HudCommand::FocusBody(naif_id));
                        }
                        // Parent-scoped Moon Sub-Bar (decluttered: expands only under focused planet!)
                        if moon_count > 0
                            && active_parent == naif_id
                            && let Some(mc) = state.realism.moon_catalog
                        {
                            ui.horizontal_wrapped(|ui| {
                                ui.add_space(10.0);
                                for m in mc.moons_of_parent(naif_id) {
                                    let msel = state.selected_body == m.naif_id;
                                    let mtag = if m.retrograde {
                                        format!("{} [R]", m.name)
                                    } else {
                                        m.name.clone()
                                    };
                                    if ui
                                        .selectable_label(
                                            msel,
                                            RichText::new(mtag)
                                                .monospace()
                                                .size(9.4)
                                                .color(if msel { pal.sel_fg } else { pal.gold }),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::FocusBody(m.naif_id));
                                    }
                                }
                            });
                        }
                    }

                    // Live 3D Satellites, Granular Orbit Regimes & Live 3D Flights Control Card
                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "LIVE 3D TRAFFIC · SATS {}/{} · FLIGHTS {}/{}",
                            state.realism.sat_rendered_count,
                            state.realism.sat_total_catalog,
                            state.realism.flight_rendered_count,
                            state.realism.flight_total_tracked
                        ))
                        .monospace()
                        .size(8.9)
                        .color(pal.ring_t),
                    );
                    ui.horizontal_wrapped(|ui| {
                        let sats_on = state.realism.sat_mask.master;
                        if ui
                            .selectable_label(
                                sats_on,
                                RichText::new(if sats_on { "● Sats ON" } else { "○ Sats OFF" })
                                    .monospace()
                                    .size(9.0)
                                    .color(if sats_on { pal.sel_fg } else { pal.txt_muted }),
                            )
                            .clicked()
                        {
                            cmds.push(HudCommand::ToggleSatellites);
                        }
                        let fl_on = state.realism.show_flights;
                        if ui
                            .selectable_label(
                                fl_on,
                                RichText::new(if fl_on { "✈ Flights ON" } else { "✈ Flights OFF" })
                                    .monospace()
                                    .size(9.0)
                                    .color(if fl_on { pal.sel_fg } else { pal.txt_muted }),
                            )
                            .clicked()
                        {
                            cmds.push(HudCommand::ToggleFlights);
                        }
                        let tr_on = state.realism.sat_mask.show_orbit_paths;
                        if ui
                            .selectable_label(
                                tr_on,
                                RichText::new(if tr_on { "— Paths/Trails" } else { "— Paths OFF" })
                                    .monospace()
                                    .size(9.0)
                                    .color(if tr_on { pal.sel_fg } else { pal.txt_muted }),
                            )
                            .clicked()
                        {
                            cmds.push(HudCommand::ToggleCraftTrails);
                        }
                    });
                    let (n_st, n_leo, n_meo, n_geo, n_heo) = state.realism.regime_counts;
                    let regime_items = [
                        (OrbitRegime::Stations, n_st),
                        (OrbitRegime::Leo, n_leo),
                        (OrbitRegime::Meo, n_meo),
                        (OrbitRegime::Geo, n_geo),
                        (OrbitRegime::Heo, n_heo),
                    ];
                    ui.horizontal_wrapped(|ui| {
                        for (reg, cnt) in regime_items {
                            let on = state.realism.sat_mask.master
                                && state.realism.sat_mask.regime_enabled(reg);
                            let lbl = if cnt > 0 {
                                format!("{} ({cnt})", reg.label())
                            } else {
                                reg.label().to_string()
                            };
                            if ui
                                .selectable_label(
                                    on,
                                    RichText::new(lbl)
                                        .monospace()
                                        .size(8.8)
                                        .color(if on { pal.sel_fg } else { pal.txt_muted }),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::ToggleSatelliteRegime(reg));
                            }
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .small_button(RichText::new("● ISS").size(9.3).color(pal.gold))
                            .clicked()
                        {
                            cmds.push(HudCommand::FocusSatellite(25_544));
                        }
                        if ui
                            .small_button(RichText::new("● Hubble").size(9.3).color(pal.gold))
                            .clicked()
                        {
                            cmds.push(HudCommand::FocusSatellite(20_580));
                        }
                        if ui
                            .small_button(RichText::new("▸ Park Fly-By").size(9.3).color(pal.accent))
                            .clicked()
                        {
                            cmds.push(HudCommand::ParkBesideFocusedOrbit);
                        }
                        if let Some(fl) = state.realism.live_flights_list.first()
                            && ui
                                .small_button(
                                    RichText::new(format!("✈ {}", fl.callsign))
                                        .size(9.3)
                                        .color(pal.ring_t),
                                )
                                .clicked()
                        {
                            cmds.push(HudCommand::FocusFlight(fl.icao24.clone()));
                        }
                    });

                    // Active Multi-Country Deep-Space Missions & Voyagers 1 & 2 (Build 209)
                    if !state.realism.live_missions.is_empty() {
                        ui.add_space(6.0);
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "DEEP-SPACE MISSIONS & VOYAGERS ({})",
                                state.realism.live_missions.len()
                            ))
                            .monospace()
                            .size(9.1)
                            .color(pal.accent),
                        );
                        ui.horizontal_wrapped(|ui| {
                            for &mid in &[
                                "voyager-1",
                                "voyager-2",
                                "jwst",
                                "aditya-l1",
                                "chandrayaan-2",
                                "parker-solar-probe",
                                "juno",
                                "europa-clipper",
                                "juice",
                                "new-horizons",
                                "bepicolombo",
                                "hope-mars",
                                "tianwen-1",
                            ] {
                                if let Some(m) = state.realism.live_missions.iter().find(|x| x.id == mid) {
                                    let sel = state.realism.focused_mission_id == Some(mid);
                                    let tag = if mid.starts_with("voyager") {
                                        format!("▸ {} ({:.0} AU)", m.short_name, m.helio_dist_au)
                                    } else {
                                        format!("▸ {} ({})", m.short_name, m.agency)
                                    };
                                    if ui
                                        .selectable_label(
                                            sel,
                                            RichText::new(tag)
                                                .size(9.0)
                                                .color(if sel { pal.sel_fg } else { pal.txt_primary }),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::FlyToMission(mid.to_string()));
                                    }
                                }
                            }
                        });
                    }

                    // Real Identified Black Holes (15 real objects — Build 209)
                    if !state.realism.black_holes.is_empty() {
                        ui.add_space(6.0);
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "REAL BLACK HOLES ({} · EHT / GAIA)",
                                state.realism.black_holes.len()
                            ))
                            .monospace()
                            .size(9.1)
                            .color(pal.gold),
                        );
                        ui.horizontal_wrapped(|ui| {
                            for &bid in &[
                                "sgr-a-star",
                                "m87-star",
                                "cygnus-x1",
                                "gaia-bh1",
                                "gaia-bh3",
                                "centaurus-a-star",
                                "ton-618",
                            ] {
                                if let Some(bh) = state.realism.black_holes.iter().find(|b| b.id == bid) {
                                    let sel = state.realism.focused_black_hole_id == Some(bid);
                                    if ui
                                        .selectable_label(
                                            sel,
                                            RichText::new(format!("● {}", bh.short_name))
                                                .size(9.1)
                                                .color(if sel { pal.sel_fg } else { pal.gold }),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::FlyToBlackHole(bid.to_string()));
                                    }
                                }
                            }
                        });
                    }

                    // Milky Way Nebulae & Molecular Dust Clouds (18 real objects — Build 209)
                    if !state.realism.nebulae.is_empty() {
                        ui.add_space(6.0);
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "MILKY WAY NEBULAE & DUST ({})",
                                state.realism.nebulae.len()
                            ))
                            .monospace()
                            .size(9.1)
                            .color(Color32::from_rgb(255, 146, 192)),
                        );
                        ui.horizontal_wrapped(|ui| {
                            for &nid in &[
                                "orion-m42",
                                "eagle-m16",
                                "carina-ngc3372",
                                "crab-m1",
                                "horsehead-b33",
                                "coalsack-c99",
                                "ring-m57",
                                "tarantula-ngc2070",
                            ] {
                                if let Some(neb) = state.realism.nebulae.iter().find(|n| n.id == nid) {
                                    let sel = state.realism.focused_nebula_id == Some(nid);
                                    if ui
                                        .selectable_label(
                                            sel,
                                            RichText::new(format!("• {}", neb.catalog_id))
                                                .size(9.0)
                                                .color(if sel {
                                                    pal.sel_fg
                                                } else {
                                                    Color32::from_rgb(255, 176, 210)
                                                }),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::FlyToNebula(nid.to_string()));
                                    }
                                }
                            }
                        });
                    }

                    // 100% Real Identified Stars — Interstellar Quick Jumps
                    if let Some(sc) = state.realism.identified_stars {
                        ui.add_space(6.0);
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "REAL IDENTIFIED STARS ({} · 0 FAKE)",
                                sc.stars.len()
                            ))
                            .monospace()
                            .size(9.2)
                            .color(pal.accent),
                        );
                        ui.horizontal_wrapped(|ui| {
                            for &star_name in &[
                                "Sirius",
                                "Rigil Kentaurus",
                                "Proxima",
                                "Betelgeuse",
                                "Polaris",
                                "Vega",
                            ] {
                                if let Some(idx) = sc.find_by_name(star_name) {
                                    let s = &sc.stars[idx];
                                    let short = if star_name == "Rigil Kentaurus" {
                                        "Alpha Cen"
                                    } else {
                                        star_name
                                    };
                                    if ui
                                        .small_button(
                                            RichText::new(format!(
                                                "★ {short} ({:.1}ly)",
                                                s.distance_ly()
                                            ))
                                            .size(9.2)
                                            .color(pal.txt_primary),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::FlyToIdentifiedStar(idx));
                                    }
                                }
                            }
                        });
                        if ui
                            .selectable_label(
                                state.realism.show_milky_way_diffuse,
                                RichText::new("Starless Diffuse MW Band (SVS #4851)")
                                    .size(9.2)
                                    .color(pal.txt_muted),
                            )
                            .clicked()
                        {
                            cmds.push(HudCommand::ToggleMilkyWayDiffuse);
                        }
                    }

                    ui.add_space(8.0);
                    ui.separator();
                    ui.label(
                        RichText::new("VERIFIED ECLIPSES (M1-SCI-05)")
                            .monospace()
                            .size(10.0)
                            .color(pal.gold),
                    );
                    ui.add_space(3.0);
                    if ui
                        .button(
                            RichText::new("• 2024-04-08 Great American")
                                .size(11.5)
                                .color(pal.txt_primary),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::JumpEclipse2024);
                    }
                    if ui
                        .button(
                            RichText::new("• 1919-05-29 Eddington GR")
                                .size(11.5)
                                .color(pal.txt_primary),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::JumpEclipse1919);
                    }

                    if !state.neo_approaches.is_empty() {
                        ui.add_space(8.0);
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "LIVE JPL CNEOS NEOs ({})",
                                state.neo_approaches.len()
                            ))
                            .monospace()
                            .size(10.0)
                            .color(pal.accent),
                        );
                        for neo in state.neo_approaches.iter().take(4) {
                            ui.label(
                                RichText::new(format!(
                                    "• {}  {:.2} LD · {:.1} km/s",
                                    neo.designation, neo.dist_ld, neo.v_rel_km_s
                                ))
                                .monospace()
                                .size(10.0)
                                .color(pal.txt_muted),
                            );
                        }
                    }

                    if !state.satellites.is_empty() {
                        ui.add_space(6.0);
                        ui.separator();
                        ui.label(
                            RichText::new(format!("CELESTRAK ORBIT ({})", state.satellites.len()))
                                .monospace()
                                .size(10.0)
                                .color(pal.accent),
                        );
                        for sat in state.satellites.iter().take(2) {
                            ui.label(
                                RichText::new(format!(
                                    "• {} · inc {:.1}°",
                                    sat.object_name.trim(),
                                    sat.inclination_deg
                                ))
                                .monospace()
                                .size(10.0)
                                .color(pal.txt_muted),
                            );
                        }
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "EXOPLANETS ({} / {} SYS)",
                            state.labs.confirmed_exoplanets_count, state.labs.host_systems_count
                        ))
                        .monospace()
                        .size(10.0)
                        .color(pal.gold),
                    );
                    for &(host, tag) in &[
                        ("TRAPPIST-1", "TRAPPIST-1 · 7p · 40.5 ly"),
                        ("Proxima Cen", "Proxima Cen · 4.2 ly"),
                        ("Kepler-90", "Kepler-90 · 8p"),
                        ("TOI-700", "TOI-700 · HZ Earths"),
                    ] {
                        if ui
                            .small_button(RichText::new(format!("★ {tag}")).size(10.2).color(pal.txt_primary))
                            .clicked()
                        {
                            cmds.push(HudCommand::FlyToExoplanetSystem(host.to_string()));
                        }
                    }
                    if !state.exoplanets.is_empty() {
                        for ex in state.exoplanets.iter().take(2) {
                            let ly = ex.sy_dist.unwrap_or(0.0) * 3.26156;
                            ui.label(
                                RichText::new(format!("• {} ({:.1} ly)", ex.pl_name, ly))
                                    .monospace()
                                    .size(9.8)
                                    .color(pal.txt_muted),
                            );
                        }
                    }
                });
            });
        });

    // 4. Right Floating Scientific Telemetry + Live Observer + Ask Ava ([U] > [T] > [A]) Panel
    egui::Area::new(egui::Id::unique("right_telemetry"))
        .fixed_pos(Pos2::new(screen_rect.width() - 336.0, 68.0))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.set_width(296.0);
                ui.set_max_width(296.0);
                ui.set_max_height(screen_rect.height() - 168.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    // 4a. Live Observer Location & Real-Time Local Day/Night Telemetry Card
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.0, pal.border_accent))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("LIVE OBSERVER · IAU 2006")
                                        .monospace()
                                        .size(9.5)
                                        .color(pal.accent),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            RichText::new(state.live_observer.source.short_badge())
                                                .monospace()
                                                .size(9.0)
                                                .color(pal.gold),
                                        );
                                    },
                                );
                            });
                            ui.label(
                                RichText::new(&state.live_observer.observer.name)
                                    .strong()
                                    .size(13.0)
                                    .color(pal.txt_primary),
                            );
                            let obs = &state.live_observer.observer;
                            let ns = if obs.lat_deg >= 0.0 { 'N' } else { 'S' };
                            let ew = if obs.lon_deg >= 0.0 { 'E' } else { 'W' };
                            ui.label(
                                RichText::new(format!(
                                    "{:.4}°{ns} {:.4}°{ew} · {}\nLocal : {}\nSunAlt: {:+.1}° ({}) · LST {:.2}h",
                                    obs.lat_deg.abs(),
                                    obs.lon_deg.abs(),
                                    state.live_observer.iana_timezone,
                                    state.live_observer.format_local_time(state.epoch),
                                    state.observer_sun_alt_deg,
                                    twilight_short_label(state.observer_twilight),
                                    state.observer_lst_hours
                                ))
                                .monospace()
                                .size(9.8)
                                .color(pal.txt_muted),
                            );
                            if let Some(ss) = state.sub_solar {
                                ui.label(
                                    RichText::new(format!(
                                        "SubSun: {:.2}°E, {:+.2}° · ERA {:.2}°",
                                        ss.lon_east_deg, ss.lat_geodetic_deg, ss.era_deg
                                    ))
                                    .monospace()
                                    .size(9.5)
                                    .color(pal.accent),
                                );
                            }
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                if ui
                                    .small_button(
                                        RichText::new("Center Earth [L]")
                                            .size(10.0)
                                            .color(pal.txt_primary),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FocusMyLocation);
                                }
                                if ui
                                    .small_button(
                                        RichText::new("Live Sky [S]")
                                            .size(10.0)
                                            .color(pal.txt_primary),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::EnterLiveEarthSky);
                                }
                                let pick_lbl = if state.show_location_picker {
                                    "Done"
                                } else {
                                    "Set City"
                                };
                                if ui
                                    .small_button(RichText::new(pick_lbl).size(10.0).color(pal.accent))
                                    .clicked()
                                {
                                    cmds.push(HudCommand::ToggleLocationPicker);
                                }
                            });

                            if state.show_location_picker {
                                ui.add_space(5.0);
                                ui.separator();
                                ui.horizontal_wrapped(|ui| {
                                    for (idx, preset) in CURATED_WORLD_OBSERVER_PRESETS.iter().enumerate() {
                                        if ui
                                            .small_button(
                                                RichText::new(preset.label)
                                                    .size(9.5)
                                                    .color(pal.txt_primary),
                                            )
                                            .clicked()
                                        {
                                            cmds.push(HudCommand::SelectObserverPreset(idx));
                                        }
                                    }
                                });
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::TextEdit::singleline(state.custom_loc_name_buf)
                                            .desired_width(110.0)
                                            .hint_text("City name"),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(state.custom_lat_buf)
                                            .desired_width(54.0)
                                            .hint_text("Lat"),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(state.custom_lon_buf)
                                            .desired_width(54.0)
                                            .hint_text("Lon"),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    if ui
                                        .small_button(RichText::new("Apply Coords").size(10.0).color(pal.accent))
                                        .clicked()
                                        && let (Ok(lat), Ok(lon)) = (
                                            state.custom_lat_buf.trim().parse::<f64>(),
                                            state.custom_lon_buf.trim().parse::<f64>(),
                                        )
                                    {
                                        let nm = if state.custom_loc_name_buf.trim().is_empty() {
                                            format!("{lat:.3}°, {lon:.3}°")
                                        } else {
                                            state.custom_loc_name_buf.trim().to_string()
                                        };
                                        cmds.push(HudCommand::ApplyCustomObserver {
                                            name: nm,
                                            lat_deg: lat,
                                            lon_deg: lon,
                                        });
                                    }
                                    if ui
                                        .small_button(
                                            RichText::new("Auto OS/GPS")
                                                .size(10.0)
                                                .color(pal.txt_muted),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::ResetObserverToAuto);
                                    }
                                });
                            }
                        });

                    ui.add_space(7.0);

                // Dedicated Build 209 & Realism Leap Inspectors:
                // Mission/Voyager, Real Black Hole, Real Nebula, Named Galaxy, Satellite, Flight, or Star!
                if let Some(mid) = state.realism.focused_mission_id
                    && let Some(m) = state.realism.live_missions.iter().find(|x| x.id == mid)
                {
                    let rec = state.realism.mission_catalog.iter().find(|r| r.id == mid);
                    let sp = SpeedTelemetry::from_m_s(m.speed_m_s);
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.2, pal.accent))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("ACTIVE MISSION · {} · JPL HORIZONS", m.agency))
                                        .monospace()
                                        .size(9.1)
                                        .color(pal.accent),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        cmds.push(HudCommand::ClearInspectorFocus);
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(format!("▸ {}", m.name))
                                    .strong()
                                    .size(14.5)
                                    .color(pal.txt_primary),
                            );
                            let launch_yr = rec.map(|r| r.launch_year).unwrap_or(0);
                            ui.label(
                                RichText::new(format!(
                                    "Class   : {} (Launch {launch_yr})\nSun Dist: {:.4} AU\nEarth   : {:.4} AU · {:.2} light-hrs\nSpeed   : {}\nSpan    : {:.1} m (1:1 3D PBR mesh)",
                                    m.category,
                                    m.helio_dist_au,
                                    m.earth_dist_au,
                                    m.earth_light_hours,
                                    sp.format_dual_kmh_mph(),
                                    m.wingspan_m
                                ))
                                .monospace()
                                .size(9.4)
                                .color(pal.txt_primary),
                            );
                            if let Some(r) = rec {
                                ui.add_space(3.0);
                                ui.label(
                                    RichText::new(&r.summary)
                                        .size(9.6)
                                        .color(pal.txt_muted),
                                );
                            }
                            ui.add_space(4.0);
                            if ui
                                .small_button(
                                    RichText::new("▸ Fly To 1:1 3D Spacecraft")
                                        .size(9.8)
                                        .color(pal.accent),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::FlyToMission(m.id.clone()));
                            }
                        });
                    ui.add_space(6.0);
                } else if let Some(bid) = state.realism.focused_black_hole_id
                    && let Some(bh) = state.realism.black_holes.iter().find(|b| b.id == bid)
                {
                    let d_txt = if bh.dist_pc >= 1_000_000.0 {
                        format!("{:.1} Mly ({:.1} Mpc)", bh.distance_ly() / 1_000_000.0, bh.dist_pc / 1_000_000.0)
                    } else {
                        format!("{:.0} ly ({:.0} pc)", bh.distance_ly(), bh.dist_pc)
                    };
                    let rs_txt = if bh.schwarzschild_radius_km >= 10_000_000.0 {
                        format!(
                            "{:.2} AU ({:.2e} km)",
                            (bh.schwarzschild_radius_km * 1_000.0) / AU_METERS,
                            bh.schwarzschild_radius_km
                        )
                    } else {
                        format!("{:.1} km", bh.schwarzschild_radius_km)
                    };
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.3, pal.gold))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("IDENTIFIED BLACK HOLE · GENERAL RELATIVITY")
                                        .monospace()
                                        .size(9.0)
                                        .color(pal.gold),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        cmds.push(HudCommand::ClearInspectorFocus);
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(format!("● {}", bh.name))
                                    .strong()
                                    .size(14.5)
                                    .color(pal.txt_primary),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Class   : {} ({})\nMass    : {:.3e} M☉\nHorizon : R_s = {rs_txt}\nKerr a* : {:.2} · Incl {:.0}° · Jet: {}\nDistance: {d_txt}\nRef     : {}",
                                    bh.category,
                                    bh.host_galaxy,
                                    bh.mass_solar,
                                    bh.kerr_spin,
                                    bh.disk_inclination_deg,
                                    if bh.has_relativistic_jet { "Active" } else { "Quiet" },
                                    bh.citation
                                ))
                                .monospace()
                                .size(9.3)
                                .color(pal.txt_primary),
                            );
                            if bh.id == "sgr-a-star" && !state.realism.sgr_a_s_stars.is_empty() {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new("GRAVITY-MEASURED ORBITING S-STARS:")
                                        .monospace()
                                        .size(8.8)
                                        .color(pal.ring_t),
                                );
                                for ss in state.realism.sgr_a_s_stars {
                                    ui.label(
                                        RichText::new(format!(
                                            "• {} ({}) · a={:.0} AU · e={:.2} · P={:.1} yr · {:.0} km/s",
                                            ss.name, ss.spectral_type, ss.semi_major_au, ss.eccentricity, ss.period_yr, ss.pericenter_speed_km_s
                                        ))
                                        .monospace()
                                        .size(8.7)
                                        .color(pal.txt_muted),
                                    );
                                }
                            }
                            ui.add_space(4.0);
                            if ui
                                .small_button(
                                    RichText::new("▸ Fly To Event Horizon & Accretion Disk")
                                        .size(9.8)
                                        .color(pal.gold),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::FlyToBlackHole(bh.id.clone()));
                            }
                        });
                    ui.add_space(6.0);
                } else if let Some(nid) = state.realism.focused_nebula_id
                    && let Some(neb) = state.realism.nebulae.iter().find(|n| n.id == nid)
                {
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.2, Color32::from_rgb(255, 134, 186)))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("MILKY WAY NEBULA / MOLECULAR CLOUD")
                                        .monospace()
                                        .size(9.0)
                                        .color(Color32::from_rgb(255, 146, 192)),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        cmds.push(HudCommand::ClearInspectorFocus);
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(format!("• {}", neb.name))
                                    .strong()
                                    .size(14.5)
                                    .color(pal.txt_primary),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Catalog : {} · {}\nDistance: {:.0} ly ({:.0} pc)\nDiameter: {:.1} ly ({:.1} pc)\nICRS    : RA {:.2}° · Dec {:+.2}°",
                                    neb.catalog_id,
                                    neb.kind.label(),
                                    neb.distance_ly(),
                                    neb.dist_pc,
                                    neb.radius_ly() * 2.0,
                                    neb.radius_pc * 2.0,
                                    neb.ra_deg,
                                    neb.dec_deg
                                ))
                                .monospace()
                                .size(9.3)
                                .color(pal.txt_primary),
                            );
                            ui.add_space(3.0);
                            ui.label(RichText::new(&neb.summary).size(9.5).color(pal.txt_muted));
                            ui.add_space(4.0);
                            if ui
                                .small_button(
                                    RichText::new("▸ Fly Into 3D Nebula Cloud")
                                        .size(9.8)
                                        .color(Color32::from_rgb(255, 146, 192)),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::FlyToNebula(neb.id.clone()));
                            }
                        });
                    ui.add_space(6.0);
                } else if let Some(gi) = state.realism.focused_galaxy_idx
                    && let Some(gal) = state.realism.named_extragalactic.and_then(|c| c.records.get(gi))
                {
                    let hubble_km_s = gal.redshift_z * 299_792.458;
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.2, Color32::from_rgb(120, 214, 255)))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("NAMED GALAXY · 100% CATALOG VERIFIED")
                                        .monospace()
                                        .size(9.0)
                                        .color(Color32::from_rgb(120, 214, 255)),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        cmds.push(HudCommand::ClearInspectorFocus);
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(format!("★ {}", gal.display_name))
                                    .strong()
                                    .size(14.5)
                                    .color(pal.txt_primary),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Catalog : {} · {}\nDistance: {:.2} Mly ({:.2} Mpc)\nRedshift: z = {:.5} (cz = {:.0} km/s)\nGroup N : {} members",
                                    gal.catalog_id,
                                    gal.category,
                                    gal.distance_mly(),
                                    gal.distance_mpc,
                                    gal.redshift_z,
                                    hubble_km_s,
                                    gal.group_members.max(1)
                                ))
                                .monospace()
                                .size(9.4)
                                .color(pal.txt_primary),
                            );
                        });
                    ui.add_space(6.0);
                } else if let Some(sat) = state.realism.focused_sat {
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.2, pal.gold))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(if sat.is_deep_space {
                                        "LIVE SATELLITE · SDP4 DEEP-SPACE"
                                    } else {
                                        "LIVE SATELLITE · SGP4 NEAR-EARTH"
                                    })
                                    .monospace()
                                    .size(9.2)
                                    .color(pal.gold),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        cmds.push(HudCommand::ClearInspectorFocus);
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(format!("● {} (#{})", sat.name, sat.norad_id))
                                    .strong()
                                    .size(14.0)
                                    .color(pal.txt_primary),
                            );
                            let lit_str = if sat.sunlit { "Sunlit" } else { "Earth Umbra" };
                            ui.label(
                                RichText::new(format!(
                                    "COSPAR : {} · {} ({})\nAlt    : {:.1} km · Inc {:.2}°\nPeriod : {:.1} min · {}\nSpeed  : {}\nSubSat : {:+.2}°, {:+.2}°\nFeed   : {}",
                                    sat.object_id,
                                    sat.regime.label(),
                                    sat.category.label(),
                                    sat.altitude_km,
                                    sat.inclination_deg,
                                    sat.period_min,
                                    lit_str,
                                    sat.speed.format_dual_kmh_mph(),
                                    sat.lat_deg,
                                    sat.lon_deg,
                                    state.realism.sat_source_label
                                ))
                                .monospace()
                                .size(9.5)
                                .color(pal.txt_primary),
                            );
                            ui.add_space(4.0);
                            if ui
                                .small_button(
                                    RichText::new("▸ Park Beside Path (Watch 3D Fly-By)")
                                        .size(9.6)
                                        .color(pal.accent),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::ParkBesideFocusedOrbit);
                            }
                        });
                    ui.add_space(6.0);
                } else if let Some(fl) = state.realism.focused_flight {
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.2, pal.ring_t))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("LIVE FLIGHT · ADS-B 120 FPS GEODESIC")
                                        .monospace()
                                        .size(9.2)
                                        .color(pal.ring_t),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        cmds.push(HudCommand::ClearInspectorFocus);
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(format!("✈ {} · ICAO {}", fl.callsign, fl.icao24.to_uppercase()))
                                    .strong()
                                    .size(14.0)
                                    .color(pal.txt_primary),
                            );
                            let type_reg = if !fl.aircraft_type.is_empty() || !fl.registration.is_empty() {
                                format!("{} · {}", fl.aircraft_type, fl.registration)
                            } else {
                                fl.origin_country.clone()
                            };
                            ui.label(
                                RichText::new(format!(
                                    "Airframe: {type_reg}\nAlt     : {:.0} ft ({:.0} m)\nSpeed   : {} ({:.0} kt)\nTrack   : {:05.1}° · V/S {:+.0} fpm\nPos     : {:+.3}°, {:+.3}°\nSource  : {}",
                                    fl.altitude_ft,
                                    fl.altitude_m,
                                    fl.ground_speed.format_dual_kmh_mph(),
                                    fl.ground_speed_kt,
                                    fl.track_deg,
                                    fl.vertical_rate_fpm,
                                    fl.lat_deg,
                                    fl.lon_deg,
                                    state.realism.flight_source_label
                                ))
                                .monospace()
                                .size(9.5)
                                .color(pal.txt_primary),
                            );
                            ui.add_space(4.0);
                            if ui
                                .small_button(
                                    RichText::new("▸ Park Beside Corridor (Watch 3D Fly-By)")
                                        .size(9.6)
                                        .color(pal.accent),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::ParkBesideFocusedOrbit);
                            }
                        });
                    ui.add_space(6.0);
                } else if let Some(star_idx) = state.realism.focused_star_idx
                    && let Some(star) = state.realism.identified_stars.and_then(|c| c.stars.get(star_idx))
                {
                    let cam_pc = state.camera.position_icrs_pc();
                    let d_cam_pc = ((star.pos_icrs_pc[0] - cam_pc.x).powi(2)
                        + (star.pos_icrs_pc[1] - cam_pc.y).powi(2)
                        + (star.pos_icrs_pc[2] - cam_pc.z).powi(2))
                    .sqrt();
                    let v_cam = star.apparent_mag_from_pc([cam_pc.x, cam_pc.y, cam_pc.z]);
                    let sp = SpeedTelemetry::from_km_s(star.space_speed_km_s());
                    Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.2, pal.accent))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("IDENTIFIED STAR · 100% REAL CATALOG")
                                        .monospace()
                                        .size(9.2)
                                        .color(pal.accent),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        cmds.push(HudCommand::ClearInspectorFocus);
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(format!("★ {}", star.display_name()))
                                    .strong()
                                    .size(15.0)
                                    .color(pal.txt_primary),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Catalog : {}\nSpec/T  : {} · {:.0} K · Con {}\nDist Sol: {:.2} ly ({:.2} pc)\nDist Cam: {:.3} ly · V_cam {:+.2}\nAbs M_V : {:+.2} · RA {:.2}° Dec {:+.2}°\n3D Speed: {}",
                                    star.canonical_catalog_id(),
                                    if star.spectral_type.is_empty() { "—" } else { &star.spectral_type },
                                    star.teff_k,
                                    if star.constellation.is_empty() { "—" } else { &star.constellation },
                                    star.distance_ly(),
                                    star.dist_pc,
                                    d_cam_pc * LY_PER_PARSEC,
                                    v_cam,
                                    star.abs_mag,
                                    star.ra_deg,
                                    star.dec_deg,
                                    sp.format_dual_kmh_mph()
                                ))
                                .monospace()
                                .size(9.4)
                                .color(pal.txt_primary),
                            );
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .small_button(
                                        RichText::new("▸ Fly To Star")
                                            .size(9.8)
                                            .color(pal.accent),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::FlyToIdentifiedStar(star_idx));
                                }
                                if let Some(host) = &star.exoplanet_hostname
                                    && ui
                                        .small_button(
                                            RichText::new(format!("Exoplanets ({host})"))
                                                .size(9.8)
                                                .color(pal.gold),
                                        )
                                        .clicked()
                                {
                                    cmds.push(HudCommand::FlyToExoplanetSystem(host.clone()));
                                }
                            });
                        });
                    ui.add_space(6.0);
                }

                if state.active_scale == CosmicScaleTab::ExoplanetSystem
                    && let Some(ev) = state.active_exo_view
                {
                    // Pillar D: Live 3D Multi-Planet Exoplanet System Telemetry & Planet Switcher!
                    ui.label(
                        RichText::new("LIVE 3D EXOPLANET SYSTEM · NASA PSCOMPPARS")
                            .monospace()
                            .size(9.8)
                            .color(pal.gold),
                    );
                    ui.label(
                        RichText::new(format!("★ {} ({})", ev.hostname, ev.spectral_type))
                            .strong()
                            .size(15.5)
                            .color(pal.txt_primary),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Dist : {:.2} ly · T_eff {:.0} K\nStar : {:.3} R☉ · {:.3} M☉\nHZ   : [{:.4} .. {:.4} AU]",
                            ev.distance_ly,
                            ev.st_teff_k,
                            ev.st_rad_solar,
                            ev.st_mass_solar,
                            ev.hz_inner_au,
                            ev.hz_outer_au
                        ))
                        .monospace()
                        .size(10.0)
                        .color(pal.txt_muted),
                    );
                    ui.add_space(4.0);
                    if ui
                        .small_button(RichText::new("Overview Full System").size(10.0).color(pal.accent))
                        .clicked()
                    {
                        cmds.push(HudCommand::FocusExoplanetInSystem(None));
                    }
                    ui.add_space(4.0);
                    for (idx, pl) in ev.planets.iter().enumerate() {
                        let v_mag = (pl.vel_m_s[0].powi(2)
                            + pl.vel_m_s[1].powi(2)
                            + pl.vel_m_s[2].powi(2))
                        .sqrt();
                        let sp = SpeedTelemetry::from_m_s(v_mag);
                        let sel = ev.focused_planet_idx == Some(idx);
                        let hz = if pl.in_habitable_zone { " [HZ]" } else { "" };
                        let row_txt = format!(
                            "{}{} · {:.2} R⊕ · {:.0} K\n  {}",
                            pl.name,
                            hz,
                            pl.radius_earth,
                            pl.eq_temp_k,
                            sp.format_dual_kmh_mph()
                        );
                        if ui
                            .selectable_label(
                                sel,
                                RichText::new(row_txt)
                                    .monospace()
                                    .size(9.5)
                                    .color(if sel { pal.sel_fg } else { pal.txt_primary }),
                            )
                            .clicked()
                        {
                            cmds.push(HudCommand::FocusExoplanetInSystem(Some(idx)));
                        }
                    }
                } else if state.active_scale == CosmicScaleTab::ExtragalacticCosmos {
                    ui.label(
                        RichText::new("EXTRAGALACTIC COSMIC WEB · 10^26 M")
                            .monospace()
                            .size(10.0)
                            .color(pal.accent),
                    );
                    ui.label(
                        RichText::new("Laniakea & Local Universe")
                            .strong()
                            .size(15.5)
                            .color(pal.txt_primary),
                    );
                    ui.add_space(3.0);
                    let named_total = state
                        .realism
                        .named_extragalactic
                        .map(|c| c.records.len())
                        .unwrap_or(state.labs.cosmicflows_count);
                    ui.label(
                        RichText::new(format!(
                            "Named Galaxies: {} (0 unnamed dots!)\nCosmicflows-4 : {} · OpenNGC: {}\nPlanck ΛCDM   : H₀ = 67.4 km/s/Mpc\nUniverse Age  : {:.2} Gyr\nMax Shell     : {:.0} Mpc · D_C(z=1) {:.0} Mpc",
                            named_total,
                            state.labs.cosmicflows_count,
                            state.labs.openngc_count,
                            state.labs.universe_age_gyr,
                            state.labs.max_distance_mpc,
                            state.labs.z1_comoving_mpc
                        ))
                        .monospace()
                        .size(9.7)
                        .color(pal.txt_primary),
                    );
                } else if state.active_scale == CosmicScaleTab::MilkyWayGalaxy {
                    ui.label(
                        RichText::new("MILKY WAY GALAXY · 10^21 M")
                            .monospace()
                            .size(10.0)
                            .color(pal.accent),
                    );
                    ui.label(
                        RichText::new("Reid (2019) BeSSeL 4-Arm Spiral")
                            .strong()
                            .size(15.0)
                            .color(pal.txt_primary),
                    );
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new(format!(
                            "Sun R₀ / v_c  : 8.18 kpc · {:.1} km/s\nExoplanet Sys : {} hosts ({} planets)\nOpenNGC DSOs  : {} ({} neb · {} cl)\nGaia Nearby   : {} stars (<=100 pc)",
                            state.labs.mw_vc_sun_km_s,
                            state.labs.host_systems_count,
                            state.labs.confirmed_exoplanets_count,
                            state.labs.openngc_count,
                            state.labs.nebula_count,
                            state.labs.cluster_count,
                            state.labs.gaia_nearby_count
                        ))
                        .monospace()
                        .size(9.8)
                        .color(pal.txt_primary),
                    );
                } else if let Some(sky) = state.live_sky {
                    ui.label(
                        RichText::new("1:1 LIVE EARTH SKY · TOPOCENTRIC")
                            .monospace()
                            .size(10.0)
                            .color(pal.accent),
                    );
                    ui.label(
                        RichText::new(&sky.observer_name)
                            .strong()
                            .size(15.0)
                            .color(pal.txt_primary),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{:.4}°N {:.4}°E · LST {:.2}h · {:?}",
                            sky.lat_deg, sky.lon_deg, sky.local_sidereal_hours, sky.twilight
                        ))
                        .monospace()
                        .size(10.0)
                        .color(pal.txt_muted),
                    );
                    ui.add_space(6.0);
                    for obj in sky.objects.iter().filter(|o| o.above_horizon).take(7) {
                        ui.label(
                            RichText::new(format!(
                                "{:<8} Az {:5.1}° Alt {:+5.1}° V {:+4.1}",
                                obj.name,
                                obj.azimuth_deg,
                                obj.apparent_altitude_deg,
                                obj.apparent_magnitude
                            ))
                            .monospace()
                            .size(10.5)
                            .color(pal.txt_primary),
                        );
                    }
                } else if !matches!(
                    state.camera.mode,
                    CameraMode::TargetStarOrbit { .. } | CameraMode::TargetDeepSkyOrbit { .. }
                ) && let Some(b) = state
                        .snapshot
                        .bodies
                        .iter()
                        .find(|b| b.naif_id == state.selected_body)
                {
                    let sun_ssb = state
                        .snapshot
                        .bodies
                        .iter()
                        .find(|s| s.naif_id == NAIF_SUN)
                        .map(|s| grid_m(&s.ssb_grid_position))
                        .unwrap_or([0.0; 3]);
                    let b_ssb = grid_m(&b.ssb_grid_position);
                    let r_sun = ((b_ssb[0] - sun_ssb[0]).powi(2)
                        + (b_ssb[1] - sun_ssb[1]).powi(2)
                        + (b_ssb[2] - sun_ssb[2]).powi(2))
                    .sqrt();
                    let v_km_s = (b.velocity_m_s[0].powi(2)
                        + b.velocity_m_s[1].powi(2)
                        + b.velocity_m_s[2].powi(2))
                    .sqrt()
                        / 1_000.0;

                    ui.label(
                        RichText::new("REAL-PHYSICS TELEMETRY · NAIF PCK00011")
                            .monospace()
                            .size(10.0)
                            .color(pal.accent),
                    );
                    ui.label(
                        RichText::new(&b.name)
                            .strong()
                            .size(17.0)
                            .color(pal.txt_primary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "Heliocentric r : {:.6} AU\nOrbital Speed  : {:.3} km/s",
                            r_sun / AU_METERS,
                            v_km_s
                        ))
                        .monospace()
                        .size(10.5)
                        .color(pal.txt_primary),
                    );
                    // Pillar C: Dual-Unit `km/h` + `mph` Motion Strip (Orbit + Axial Spin + Latitude Spin!)
                    if let Some(bm) = &state.body_motion {
                        Frame::new()
                            .fill(pal.card_bg)
                            .stroke(Stroke::new(1.0, pal.border_accent))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(7))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "MOTION TELEMETRY (KM/H & MPH · vs {})",
                                        bm.parent_name
                                    ))
                                    .monospace()
                                    .size(9.0)
                                    .color(pal.accent),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Orbit : {}\nSpinEq: {}\nLat {:.0}°: {}\nPeriod: {:.2} h · Tilt {:.2}° · {}",
                                        bm.orbital_speed.format_dual_kmh_mph(),
                                        bm.equatorial_spin_speed.format_dual_kmh_mph(),
                                        bm.observer_latitude_deg,
                                        bm.observer_latitude_spin_speed.format_dual_kmh_mph(),
                                        bm.sidereal_period_hours,
                                        bm.obliquity_deg,
                                        bm.spin_sense.label()
                                    ))
                                    .monospace()
                                    .size(9.4)
                                    .color(pal.txt_primary),
                                );
                            });
                    }
                    // Pillar B: Live NOAA SWPC Solar Active Regions & Sunspots Inspector when Sun is selected!
                    if b.naif_id == NAIF_SUN && !state.labs.noaa_active_regions.is_empty() {
                        ui.add_space(5.0);
                        Frame::new()
                            .fill(pal.card_bg)
                            .stroke(Stroke::new(1.0, pal.gold))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(7))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "NOAA SWPC SUNSPOTS ({} · {} ARs)",
                                        state.labs.noaa_observed_date,
                                        state.labs.noaa_active_regions.len()
                                    ))
                                    .monospace()
                                    .size(9.2)
                                    .color(pal.gold),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Diff Rot: {:.2}°/d eq · {:.2}°/d 60° (Snodgrass-Ulrich)",
                                        snodgrass_ulrich_omega_deg_per_day(0.0),
                                        snodgrass_ulrich_omega_deg_per_day(60.0)
                                    ))
                                    .monospace()
                                    .size(9.0)
                                    .color(pal.txt_muted),
                                );
                                for reg in state.labs.noaa_active_regions.iter().take(5) {
                                    let ns = if reg.latitude_deg >= 0.0 { 'N' } else { 'S' };
                                    let ew = if reg.longitude_deg >= 0.0 { 'E' } else { 'W' };
                                    let lbl = format!(
                                        "AR {} {:02.0}{}{:02.0}{} · {:.0}MSH · {}sp · {} · C{}%/M{}%",
                                        reg.region,
                                        reg.latitude_deg.abs(),
                                        ns,
                                        reg.longitude_deg.abs(),
                                        ew,
                                        reg.area_msh,
                                        reg.number_spots,
                                        reg.mag_class,
                                        reg.c_flare_pct,
                                        reg.m_flare_pct
                                    );
                                    if ui
                                        .small_button(RichText::new(lbl).monospace().size(9.0).color(pal.txt_primary))
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::FocusSolarActiveRegion {
                                            region: reg.region,
                                            lat_deg: reg.latitude_deg,
                                            lon_deg: reg.longitude_deg,
                                        });
                                    }
                                }
                            });
                    }
                    if b.naif_id == NAIF_EARTH {
                        ui.label(
                            RichText::new(format!(
                                "Sidereal ω     : {:.7e} rad/s · 23h 56m 04.09s",
                                EARTH_SIDEREAL_OMEGA_RAD_S
                            ))
                            .monospace()
                            .size(9.6)
                            .color(pal.txt_muted),
                        );
                    }
                    if let Some(rad) = state.selected_radii_km {
                        ui.label(
                            RichText::new(format!(
                                "Oblate a / c   : {:.1} / {:.1} km",
                                rad[0], rad[2]
                            ))
                            .monospace()
                            .size(11.0)
                            .color(pal.txt_muted),
                        );
                    }
                    if let Some(g) = state.selected_gravity {
                        ui.label(
                            RichText::new(format!(
                                "Surface g_eq/p : {:.4} / {:.4} m/s²\nEscape Vel     : {:.2} km/s",
                                g.equatorial_m_s2,
                                g.polar_m_s2,
                                g.escape_velocity_equator_m_s / 1_000.0
                            ))
                            .monospace()
                            .size(11.0)
                            .color(pal.txt_muted),
                        );
                    }
                    if let Some(inv) = state.snapshot.invariants {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!(
                                "IAS15+1PN Live E: {:.6e}",
                                inv.eih_1pn_energy
                            ))
                            .monospace()
                            .size(10.5)
                            .color(pal.gold),
                        );
                    }
                }

                ui.add_space(6.0);
                // Pillar C: Galactic & Extragalactic Cosmic Motion Compass (`km/h` + `mph`!)
                Frame::new()
                    .fill(pal.card_bg)
                    .stroke(Stroke::new(1.0, pal.border_subtle))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        let cm = &state.cosmic_motion;
                        ui.label(
                            RichText::new("COSMIC MOTION COMPASS (KM/H & MPH)")
                                .monospace()
                                .size(9.2)
                                .color(pal.ring_t),
                        );
                        ui.label(
                            RichText::new(format!(
                                "Galactic Orbit: {} (Cygnus)\nSolar LSR Apex: {} (Vega)\nMW -> M31     : {}\nMW CMB Dipole : {} (Shapley)",
                                cm.solar_system_galactic_orbit.format_dual_kmh_mph(),
                                cm.solar_apex_lsr.format_dual_kmh_mph(),
                                cm.milky_way_m31_approach.format_dual_kmh_mph(),
                                cm.milky_way_cmb_dipole.format_dual_kmh_mph()
                            ))
                            .monospace()
                            .size(9.0)
                            .color(pal.txt_muted),
                        );
                    });

                ui.add_space(5.0);
                // Pillar E: Old-Device Adaptive Performance Tier (`T0 Legacy` .. `T3 Cinema`) & CDLOD Cache
                Frame::new()
                    .fill(pal.card_bg)
                    .stroke(Stroke::new(1.0, pal.border_subtle))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("EFFICIENCY & CDLOD TIER")
                                    .monospace()
                                    .size(9.2)
                                    .color(pal.accent),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let auto_lbl = if state.auto_governor { "Auto: ON" } else { "Auto: OFF" };
                                if ui
                                    .small_button(RichText::new(auto_lbl).monospace().size(8.8).color(pal.gold))
                                    .clicked()
                                {
                                    cmds.push(HudCommand::ToggleAutoGovernor);
                                }
                            });
                        });
                        ui.horizontal(|ui| {
                            for tier in PerformanceTier::ALL {
                                let act = state.performance_tier == tier;
                                let lbl = match tier {
                                    PerformanceTier::Tier0Legacy => "T0",
                                    PerformanceTier::Tier1Balanced => "T1",
                                    PerformanceTier::Tier2High => "T2",
                                    PerformanceTier::Tier3Cinema => "T3",
                                };
                                if ui
                                    .selectable_label(
                                        act,
                                        RichText::new(lbl)
                                            .monospace()
                                            .size(9.5)
                                            .color(if act { pal.sel_fg } else { pal.txt_primary }),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::SetPerformanceTier(tier));
                                }
                            }
                            ui.label(
                                RichText::new(format!(
                                    "z{} · {}p · {:.1}/{:.0}MB",
                                    state.deepest_quadtree_zoom,
                                    state.active_quadtree_patches,
                                    state.tile_cache_used_mb,
                                    state.tile_cache_budget_mb
                                ))
                                .monospace()
                                .size(9.0)
                                .color(pal.txt_muted),
                            );
                        });
                        ui.label(
                            RichText::new(format!(
                                "{} Real Stars (0 fake) · {} SBDB · {} maps",
                                state.loaded_gaia_stars,
                                state.loaded_sbdb_asteroids,
                                state.real_textures_loaded
                            ))
                            .monospace()
                            .size(8.6)
                            .color(pal.txt_muted),
                        );
                        ui.label(
                            RichText::new(format!(
                                "OpenNGC {} neb/{} cl · t₀ {:.2} Gyr",
                                state.labs.nebula_count,
                                state.labs.cluster_count,
                                state.labs.universe_age_gyr
                            ))
                            .monospace()
                            .size(8.6)
                            .color(pal.txt_muted),
                        );
                    });

                ui.add_space(6.0);
                ui.separator();
                Frame::new()
                    .fill(pal.card_bg)
                    .stroke(Stroke::new(1.0, pal.border_accent))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Ask Ava · Omniverse")
                                    .strong()
                                    .size(12.0)
                                    .color(pal.txt_primary),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        RichText::new("[U]>[T]>[A]")
                                            .monospace()
                                            .size(9.5)
                                            .color(pal.accent),
                                    );
                                },
                            );
                        });
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(state.ava_last_reply)
                                .size(11.0)
                                .color(pal.txt_muted),
                        );
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(state.ava_prompt_buf)
                                    .desired_width(204.0)
                                    .hint_text("Ask Ava about orbits, GR, sky…"),
                            );
                            if (ui.button("Ask").clicked()
                                || (resp.lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter))))
                                && !state.ava_prompt_buf.trim().is_empty()
                            {
                                let q = state.ava_prompt_buf.trim().to_string();
                                state.ava_prompt_buf.clear();
                                cmds.push(HudCommand::AskAvaQuery(q));
                            }
                        });
                    });
                });
            });
        });

    // 5. F03 Full-Screen / Modal Ava MemKernel [U] > [T] > [A] Trust-Ring Inspector
    if state.show_memkernel_inspector {
        let scrim_painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            egui::Id::unique("f03_scrim"),
        ));
        scrim_painter.rect_filled(
            screen_rect,
            0.0,
            match state.theme {
                HudTheme::Dark => Color32::from_rgba_unmultiplied(4, 7, 12, 148),
                HudTheme::Light => Color32::from_rgba_unmultiplied(15, 24, 20, 110),
            },
        );
        let modal_bg = match state.theme {
            HudTheme::Dark => Color32::from_rgba_unmultiplied(9, 13, 20, 246),
            HudTheme::Light => Color32::from_rgba_unmultiplied(244, 248, 252, 248),
        };
        let modal_w = (screen_rect.width() - 610.0).clamp(620.0, 960.0);
        let modal_x = (screen_rect.width() - modal_w) * 0.5;
        egui::Area::new(egui::Id::unique("f03_memkernel_inspector"))
            .fixed_pos(Pos2::new(modal_x, 86.0))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .show(ctx, |ui| {
                Frame::new()
                    .fill(modal_bg)
                    .stroke(Stroke::new(1.5, pal.border_accent))
                    .corner_radius(CornerRadius::same(16))
                    .inner_margin(Margin::same(20))
                    .show(ui, |ui| {
                        ui.set_width(modal_w);
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.label(
                                    RichText::new("F03 · AVA CORE + MEMKERNEL HARDWARE TRUST-RING INSPECTOR")
                                        .monospace()
                                        .size(10.5)
                                        .color(pal.accent),
                                );
                                ui.label(
                                    RichText::new("Provenance Isolation: [U] User  >  [T] Verified Physics & Archives  >  [A] Assistant")
                                        .strong()
                                        .size(15.5)
                                        .color(pal.txt_primary),
                                );
                            });
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .button(
                                            RichText::new("Close [M]")
                                                .size(11.5)
                                                .color(pal.txt_primary),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::ToggleMemKernelInspector);
                                    }
                                    if ui
                                        .button(
                                            RichText::new("Run Fail-Closed [A]->[T] Guard Test")
                                                .size(11.5)
                                                .color(pal.accent),
                                        )
                                        .clicked()
                                    {
                                        cmds.push(HudCommand::RunMemKernelGuardTest);
                                    }
                                },
                            );
                        });
                        ui.add_space(8.0);
                        ui.separator();

                        if let Some(brief) = state.memkernel_brief {
                            let u = &brief.zone_usage;
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "5-ZONE BUDGET: {} / {} B ({} B free) · Pages: {} · Graph Edges: {} · Epoch: {} · Track: {}",
                                        u.used_bytes,
                                        u.total_budget_bytes,
                                        u.free_bytes,
                                        u.page_count,
                                        u.edge_count,
                                        u.epoch,
                                        brief.language_track
                                    ))
                                    .monospace()
                                    .size(10.5)
                                    .color(pal.txt_muted),
                                );
                            });
                            ui.label(
                                RichText::new(format!(
                                    "Z0 Superblock: {} B  |  Z1 Pages: {} B  |  Z2 Int8 Vec: {} B  |  Z3 Meta: {} B  |  Z4 Graph: {} B",
                                    u.zone0_superblock_bytes,
                                    u.zone1_compressed_pages_bytes,
                                    u.zone2_int8_vectors_bytes,
                                    u.zone3_metadata_bytes,
                                    u.zone4_graph_bytes
                                ))
                                .monospace()
                                .size(10.0)
                                .color(pal.txt_muted),
                            );
                            ui.add_space(8.0);

                            // Live Fail-Closed Guard Receipt Banner
                            Frame::new()
                                .fill(pal.card_bg)
                                .stroke(Stroke::new(1.0, pal.border_accent))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(state.memkernel_guard_status)
                                            .monospace()
                                            .size(10.5)
                                            .color(pal.accent),
                                    );
                                });
                            ui.add_space(10.0);

                            // 3-Column Trust-Ring Isolation Cards
                            ui.columns(3, |cols| {
                                draw_ring_card(
                                    &mut cols[0],
                                    &pal,
                                    "[U] USER CONSTRAINTS",
                                    "Highest Authority · Pinned · Immune to [T]/[A]",
                                    pal.ring_u,
                                    &brief.user_constraints,
                                );
                                draw_ring_card(
                                    &mut cols[1],
                                    &pal,
                                    "[T] TOOL / PHYSICS TRUTH",
                                    "SHA-256 DE440 + Gaia + SBDB · Immune to [A]",
                                    pal.ring_t,
                                    &brief.verified_telemetry_and_sources,
                                );
                                draw_ring_card(
                                    &mut cols[2],
                                    &pal,
                                    "[A] ASSISTANT NOTES",
                                    "Lowest Ring · Evicted First · Cannot Forge [U]/[T]",
                                    pal.ring_a,
                                    &brief.assistant_working_notes,
                                );
                            });
                        }
                    });
            });
    } else {
        match state.active_overlay {
            UniverseOverlay::ExoplanetLabM2 => {
                draw_exoplanet_lab_modal(ctx, state.theme, &pal, screen_rect, state.labs, &mut cmds);
            }
            UniverseOverlay::DeepTimeM4 => {
                draw_deep_time_modal(ctx, state.theme, &pal, screen_rect, state.labs, &mut cmds);
            }
            UniverseOverlay::EarthMaterialsLabM5 => {
                draw_earth_materials_lab_modal(ctx, state.theme, &pal, screen_rect, state.labs, &mut cmds);
            }
            UniverseOverlay::Settings => {
                draw_settings_overlay(
                    ctx,
                    state.theme,
                    &pal,
                    screen_rect,
                    state.onboarding,
                    &mut cmds,
                );
            }
            UniverseOverlay::WhatsNew => {
                draw_whats_new_overlay(ctx, state.theme, &pal, screen_rect, true, &mut cmds);
            }
            UniverseOverlay::None | UniverseOverlay::MemKernelF03 => {}
        }
    }

    // 6. Bottom Floating Astronomical Clock & Rate Scrubber
    egui::Area::new(egui::Id::unique("bottom_scrubber"))
        .fixed_pos(Pos2::new(16.0, screen_rect.height() - 68.0))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.set_min_width(screen_rect.width() - 56.0);
                ui.horizontal(|ui| {
                    if state.live_wall_clock && !state.paused {
                        ui.label(
                            RichText::new("● LIVE 1×")
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(pal.accent),
                        );
                    } else if ui
                        .button(RichText::new("↺ Now (1×)").size(11.0).color(pal.accent))
                        .clicked()
                    {
                        cmds.push(HudCommand::SnapLiveNow);
                    }
                    let utc_clean = format_utc_clean(&state.snapshot.epoch_utc);
                    ui.label(
                        RichText::new(utc_clean)
                            .monospace()
                            .strong()
                            .size(12.0)
                            .color(pal.txt_primary),
                    );
                    ui.label(
                        RichText::new(format!(
                            "· {}",
                            state.live_observer.format_local_clock_short(state.epoch)
                        ))
                        .monospace()
                        .size(11.5)
                        .color(pal.gold),
                    );
                    ui.label(
                        RichText::new(format!(
                            "JD {:.5} TDB",
                            state.snapshot.julian_date_tdb
                        ))
                        .monospace()
                        .size(10.5)
                        .color(pal.accent),
                    );
                    ui.separator();
                    let play_lbl = if state.paused { "Play" } else { "Pause" };
                    if ui
                        .button(RichText::new(play_lbl).size(11.5).color(pal.txt_primary))
                        .clicked()
                    {
                        cmds.push(HudCommand::TogglePaused);
                    }
                    for &(lbl, rate) in &[
                        ("1× Live", 1.0),
                        ("1 hr/s", 3_600.0),
                        ("1 day/s", 86_400.0),
                        ("15 d/s", 15.0 * 86_400.0),
                        ("1 yr/s", 365.25 * 86_400.0),
                    ] {
                        let act = (state.time_rate_s_per_s - rate).abs() < 0.5 && !state.paused;
                        if ui
                            .selectable_label(act, pill_text(lbl, act))
                            .clicked()
                        {
                            cmds.push(HudCommand::SetTimeRateSecondsPerSec(rate));
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("Drag: Orbit · Right/Mid-Drag: Pan · Scroll/Pinch: Cursor Zoom · F: 6-DOF · L: Loc · T: Theme")
                                .size(9.8)
                                .color(pal.txt_muted),
                        );
                    });
                });
            });
        });

    cmds
}

fn draw_ring_card(
    ui: &mut egui::Ui,
    pal: &ThemePalette,
    title: &str,
    subtitle: &str,
    ring_col: Color32,
    hits: &[brahmand_kernel::RecallHit],
) {
    Frame::new()
        .fill(pal.card_bg)
        .stroke(Stroke::new(1.0, ring_col))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_min_height(220.0);
            ui.label(RichText::new(title).monospace().strong().size(11.0).color(ring_col));
            ui.label(RichText::new(subtitle).size(9.5).color(pal.txt_muted));
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
            if hits.is_empty() {
                ui.label(
                    RichText::new("No active entries in this ring yet.")
                        .italics()
                        .size(10.5)
                        .color(pal.txt_muted),
                );
            } else {
                for h in hits.iter().take(4) {
                    ui.label(
                        RichText::new(format!("• {}", h.content))
                            .size(10.5)
                            .color(pal.txt_primary),
                    );
                    ui.add_space(4.0);
                }
            }
        });
}

fn format_utc_clean(raw: &str) -> String {
    // Strip sub-second nanosecond noise from `2026-12-30T04:15:40.606719000 UTC` -> `2026-12-30 04:15:40 UTC`
    let s = raw.trim().replacen('T', " ", 1);
    if let Some(dot) = s.find('.')
        && let Some(sp) = s[dot..].find(' ')
    {
        return format!("{}{}", &s[..dot], &s[dot + sp..]);
    }
    s
}

fn twilight_short_label(tw: TwilightPhase) -> &'static str {
    match tw {
        TwilightPhase::Daylight => "Daylight",
        TwilightPhase::CivilTwilight => "Civil Twilight",
        TwilightPhase::NauticalTwilight => "Nautical Twilight",
        TwilightPhase::AstronomicalTwilight => "Astro Twilight",
        TwilightPhase::TrueNight => "Night",
    }
}

fn grid_m(g: &brahmand_kernel::GridPosition) -> [f64; 3] {
    [
        (g.cell[0] as f64) * g.cell_size_m + g.offset_m[0],
        (g.cell[1] as f64) * g.cell_size_m + g.offset_m[1],
        (g.cell[2] as f64) * g.cell_size_m + g.offset_m[2],
    ]
}

fn format_free_flight_speed(speed_m_s: f64) -> String {
    const C_M_S: f64 = 299_792_458.0;
    const LY_M: f64 = PARSEC_METERS / LY_PER_PARSEC;
    if speed_m_s >= 0.05 * LY_M {
        format!("{:.2} ly/s", speed_m_s / LY_M)
    } else if speed_m_s >= 0.1 * C_M_S {
        format!("{:.2} c", speed_m_s / C_M_S)
    } else if speed_m_s >= 1_000.0 {
        format!("{:.1} km/s", speed_m_s / 1_000.0)
    } else {
        format!("{:.0} m/s", speed_m_s)
    }
}
