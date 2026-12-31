//! Spatial Glassmorphism v3 HUD — Dark (`Luminous Sage #7FD96B`, `D01`) & Light (`Botanical Grove #2E6F2B`, `D02`)
//! + 1:1 AU Scientific Reticles + `F03` Ava `MemKernel [U] > [T] > [A]` Trust-Ring Inspector.

use egui::{Color32, CornerRadius, FontId, Frame, Margin, Pos2, RichText, Stroke};

use brahmand_kernel::{
    AU_METERS, BackupDestinationKind, BodyMotionTelemetry, CURATED_WORLD_OBSERVER_PRESETS,
    CosmicMotionTelemetry, EARTH_SIDEREAL_OMEGA_RAD_S, Epoch, ExoplanetFilterPreset,
    ExoplanetRecord, FirstRunStep, GroundedOmniverseBrief, LiveObserverLocation, LiveSkySnapshot,
    MAJOR_SOLAR_SYSTEM_BODIES, NAIF_EARTH, NAIF_SUN, NeoCloseApproachRecord, PerformanceTier,
    RenderFrameSnapshot, SatelliteOmmRecord, SimulationMode, SpeedTelemetry, StartupGateState,
    SubSolarPoint, SurfaceGravityProfile, TwilightPhase, snodgrass_ulrich_omega_deg_per_day,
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
    let mut placed_boxes: Vec<egui::Rect> = Vec::with_capacity(state.projections.len());

    for proj in state.projections {
        if proj.screen_x < vp_left
            || proj.screen_x > vp_right
            || proj.screen_y < vp_top
            || proj.screen_y > vp_bottom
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
            } else {
                format!("{} · {:.0} km", proj.name, proj.distance_m / 1_000.0)
            };
            let txt_col = if proj.naif_id == state.selected_body {
                sage_space
            } else {
                Color32::from_rgba_unmultiplied(234, 242, 250, 228)
            };
            let galley = bg_painter.layout_no_wrap(label, FontId::monospace(10.5), txt_col);
            let sz = galley.size();
            // Place cleanly inside `[vp_left, vp_right]` — automatically flip left near the right HUD edge!
            let label_x = if pos.x + 14.0 + sz.x <= vp_right {
                pos.x + 14.0
            } else {
                (pos.x - 14.0 - sz.x).max(vp_left)
            };
            // Greedy 2D bounding-box de-overlap with vertical nudging so zero labels collide!
            let mut chosen_rect: Option<egui::Rect> = None;
            for dy in [0.0_f32, -18.0, 18.0, -36.0, 36.0, -54.0, 54.0, -72.0, 72.0] {
                let top_y = (pos.y - sz.y * 0.5 - 2.0 + dy).clamp(vp_top, (vp_bottom - sz.y).max(vp_top));
                let cand = egui::Rect::from_min_size(Pos2::new(label_x, top_y), sz);
                let padded = cand.expand2(egui::Vec2::new(6.0, 3.0));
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
                    ui.label(
                        RichText::new("● Brahmand")
                            .strong()
                            .size(15.0)
                            .color(pal.txt_primary),
                    );
                    ui.label(
                        RichText::new("OMNIVERSE · METAL · 1:1")
                            .monospace()
                            .size(10.0)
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
                            CameraMode::TargetOrbit { distance_m, .. } => {
                                let body_r = state
                                    .selected_radii_km
                                    .map(|r| r[0] * 1_000.0)
                                    .unwrap_or(6_378_137.0);
                                let alt_m = (*distance_m - body_r).max(0.0);
                                if *distance_m >= 0.05 * AU_METERS {
                                    format!("{:.2} AU", *distance_m / AU_METERS)
                                } else if alt_m < 10_000.0 {
                                    format!("Alt {:.0} m (z{})", alt_m, state.deepest_quadtree_zoom)
                                } else if alt_m < 2_500_000.0 {
                                    format!("Alt {:.1} km (z{})", alt_m / 1_000.0, state.deepest_quadtree_zoom)
                                } else {
                                    format!("{:.0} km", *distance_m / 1_000.0)
                                }
                            }
                            CameraMode::LiveEarthSky { observer, .. } => {
                                format!("Live Sky · {}", observer.name)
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
                        .selectable_label(is_gal, pill_text("Milky Way", is_gal))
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
                        .button(RichText::new("My Location").size(11.0).color(pal.accent))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::SolarSystem));
                        cmds.push(HudCommand::FocusMyLocation);
                    }
                    if ui
                        .selectable_label(is_sky, pill_text("Live Sky", is_sky))
                        .clicked()
                    {
                        cmds.push(HudCommand::SetCosmicScale(CosmicScaleTab::SolarSystem));
                        cmds.push(HudCommand::EnterLiveEarthSky);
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
                            pill_text("Vectors", state.show_velocity_vectors),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleVelocityVectors);
                    }
                    if ui
                        .selectable_label(
                            state.show_asteroids,
                            pill_text("Asteroids", state.show_asteroids),
                        )
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleAsteroids);
                    }
                    ui.separator();
                    let exo_on = state.active_overlay == UniverseOverlay::ExoplanetLabM2;
                    if ui
                        .selectable_label(exo_on, pill_text("Exo 6,488", exo_on))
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
                        .selectable_label(dt_on, pill_text("Deep Time", dt_on))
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
                        .selectable_label(fem_on, pill_text("Earth/FEM", fem_on))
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
                        .button(RichText::new(theme_lbl).size(11.0).color(pal.txt_primary))
                        .clicked()
                    {
                        cmds.push(HudCommand::ToggleTheme);
                    }
                    if ui
                        .selectable_label(
                            state.show_memkernel_inspector,
                            pill_text("MemKernel", state.show_memkernel_inspector),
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
                                "{:.0} FPS · {:.1}ms CPU · {} DC · {} Exo",
                                state.fps.max(60.0),
                                state.cpu_prep_ms,
                                state.draw_calls_total,
                                state.labs.confirmed_exoplanets_count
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
                    ui.label(
                        RichText::new("SOLAR SYSTEM · 1:1 DE440s")
                            .monospace()
                            .size(10.0)
                            .color(pal.accent),
                    );
                    ui.add_space(4.0);
                    for &(naif_id, name) in MAJOR_SOLAR_SYSTEM_BODIES {
                        let sel = state.selected_body == naif_id
                            && !matches!(state.camera.mode, CameraMode::LiveEarthSky { .. });
                        let label = if sel {
                            RichText::new(format!("▸ {name}"))
                                .strong()
                                .color(pal.sel_fg)
                                .size(12.0)
                        } else {
                            RichText::new(format!("  {name}"))
                                .color(pal.txt_primary)
                                .size(12.0)
                        };
                        if ui.selectable_label(sel, label).clicked() {
                            cmds.push(HudCommand::FocusBody(naif_id));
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
                    ui.label(
                        RichText::new(format!(
                            "Cosmicflows-4 : {} galaxies\nOpenNGC Gal.  : {} local catalog\nPlanck ΛCDM   : H₀ = 67.4 km/s/Mpc\nUniverse Age  : {:.2} Gyr\nMax Shell     : {:.0} Mpc · D_C(z=1) {:.0} Mpc",
                            state.labs.cosmicflows_count,
                            state.labs.openngc_count,
                            state.labs.universe_age_gyr,
                            state.labs.max_distance_mpc,
                            state.labs.z1_comoving_mpc
                        ))
                        .monospace()
                        .size(9.8)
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
                } else if let Some(b) = state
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
                                "{} Gaia · {} SBDB · {} real maps",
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
                            RichText::new("L: My Location · N: Live Now · S: Live Sky · T: Theme · M: MemKernel · ,: Settings")
                                .size(10.0)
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
