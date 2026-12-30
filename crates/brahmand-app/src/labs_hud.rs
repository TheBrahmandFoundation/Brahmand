//! Milestones 2–5 Interactive Spatial Glassmorphism Workbenches (`labs_hud.rs`):
//! - `M2.02`: Live NASA Exoplanet Explorer + Genuine Box Least Squares (BLS) Transit Plot & RV Lab
//! - `M4.01`: Deep Past & Future Time Scrubber (`-13,200 .. +17,191` yr `ΔT`, Precession, Gaia PM)
//! - `M5.01` / `M5.02` / `M5.03`: 1930 Dandi AR Time-Window, NIST/CODATA Euler–Bernoulli FEM Beam
//!   Deflection Plotter, Rashtreeya/MinistersOfState Policy Bridge & 9-Target Cross-Platform XR Matrix.

use egui::{Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Vec2};

use brahmand_kernel::{
    BlsDetectionResult, CantileverFemSolution, DANDI_1930_MARCH_ROUTE, HabitableZoneAu,
    NIST_MATERIALS, PlatformTarget, PolicyImpactReport, PrecessionNutationState,
};

use crate::hud::{HudCommand, HudTheme, ThemePalette};

/// Active top-level cosmic scale mode (`1 mm -> 10^26 m`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CosmicScaleTab {
    SolarSystem,
    MilkyWayGalaxy,
    ExtragalacticCosmos,
}

/// Active floating Spatial Glassmorphism modal workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UniverseOverlay {
    None,
    MemKernelF03,
    ExoplanetLabM2,
    DeepTimeM4,
    EarthMaterialsLabM5,
    Settings,
    WhatsNew,
}

/// Precomputed real-catalog telemetry & live solver results displayed in M2–M5 workbenches.
#[derive(Debug, Clone)]
pub struct OmniverseLabsData {
    // M2.01 Milky Way
    pub openngc_count: usize,
    pub nebula_count: usize,
    pub cluster_count: usize,
    pub gaia_nearby_count: usize,
    pub mw_vc_sun_km_s: f64,
    // M2.02 Exoplanet Discovery Lab
    pub confirmed_exoplanets_count: usize,
    pub tess_toi_count: usize,
    pub real_lc_points: usize,
    pub real_lc_depth_ppm: f64,
    pub bls_result: Option<BlsDetectionResult>,
    pub rv_51peg_m_earth: f64,
    pub solar_hz: HabitableZoneAu,
    pub featured_exoplanets: Vec<(String, String, f64, f64, f64)>,
    // M3.01 Extragalactic Cosmos
    pub cosmicflows_count: usize,
    pub max_distance_mpc: f64,
    pub universe_age_gyr: f64,
    pub z1_comoving_mpc: f64,
    // M4.01 Deep Time
    pub deep_time_year: f64,
    pub precession: PrecessionNutationState,
    // M5.01 + M5.02 + M5.03 Earth, Living History, NIST FEM & Policy
    pub ne_places_count: usize,
    pub ne_coastlines_count: usize,
    pub dandi_route_km: f64,
    pub dandi_s2_cell: u64,
    pub dandi_sun_alt_deg: f64,
    pub dandi_sun_az_deg: f64,
    pub selected_material_idx: usize,
    pub fem_solution: Option<CantileverFemSolution>,
    pub policy_report: PolicyImpactReport,
}

fn draw_modal_shell(
    ctx: &egui::Context,
    theme: HudTheme,
    pal: &ThemePalette,
    id: &'static str,
    screen_rect: Rect,
    width_max: f32,
    content: impl FnOnce(&mut egui::Ui, f32),
) {
    let scrim_painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Middle,
        egui::Id::unique("labs_modal_scrim"),
    ));
    scrim_painter.rect_filled(
        screen_rect,
        0.0,
        match theme {
            HudTheme::Dark => Color32::from_rgba_unmultiplied(4, 7, 12, 152),
            HudTheme::Light => Color32::from_rgba_unmultiplied(15, 24, 20, 118),
        },
    );
    let modal_bg = match theme {
        HudTheme::Dark => Color32::from_rgba_unmultiplied(9, 13, 21, 246),
        HudTheme::Light => Color32::from_rgba_unmultiplied(244, 248, 252, 248),
    };
    let modal_w = (screen_rect.width() - 580.0).clamp(680.0, width_max);
    let modal_x = (screen_rect.width() - modal_w) * 0.5;
    egui::Area::new(egui::Id::unique(id))
        .fixed_pos(Pos2::new(modal_x, 82.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            Frame::new()
                .fill(modal_bg)
                .stroke(Stroke::new(1.5, pal.border_accent))
                .corner_radius(CornerRadius::same(16))
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    ui.set_width(modal_w);
                    content(ui, modal_w);
                });
        });
}

/// Draw `M2.02` Live Exoplanet Explorer & Genuine Box Least Squares (BLS) Transit Discovery Lab.
pub fn draw_exoplanet_lab_modal(
    ctx: &egui::Context,
    theme: HudTheme,
    pal: &ThemePalette,
    screen_rect: Rect,
    labs: &OmniverseLabsData,
    cmds: &mut Vec<HudCommand>,
) {
    draw_modal_shell(ctx, theme, pal, "m2_exoplanet_lab", screen_rect, 1020.0, |ui, modal_w| {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("M2.02 · LIVE NASA EXOPLANET ARCHIVE + BLS TRANSIT & RV DISCOVERY LAB")
                        .monospace()
                        .size(10.5)
                        .color(pal.accent),
                );
                ui.label(
                    RichText::new(format!(
                        "{} Confirmed Exoplanets · {} TESS TOIs · {} Real Photometric Points",
                        labs.confirmed_exoplanets_count, labs.tess_toi_count, labs.real_lc_points
                    ))
                    .strong()
                    .size(15.0)
                    .color(pal.txt_primary),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button(RichText::new("Close [Esc]").size(11.5).color(pal.txt_primary))
                    .clicked()
                {
                    cmds.push(HudCommand::SetOverlay(UniverseOverlay::None));
                }
            });
        });
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        ui.columns(2, |cols| {
            // Left: Live BLS Phase-Folded Transit Lightcurve Plot
            cols[0].label(
                RichText::new("BOX LEAST SQUARES (BLS) PHASE-FOLDED TRANSIT LIGHTCURVE")
                    .monospace()
                    .size(10.5)
                    .color(pal.accent),
            );
            if let Some(bls) = &labs.bls_result {
                cols[0].label(
                    RichText::new(format!(
                        "Recovered Period: {:.5} d  |  Depth: {:.0} ppm  |  SDE: {:.1}  |  R_p: {:.2} R_earth",
                        bls.best_period_days,
                        bls.transit_depth_ppm,
                        bls.sde,
                        bls.inferred_planet_radius_earth
                    ))
                    .monospace()
                    .size(10.5)
                    .color(pal.txt_primary),
                );
                cols[0].add_space(4.0);
                let plot_w = (modal_w * 0.48).max(280.0);
                let plot_h = 185.0;
                let (rect, _) = cols[0].allocate_exact_size(Vec2::new(plot_w, plot_h), egui::Sense::hover());
                let p = cols[0].painter();
                p.rect_filled(rect, 8.0, pal.card_bg);
                p.rect_stroke(rect, 8.0, Stroke::new(1.0, pal.border_subtle), egui::StrokeKind::Inside);

                let pad = 16.0;
                let inner = rect.shrink(pad);
                let f_min = bls
                    .folded_curve
                    .iter()
                    .map(|c| c.1)
                    .fold(1.0_f64, f64::min)
                    .min(0.982);
                let f_max = 1.003_f64;
                let span_y = (f_max - f_min).max(0.005);

                // Baseline 1.000 flux line
                let y_base = inner.top() + ((f_max - 1.0) / span_y) as f32 * inner.height();
                p.line_segment(
                    [Pos2::new(inner.left(), y_base), Pos2::new(inner.right(), y_base)],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(200, 214, 229, 80)),
                );

                let mut prev: Option<Pos2> = None;
                for &(phase, flux) in &bls.folded_curve {
                    let x = inner.left() + (phase as f32) * inner.width();
                    let y = inner.top() + (((f_max - flux) / span_y).clamp(0.0, 1.0) as f32) * inner.height();
                    let pt = Pos2::new(x, y);
                    if let Some(p0) = prev {
                        p.line_segment([p0, pt], Stroke::new(1.8, pal.accent));
                    }
                    p.circle_filled(pt, 2.3, pal.ring_t);
                    prev = Some(pt);
                }
                p.text(
                    Pos2::new(inner.left() + 4.0, inner.bottom() - 2.0),
                    egui::Align2::LEFT_BOTTOM,
                    "Phase 0.0 -> 1.0 (Transit Centered at 0.5) · Kovács-Zucker-Mazeh (2002)",
                    egui::FontId::monospace(9.5),
                    pal.txt_muted,
                );
            }
            cols[0].add_space(6.0);
            cols[0].label(
                RichText::new(format!(
                    "Real VizieR XO-1b Photometry (Holman+ 2006): {} pts · Measured Dip {:.0} ppm",
                    labs.real_lc_points, labs.real_lc_depth_ppm
                ))
                .monospace()
                .size(10.0)
                .color(pal.txt_muted),
            );
            cols[0].label(
                RichText::new(format!(
                    "Radial Velocity Lomb-Scargle (51 Peg b): M sin i = {:.1} M_earth · Solar HZ [{:.2}..{:.2} AU]",
                    labs.rv_51peg_m_earth,
                    labs.solar_hz.runaway_greenhouse_au,
                    labs.solar_hz.max_greenhouse_au
                ))
                .monospace()
                .size(10.0)
                .color(pal.gold),
            );

            // Right: Verified NASA Exoplanet Archive Table
            cols[1].label(
                RichText::new("CONFIRMED NASA EXOPLANETS (pscomppars SHA-256 LOCKED)")
                    .monospace()
                    .size(10.5)
                    .color(pal.ring_t),
            );
            cols[1].add_space(4.0);
            Frame::new()
                .fill(pal.card_bg)
                .stroke(Stroke::new(1.0, pal.border_subtle))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(10))
                .show(&mut cols[1], |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{:<18} {:>7} {:>8} {:>6}",
                            "PLANET", "DIST ly", "PER d", "R_e"
                        ))
                        .monospace()
                        .size(10.0)
                        .color(pal.accent),
                    );
                    ui.separator();
                    for (name, _host, dist_ly, per, rad) in labs.featured_exoplanets.iter().take(11) {
                        ui.label(
                            RichText::new(format!(
                                "{:<18} {:>7.1} {:>8.2} {:>6.2}",
                                &name[..name.len().min(18)],
                                dist_ly,
                                per,
                                rad
                            ))
                            .monospace()
                            .size(10.2)
                            .color(pal.txt_primary),
                        );
                    }
                });
        });
    });
}

/// Draw `M4.01` Deep Past & Future Time Corrections Scrubber (`-13,200 .. +17,191` yr).
pub fn draw_deep_time_modal(
    ctx: &egui::Context,
    theme: HudTheme,
    pal: &ThemePalette,
    screen_rect: Rect,
    labs: &OmniverseLabsData,
    cmds: &mut Vec<HudCommand>,
) {
    draw_modal_shell(ctx, theme, pal, "m4_deep_time_modal", screen_rect, 860.0, |ui, _| {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("M4.01 · DEEP PAST & FUTURE TIME CORRECTIONS (-13,200 .. +17,191 YR DE441 SPAN)")
                        .monospace()
                        .size(10.5)
                        .color(pal.accent),
                );
                ui.label(
                    RichText::new("Morrison-Stephenson ΔT · IAU 2006/2000A Precession & Nutation · 3D Gaia Proper Motion")
                        .strong()
                        .size(15.0)
                        .color(pal.txt_primary),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button(RichText::new("Close [Esc]").size(11.5).color(pal.txt_primary))
                    .clicked()
                {
                    cmds.push(HudCommand::SetOverlay(UniverseOverlay::None));
                }
            });
        });
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            for &(lbl, yr) in &[
                ("-2800 BCE · Thuban Pole", -2800.0),
                ("1930 CE · Dandi March", 1930.26),
                ("2026 CE · Live Epoch", 2026.99),
                ("+7500 CE · Alderamin", 7500.0),
                ("+14000 CE · Vega Pole", 14_000.0),
            ] {
                let active = (labs.deep_time_year - yr).abs() < 25.0;
                if ui
                    .selectable_label(
                        active,
                        RichText::new(lbl)
                            .size(11.0)
                            .color(if active { pal.sel_fg } else { pal.txt_primary }),
                    )
                    .clicked()
                {
                    cmds.push(HudCommand::JumpDeepTimeYear(yr));
                }
            }
        });
        ui.add_space(10.0);

        let p = &labs.precession;
        Frame::new()
            .fill(pal.card_bg)
            .stroke(Stroke::new(1.0, pal.border_accent))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "Active Astronomical Year : {:+.2}   |   Earth Rotation ΔT (TT - UT1) : {:+.1} s",
                        p.year, p.delta_t_s
                    ))
                    .monospace()
                    .size(11.5)
                    .color(pal.accent),
                );
                ui.label(
                    RichText::new(format!(
                        "North Celestial Pole J2000: RA {:.2}°  Dec {:+.2}°  |  True Obliquity ε = {:.4}°",
                        p.ncp_ra_j2000_deg, p.ncp_dec_j2000_deg, p.obliquity_deg
                    ))
                    .monospace()
                    .size(11.0)
                    .color(pal.txt_primary),
                );
                ui.label(
                    RichText::new(format!(
                        "Accumulated Precession   : {:+.2}°  |  IAU 2000A Nutation Δψ = {:+.2}\"  Δε = {:+.2}\"",
                        p.precession_angle_deg, p.nutation_psi_arcsec, p.nutation_eps_arcsec
                    ))
                    .monospace()
                    .size(10.5)
                    .color(pal.txt_muted),
                );
                ui.label(
                    RichText::new(format!(
                        "3D Gaia DR3 Proper Motion: {} all-sky stars propagated on Apple Silicon Metal GPU!",
                        labs.gaia_nearby_count
                    ))
                    .monospace()
                    .size(10.5)
                    .color(pal.ring_t),
                );
            });
    });
}

/// Draw `M5.01` + `M5.02` + `M5.03` Earth AR Time-Window (Dandi 1930), NIST FEM Lab, Policy & XR Matrix.
pub fn draw_earth_materials_lab_modal(
    ctx: &egui::Context,
    theme: HudTheme,
    pal: &ThemePalette,
    screen_rect: Rect,
    labs: &OmniverseLabsData,
    cmds: &mut Vec<HudCommand>,
) {
    draw_modal_shell(ctx, theme, pal, "m5_earth_fem_lab", screen_rect, 1100.0, |ui, modal_w| {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("M5.01 · M5.02 · M5.03 — EARTH AR TIME-WINDOW · NIST FEM MATERIALS LAB · POLICY & SPATIAL XR")
                        .monospace()
                        .size(10.5)
                        .color(pal.accent),
                );
                ui.label(
                    RichText::new("10^26 m -> 1 m WGS84/S2/OGC 3D Tiles · 1930 Dandi Satyagraha · Euler-Bernoulli FEM · 9-Target XR HAL")
                        .strong()
                        .size(14.5)
                        .color(pal.txt_primary),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button(RichText::new("Close [Esc]").size(11.5).color(pal.txt_primary))
                    .clicked()
                {
                    cmds.push(HudCommand::SetOverlay(UniverseOverlay::None));
                }
            });
        });
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(8.0);

        ui.columns(3, |cols| {
            // Column 1: M5.01 AR Time-Window (1930 Dandi March)
            Frame::new()
                .fill(pal.card_bg)
                .stroke(Stroke::new(1.0, pal.ring_u))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(10))
                .show(&mut cols[0], |ui| {
                    ui.label(
                        RichText::new("M5.01 · AR TIME-WINDOW (1930 DANDI)")
                            .monospace()
                            .size(10.0)
                            .color(pal.ring_u),
                    );
                    ui.label(
                        RichText::new("1930-04-06 06:30 IST · Dandi Beach")
                            .strong()
                            .size(12.0)
                            .color(pal.txt_primary),
                    );
                    ui.label(
                        RichText::new(format!(
                            "WGS84 : 20.8842°N, 72.7963°E\nS2 L30: 0x{:016x}\nDE440 Dawn Sun: Alt {:+.2}° Az {:.1}°\nSabarmati->Dandi: {:.0} km ({} stops)\nNatural Earth: {} cities · {} coasts",
                            labs.dandi_s2_cell,
                            labs.dandi_sun_alt_deg,
                            labs.dandi_sun_az_deg,
                            labs.dandi_route_km,
                            DANDI_1930_MARCH_ROUTE.len(),
                            labs.ne_places_count,
                            labs.ne_coastlines_count
                        ))
                        .monospace()
                        .size(9.8)
                        .color(pal.txt_muted),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("[T] Source: CWMG Vol. 43 (6 April 1930) — locked in Ava MemKernel [T] ring against [A] alteration.")
                            .size(9.8)
                            .color(pal.txt_primary),
                    );
                });

            // Column 2: M5.02 Real-World NIST/CODATA Euler-Bernoulli FEM Beam Lab
            Frame::new()
                .fill(pal.card_bg)
                .stroke(Stroke::new(1.0, pal.ring_t))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(10))
                .show(&mut cols[1], |ui| {
                    ui.label(
                        RichText::new("M5.02 · NIST/CODATA FEM STRUCTURAL LAB")
                            .monospace()
                            .size(10.0)
                            .color(pal.ring_t),
                    );
                    ui.horizontal_wrapped(|ui| {
                        for (idx, mat) in NIST_MATERIALS.iter().take(4).enumerate() {
                            let act = idx == labs.selected_material_idx;
                            if ui
                                .selectable_label(
                                    act,
                                    RichText::new(mat.id)
                                        .monospace()
                                        .size(9.5)
                                        .color(if act { pal.sel_fg } else { pal.txt_primary }),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::SelectFemMaterial(idx));
                            }
                        }
                    });
                    if let Some(sol) = &labs.fem_solution {
                        let mat = &NIST_MATERIALS[labs.selected_material_idx.min(NIST_MATERIALS.len() - 1)];
                        ui.label(
                            RichText::new(format!(
                                "{}\nE={:.1} GPa · σ_y={:.0} MPa · ρ={:.0} kg/m³\nTip w={:.3} mm · SF={:.2} · f1={:.1} Hz",
                                mat.name,
                                mat.youngs_modulus_pa / 1e9,
                                mat.yield_strength_pa / 1e6,
                                mat.density_kg_m3,
                                sol.tip_deflection_m * 1_000.0,
                                sol.safety_factor,
                                sol.fundamental_freq_hz
                            ))
                            .monospace()
                            .size(9.8)
                            .color(pal.txt_primary),
                        );
                        // Live Vector Plot of Euler-Bernoulli FEM Cantilever Deflection Curve!
                        let pw = (modal_w * 0.28).max(180.0);
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(pw, 74.0), egui::Sense::hover());
                        let p = ui.painter();
                        p.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(8, 12, 18, 180));
                        let inner = rect.shrink(10.0);
                        let max_w = sol.tip_deflection_m.abs().max(1e-9);
                        let max_x = sol.nodal_deflections.last().map(|d| d.0).unwrap_or(4.0).max(1e-6);
                        // Undeformed dashed reference axis
                        p.line_segment(
                            [Pos2::new(inner.left(), inner.top() + 6.0), Pos2::new(inner.right(), inner.top() + 6.0)],
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(200, 214, 229, 75)),
                        );
                        let mut prev: Option<Pos2> = None;
                        for &(x_m, w_m) in &sol.nodal_deflections {
                            let sx = inner.left() + (x_m / max_x) as f32 * inner.width();
                            let sy = inner.top() + 6.0 + (w_m.abs() / max_w) as f32 * (inner.height() - 12.0);
                            let pt = Pos2::new(sx, sy);
                            if let Some(p0) = prev {
                                p.line_segment([p0, pt], Stroke::new(2.2, pal.accent));
                            }
                            p.circle_filled(pt, 2.2, pal.gold);
                            prev = Some(pt);
                        }
                    }
                });

            // Column 3: M5.02 Law/Policy Bridge & M5.03 Cross-Platform Spatial XR HAL
            Frame::new()
                .fill(pal.card_bg)
                .stroke(Stroke::new(1.0, pal.ring_a))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(10))
                .show(&mut cols[2], |ui| {
                    ui.label(
                        RichText::new("M5.02 POLICY BRIDGE · M5.03 SPATIAL XR HAL")
                            .monospace()
                            .size(10.0)
                            .color(pal.ring_a),
                    );
                    let pol = &labs.policy_report;
                    ui.label(
                        RichText::new(format!(
                            "Region: {} ({} yr)\nCO2 Abatement: -{:.1}% · Clean Grid: {:.1}%\nGDP Growth: +{:.1}% · Coastal Resil: {:.2}\nBridge: Rashtreeya + MinistersOfState",
                            pol.region_name,
                            pol.horizon_years,
                            pol.projected_co2_reduction_pct,
                            pol.clean_grid_share_pct,
                            pol.cumulative_gdp_growth_pct,
                            pol.coastal_resilience_index
                        ))
                        .monospace()
                        .size(9.8)
                        .color(pal.txt_primary),
                    );
                    ui.add_space(4.0);
                    ui.separator();
                    let avp = PlatformTarget::AppleVisionProCompositor.profile();
                    let axr = PlatformTarget::AndroidXrOpenXr11.profile();
                    let mq = PlatformTarget::MetaQuestHorizonOpenXr.profile();
                    let gl = PlatformTarget::OpticalArGlassesGlimmer.profile();
                    ui.label(
                        RichText::new(format!(
                            "9/9 Cross-Platform HAL Ready:\n• Vision Pro: {} Hz Stereo ({:.0} mm IPD)\n• Android XR: {} Hz {}\n• Meta Quest: {} Hz Stereo Passthrough\n• AR Glasses: {} Hz Additive #000000\n• Desktop: macOS Metal · Win DX12 · Omega",
                            avp.target_refresh_hz,
                            avp.default_ipd_m * 1_000.0,
                            axr.target_refresh_hz,
                            axr.xr_runtime,
                            mq.target_refresh_hz,
                            gl.target_refresh_hz
                        ))
                        .monospace()
                        .size(9.5)
                        .color(pal.txt_muted),
                    );
                });
        });
    });
}
