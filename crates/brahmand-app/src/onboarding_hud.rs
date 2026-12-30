//! Wave 33 Visual-First Onboarding, WhatsApp-Style CNSA 2.0 Backup Choice, "What's New" & Settings
//! Re-Entry Overlays (`onboarding_hud.rs`).
//!
//! Renders calm, translucent Spatial Glassmorphism v3 cards directly over the live 1:1 real-physics
//! Earth/Solar System (`#7FD96B` Luminous Sage Dark / `#2E6F2B` Botanical Grove Light) with zero
//! walls of text and strict persistence for `StartupGateState::FirstRun`.

use egui::{Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke};

use brahmand_kernel::{
    BRAHMAND_APP_VERSION, BackupDestinationKind, BrahmandUserPreferences, CURRENT_WHATS_NEW,
    FIRST_RUN_HIGHLIGHTS, FirstRunStep, StartupGateState, TERMS_PRIVACY_ATTRIBUTION_SUMMARY,
};

use crate::hud::{HudCommand, HudTheme, ThemePalette};

/// Live UI state for the Zero-Flash 3-State Startup Gate, Backup Choice & Settings re-entry.
pub struct OnboardingUiState {
    pub startup_gate: StartupGateState,
    pub first_run_step: FirstRunStep,
    pub terms_expanded: bool,
    pub selected_backup: BackupDestinationKind,
    pub custom_folder_buf: String,
    pub backup_status_banner: String,
    pub prefs: BrahmandUserPreferences,
}

impl OnboardingUiState {
    /// Initialize from persisted preferences synchronously before frame 1 (Zero-Flash Startup Gate).
    pub fn from_preferences(prefs: BrahmandUserPreferences) -> Self {
        let startup_gate = prefs.resolve_startup_gate(BRAHMAND_APP_VERSION);
        let selected_backup = if prefs.backup_destination.is_selectable() {
            prefs.backup_destination
        } else {
            BackupDestinationKind::ThisDeviceLocal
        };
        let custom_folder_buf = prefs.custom_backup_folder.clone().unwrap_or_default();
        let backup_status_banner = match (&prefs.last_backup_utc, &prefs.last_backup_sha512_prefix)
        {
            (Some(ts), Some(sha)) => format!(
                "Last CNSA 2.0 vault: {} ({} · SHA-512 {}…)",
                ts,
                selected_backup.label(),
                sha
            ),
            _ => format!(
                "Active vault: {} · CNSA 2.0 (ML-KEM-1024 + AES-256-GCM + ML-DSA-87)",
                selected_backup.label()
            ),
        };
        Self {
            startup_gate,
            first_run_step: FirstRunStep::Welcome,
            terms_expanded: false,
            selected_backup,
            custom_folder_buf,
            backup_status_banner,
            prefs,
        }
    }

    /// Headless capture/benchmark state (`Ready` directly to Solar System without startup modal).
    pub fn ready_headless() -> Self {
        let prefs = BrahmandUserPreferences {
            onboarding_completed: true,
            terms_acknowledged: true,
            last_seen_whats_new_version: Some(BRAHMAND_APP_VERSION.to_string()),
            ..Default::default()
        };
        Self::from_preferences(prefs)
    }
}

fn glass_modal_bg(theme: HudTheme) -> Color32 {
    match theme {
        HudTheme::Dark => Color32::from_rgba_unmultiplied(10, 15, 23, 228),
        HudTheme::Light => Color32::from_rgba_unmultiplied(244, 248, 252, 238),
    }
}

fn subtle_scrim(ctx: &egui::Context, screen_rect: Rect, theme: HudTheme, id: &'static str) {
    // Translucent calm scrim so the live 1:1 photorealistic Earth & starfield stay clearly visible!
    let scrim = ctx.layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::unique(id)));
    scrim.rect_filled(
        screen_rect,
        0.0,
        match theme {
            HudTheme::Dark => Color32::from_rgba_unmultiplied(4, 7, 13, 98),
            HudTheme::Light => Color32::from_rgba_unmultiplied(16, 26, 22, 76),
        },
    );
}

/// Persistent visual-first First-Run overlay (`StartupGateState::FirstRun` — NEVER auto-dismisses).
pub fn draw_first_run_overlay(
    ctx: &egui::Context,
    theme: HudTheme,
    pal: &ThemePalette,
    screen_rect: Rect,
    state: &mut OnboardingUiState,
    cmds: &mut Vec<HudCommand>,
) {
    subtle_scrim(ctx, screen_rect, theme, "wave33_first_run_scrim");
    let card_w = (screen_rect.width() - 80.0).clamp(440.0, 580.0);
    let card_x = (screen_rect.width() - card_w) * 0.5;
    let card_y = ((screen_rect.height() - 560.0) * 0.44).max(48.0);

    egui::Area::new(egui::Id::unique("wave33_first_run_card"))
        .fixed_pos(Pos2::new(card_x, card_y))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            Frame::new()
                .fill(glass_modal_bg(theme))
                .stroke(Stroke::new(1.5, pal.border_accent))
                .corner_radius(CornerRadius::same(20))
                .inner_margin(Margin::same(24))
                .show(ui, |ui| {
                    ui.set_width(card_w);

                    // Top Brand & Step Indicator
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("● Brahmand")
                                .strong()
                                .size(19.0)
                                .color(pal.txt_primary),
                        );
                        ui.label(
                            RichText::new("1:1 REAL-PHYSICS OMNIVERSE")
                                .monospace()
                                .size(10.0)
                                .color(pal.accent),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let step_lbl = match state.first_run_step {
                                FirstRunStep::Welcome => "Step 1 of 2 · Welcome",
                                FirstRunStep::BackupChoice => "Step 2 of 2 · Backup Vault",
                            };
                            ui.label(
                                RichText::new(step_lbl)
                                    .monospace()
                                    .size(10.0)
                                    .color(pal.txt_muted),
                            );
                        });
                    });
                    ui.add_space(4.0);

                    match state.first_run_step {
                        FirstRunStep::Welcome => {
                            ui.label(
                                RichText::new(
                                    "The live universe at true physical scale — local-first, zero mock data.",
                                )
                                .size(12.5)
                                .color(pal.txt_muted),
                            );
                            ui.add_space(14.0);

                            // 3 Ultra-Crisp Visual Highlights
                            for hl in FIRST_RUN_HIGHLIGHTS {
                                Frame::new()
                                    .fill(pal.card_bg)
                                    .stroke(Stroke::new(1.0, pal.border_subtle))
                                    .corner_radius(CornerRadius::same(12))
                                    .inner_margin(Margin::symmetric(14, 10))
                                    .show(ui, |ui| {
                                        ui.set_width(card_w - 28.0);
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(hl.badge)
                                                    .monospace()
                                                    .strong()
                                                    .size(9.5)
                                                    .color(pal.accent),
                                            );
                                            ui.label(
                                                RichText::new(hl.title)
                                                    .strong()
                                                    .size(13.0)
                                                    .color(pal.txt_primary),
                                            );
                                        });
                                        ui.add_space(2.0);
                                        ui.label(
                                            RichText::new(hl.detail)
                                                .size(11.0)
                                                .color(pal.txt_muted),
                                        );
                                    });
                                ui.add_space(8.0);
                            }

                            // Collapsed-by-default Terms, Privacy & Open Scientific Data Attribution
                            draw_terms_disclosure(ui, pal, card_w - 28.0, state.terms_expanded, cmds);
                            ui.add_space(14.0);

                            // Primary Action CTA
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Apache-2.0 · Zero Telemetry")
                                        .monospace()
                                        .size(10.0)
                                        .color(pal.txt_muted),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let btn = egui::Button::new(
                                            RichText::new("Choose Backup & Continue →")
                                                .strong()
                                                .size(12.5)
                                                .color(pal.sel_fg),
                                        )
                                        .fill(pal.sel_bg)
                                        .stroke(Stroke::new(1.0, pal.accent))
                                        .corner_radius(CornerRadius::same(10));
                                        if ui.add(btn).clicked() {
                                            cmds.push(HudCommand::SetFirstRunStep(
                                                FirstRunStep::BackupChoice,
                                            ));
                                        }
                                    },
                                );
                            });
                        }
                        FirstRunStep::BackupChoice => {
                            ui.label(
                                RichText::new("Back Up Your Sky Logs, Locations & Time Bookmarks")
                                    .strong()
                                    .size(14.0)
                                    .color(pal.txt_primary),
                            );
                            ui.label(
                                RichText::new(
                                    "CNSA 2.0 quantum-safe vault (ML-KEM-1024 + AES-256-GCM + ML-DSA-87). Change anytime in Settings.",
                                )
                                .size(11.0)
                                .color(pal.txt_muted),
                            );
                            ui.add_space(10.0);

                            draw_backup_choice_list(
                                ui,
                                pal,
                                card_w - 28.0,
                                state.selected_backup,
                                &mut state.custom_folder_buf,
                                cmds,
                            );

                            ui.add_space(12.0);
                            ui.horizontal(|ui| {
                                if ui
                                    .button(
                                        RichText::new("← Back")
                                            .size(11.5)
                                            .color(pal.txt_primary),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::SetFirstRunStep(FirstRunStep::Welcome));
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let ready = state.selected_backup
                                            != BackupDestinationKind::CustomFolder
                                            || !state.custom_folder_buf.trim().is_empty();
                                        let btn = egui::Button::new(
                                            RichText::new("Start Exploring Brahmand")
                                                .strong()
                                                .size(12.5)
                                                .color(pal.sel_fg),
                                        )
                                        .fill(pal.sel_bg)
                                        .stroke(Stroke::new(1.0, pal.accent))
                                        .corner_radius(CornerRadius::same(10));
                                        if ui.add_enabled(ready, btn).clicked() {
                                            cmds.push(HudCommand::CompleteFirstRunOnboarding);
                                        }
                                    },
                                );
                            });
                        }
                    }
                });
        });
}

/// Versioned "What's New" overlay (shown once per version bump OR re-opened anytime from Settings).
pub fn draw_whats_new_overlay(
    ctx: &egui::Context,
    theme: HudTheme,
    pal: &ThemePalette,
    screen_rect: Rect,
    from_settings: bool,
    cmds: &mut Vec<HudCommand>,
) {
    subtle_scrim(ctx, screen_rect, theme, "wave33_whats_new_scrim");
    let card_w = (screen_rect.width() - 80.0).clamp(420.0, 540.0);
    let card_x = (screen_rect.width() - card_w) * 0.5;
    let card_y = ((screen_rect.height() - 440.0) * 0.44).max(60.0);

    egui::Area::new(egui::Id::unique("wave33_whats_new_card"))
        .fixed_pos(Pos2::new(card_x, card_y))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            Frame::new()
                .fill(glass_modal_bg(theme))
                .stroke(Stroke::new(1.5, pal.border_accent))
                .corner_radius(CornerRadius::same(20))
                .inner_margin(Margin::same(22))
                .show(ui, |ui| {
                    ui.set_width(card_w);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("WHAT'S NEW · v{}", CURRENT_WHATS_NEW.version))
                                .monospace()
                                .strong()
                                .size(10.5)
                                .color(pal.accent),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new("Brahmand Release Notes")
                                    .monospace()
                                    .size(10.0)
                                    .color(pal.txt_muted),
                            );
                        });
                    });
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(CURRENT_WHATS_NEW.headline)
                            .strong()
                            .size(15.5)
                            .color(pal.txt_primary),
                    );
                    ui.add_space(12.0);

                    for item in CURRENT_WHATS_NEW.items {
                        Frame::new()
                            .fill(pal.card_bg)
                            .stroke(Stroke::new(1.0, pal.border_subtle))
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(Margin::symmetric(14, 10))
                            .show(ui, |ui| {
                                ui.set_width(card_w - 28.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(item.badge)
                                            .monospace()
                                            .strong()
                                            .size(9.5)
                                            .color(pal.accent),
                                    );
                                    ui.label(
                                        RichText::new(item.title)
                                            .strong()
                                            .size(12.5)
                                            .color(pal.txt_primary),
                                    );
                                });
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(item.detail)
                                        .size(11.0)
                                        .color(pal.txt_muted),
                                );
                            });
                        ui.add_space(8.0);
                    }

                    ui.add_space(8.0);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let cta = if from_settings {
                            "Back to Settings"
                        } else {
                            "Continue to Solar System"
                        };
                        let btn = egui::Button::new(
                            RichText::new(cta).strong().size(12.5).color(pal.sel_fg),
                        )
                        .fill(pal.sel_bg)
                        .stroke(Stroke::new(1.0, pal.accent))
                        .corner_radius(CornerRadius::same(10));
                        if ui.add(btn).clicked() {
                            if from_settings {
                                cmds.push(HudCommand::OpenSettings);
                            } else {
                                cmds.push(HudCommand::AcknowledgeWhatsNew);
                            }
                        }
                    });
                });
        });
}

/// Settings modal providing anytime re-entry for Backup Choice, "What's New", Terms & Theme.
pub fn draw_settings_overlay(
    ctx: &egui::Context,
    theme: HudTheme,
    pal: &ThemePalette,
    screen_rect: Rect,
    state: &mut OnboardingUiState,
    cmds: &mut Vec<HudCommand>,
) {
    subtle_scrim(ctx, screen_rect, theme, "wave33_settings_scrim");
    let modal_w = (screen_rect.width() - 560.0).clamp(520.0, 660.0);
    let modal_x = (screen_rect.width() - modal_w) * 0.5;

    egui::Area::new(egui::Id::unique("wave33_settings_modal"))
        .fixed_pos(Pos2::new(modal_x, 78.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            Frame::new()
                .fill(glass_modal_bg(theme))
                .stroke(Stroke::new(1.5, pal.border_accent))
                .corner_radius(CornerRadius::same(18))
                .inner_margin(Margin::same(20))
                .show(ui, |ui| {
                    ui.set_width(modal_w);
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "SETTINGS · BRAHMAND v{BRAHMAND_APP_VERSION}"
                                ))
                                .monospace()
                                .size(10.0)
                                .color(pal.accent),
                            );
                            ui.label(
                                RichText::new("Backup Vault, What's New & Scientific Attribution")
                                    .strong()
                                    .size(15.5)
                                    .color(pal.txt_primary),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .button(
                                    RichText::new("Close [,]")
                                        .size(11.5)
                                        .color(pal.txt_primary),
                                )
                                .clicked()
                            {
                                cmds.push(HudCommand::CloseSettingsOrWhatsNew);
                            }
                        });
                    });
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(8.0);

                    egui::ScrollArea::vertical()
                        .max_height((screen_rect.height() - 230.0).max(340.0))
                        .show(ui, |ui| {
                            // 1. WhatsApp-Style CNSA 2.0 Backup Choice
                            ui.label(
                                RichText::new(
                                    "CNSA 2.0 ENCRYPTED BACKUP DESTINATION (ML-KEM-1024 + AES-256-GCM + ML-DSA-87)",
                                )
                                .monospace()
                                .size(10.0)
                                .color(pal.accent),
                            );
                            ui.add_space(4.0);
                            draw_backup_choice_list(
                                ui,
                                pal,
                                modal_w - 24.0,
                                state.selected_backup,
                                &mut state.custom_folder_buf,
                                cmds,
                            );
                            ui.add_space(6.0);
                            Frame::new()
                                .fill(pal.card_bg)
                                .stroke(Stroke::new(1.0, pal.border_accent))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.set_width(modal_w - 24.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&state.backup_status_banner)
                                                .monospace()
                                                .size(10.0)
                                                .color(pal.txt_muted),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                let ready = state.selected_backup
                                                    != BackupDestinationKind::CustomFolder
                                                    || !state.custom_folder_buf.trim().is_empty();
                                                if ui
                                                    .add_enabled(
                                                        ready,
                                                        egui::Button::new(
                                                            RichText::new("Back Up Now")
                                                                .strong()
                                                                .size(11.0)
                                                                .color(pal.sel_fg),
                                                        )
                                                        .fill(pal.sel_bg),
                                                    )
                                                    .clicked()
                                                {
                                                    cmds.push(HudCommand::RunBackupNow);
                                                }
                                            },
                                        );
                                    });
                                });

                            ui.add_space(12.0);
                            ui.separator();
                            ui.add_space(8.0);

                            // 2. Quick Re-Entry Actions ("What's New", Welcome, Theme)
                            ui.label(
                                RichText::new("RELEASE NOTES, APPEARANCE & WELCOME")
                                    .monospace()
                                    .size(10.0)
                                    .color(pal.accent),
                            );
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(
                                        RichText::new(format!(
                                            "Open \"What's New\" (v{BRAHMAND_APP_VERSION})"
                                        ))
                                        .size(11.5)
                                        .color(pal.accent),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::OpenWhatsNewFromSettings);
                                }
                                if ui
                                    .button(
                                        RichText::new("Replay First-Time Welcome")
                                            .size(11.5)
                                            .color(pal.txt_primary),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::ReplayFirstRunWelcome);
                                }
                                let theme_btn = match theme {
                                    HudTheme::Dark => "Switch to Light (Botanical Grove)",
                                    HudTheme::Light => "Switch to Dark (Luminous Sage)",
                                };
                                if ui
                                    .button(
                                        RichText::new(theme_btn)
                                            .size(11.5)
                                            .color(pal.txt_primary),
                                    )
                                    .clicked()
                                {
                                    cmds.push(HudCommand::ToggleTheme);
                                }
                            });

                            ui.add_space(10.0);
                            // 3. Expandable Terms, Privacy & Open Scientific Data Attribution
                            draw_terms_disclosure(
                                ui,
                                pal,
                                modal_w - 24.0,
                                state.terms_expanded,
                                cmds,
                            );
                        });
                });
        });
}

fn draw_terms_disclosure(
    ui: &mut egui::Ui,
    pal: &ThemePalette,
    width: f32,
    expanded: bool,
    cmds: &mut Vec<HudCommand>,
) {
    Frame::new()
        .fill(pal.card_bg)
        .stroke(Stroke::new(1.0, pal.border_subtle))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(width);
            let arrow = if expanded { "▾" } else { "▸" };
            if ui
                .button(
                    RichText::new(format!(
                        "{arrow} Terms, Privacy & Open Scientific Data Attribution (Apache-2.0 · NASA JPL · IAU · Gaia)"
                    ))
                    .size(10.5)
                    .color(pal.txt_primary),
                )
                .clicked()
            {
                cmds.push(HudCommand::ToggleTermsExpanded);
            }
            if expanded {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(TERMS_PRIVACY_ATTRIBUTION_SUMMARY)
                        .size(10.2)
                        .color(pal.txt_muted),
                );
            }
        });
}

fn draw_backup_choice_list(
    ui: &mut egui::Ui,
    pal: &ThemePalette,
    width: f32,
    selected: BackupDestinationKind,
    custom_folder_buf: &mut String,
    cmds: &mut Vec<HudCommand>,
) {
    for &dest in BackupDestinationKind::ALL {
        let is_selected = dest == selected && dest.is_selectable();
        let enabled = dest.is_selectable();
        let stroke = if is_selected {
            Stroke::new(1.4, pal.accent)
        } else {
            Stroke::new(1.0, pal.border_subtle)
        };
        Frame::new()
            .fill(pal.card_bg)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(width);
                ui.horizontal(|ui| {
                    let marker = if is_selected { "●" } else { "○" };
                    let title_col = if !enabled {
                        pal.txt_muted
                    } else if is_selected {
                        pal.accent
                    } else {
                        pal.txt_primary
                    };
                    let resp = ui.add_enabled(
                        enabled,
                        egui::Button::selectable(
                            is_selected,
                            RichText::new(format!("{marker} {}", dest.label()))
                                .strong()
                                .size(12.0)
                                .color(title_col),
                        ),
                    );
                    if resp.clicked() && enabled {
                        cmds.push(HudCommand::SelectBackupDestination(dest));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let badge_col = if enabled { pal.accent } else { pal.gold };
                        ui.label(
                            RichText::new(dest.badge())
                                .monospace()
                                .size(9.5)
                                .color(badge_col),
                        );
                    });
                });
                ui.label(
                    RichText::new(dest.subtitle())
                        .size(10.2)
                        .color(pal.txt_muted),
                );
                if dest == BackupDestinationKind::CustomFolder && is_selected {
                    ui.add_space(4.0);
                    ui.add(
                        egui::TextEdit::singleline(custom_folder_buf)
                            .desired_width(width - 12.0)
                            .hint_text("Enter backup folder path (e.g. ~/Documents/BrahmandBackups)"),
                    );
                }
            });
        ui.add_space(5.0);
    }
}
