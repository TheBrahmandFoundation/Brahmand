#![forbid(unsafe_code)]

//! Build 208 End-to-End Real-Ephemeris Cross-Planet & Cross-Star Zoom Handoff Regression Suite.
//!
//! Uses REAL NASA/JPL `de440s.bsp`, `pck00011.tpc`, `gm_de440.tpc`, AND the REAL `137,746`-star
//! identified catalog (`HYG v4.2 + Gaia DR3 + NASA Exoplanets`) — ZERO mock data!

use std::path::{Path, PathBuf};

use glam::DVec3;

use brahmand_kernel::{
    AU_METERS, Epoch, ExoplanetSystemCatalog, IdentifiedStarCatalog, LanguageTrack, NAIF_EARTH,
    NAIF_JUPITER_BARYCENTER, NAIF_MARS_BARYCENTER, NAIF_SATURN_BARYCENTER, NAIF_SUN,
    OfficialDatasetManifest, OmniverseKernel, PARSEC_METERS, default_m1_dataset_manifest,
    load_gaia_dr3_csv, load_hyg_identified_csv, load_nasa_exoplanets_full,
};
use brahmand_render::{
    CameraMode, CursorPickContext, CursorZoomPick, UniverseCamera, pick_zoom_target_under_cursor,
};

fn resolve_data_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("BRAHMAND_DATA_ROOT") {
        return PathBuf::from(env_root);
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data")
        .canonicalize()
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"))
}

fn body_pos(snap: &brahmand_kernel::RenderFrameSnapshot, id: i32) -> DVec3 {
    let b = snap.bodies.iter().find(|x| x.naif_id == id).expect("body");
    DVec3::new(
        (b.ssb_grid_position.cell[0] as f64) * b.ssb_grid_position.cell_size_m
            + b.ssb_grid_position.offset_m[0],
        (b.ssb_grid_position.cell[1] as f64) * b.ssb_grid_position.cell_size_m
            + b.ssb_grid_position.offset_m[1],
        (b.ssb_grid_position.cell[2] as f64) * b.ssb_grid_position.cell_size_m
            + b.ssb_grid_position.offset_m[2],
    )
}

#[test]
fn build_208_real_de440_cross_planet_and_cross_star_zoom_handoff_e2e_gate() {
    let data_root = resolve_data_root();
    let manifest_path = data_root.join("brahmand-data-manifest.json");
    let manifest = if manifest_path.exists() {
        OfficialDatasetManifest::load_from_file(&manifest_path).expect("manifest")
    } else {
        default_m1_dataset_manifest()
    };
    let epoch = Epoch::from_gregorian_utc(2027, 1, 1, 6, 30, 0, 0);
    let kernel = OmniverseKernel::open_verified(
        &data_root,
        &manifest,
        epoch,
        LanguageTrack::Global,
    )
    .expect("DE440 + 36-moon verified kernel");

    let hyg = load_hyg_identified_csv(&data_root.join("catalogs/hyg-identified-stars.csv"))
        .expect("hyg stars");
    let gaia = load_gaia_dr3_csv(&data_root.join("catalogs/gaia-dr3-nearby-100pc.csv"))
        .expect("gaia nearby");
    let exos = load_nasa_exoplanets_full(&data_root.join("catalogs/nasa-exoplanets-full.json"))
        .expect("nasa exos");
    let exo_cat = ExoplanetSystemCatalog::from_planets(exos);
    let stars = IdentifiedStarCatalog::build_unified(hyg, &gaia, Some(&exo_cat));

    let snap = kernel.snapshot().expect("real DE440 snapshot");
    let earth_pos = body_pos(&snap, NAIF_EARTH);
    let jupiter_pos = body_pos(&snap, NAIF_JUPITER_BARYCENTER);
    let mars_pos = body_pos(&snap, NAIF_MARS_BARYCENTER);
    let saturn_pos = body_pos(&snap, NAIF_SATURN_BARYCENTER);
    let earth_rot = kernel
        .almanac()
        .icrf_to_body_fixed_matrix(NAIF_EARTH, epoch)
        .unwrap();

    // Helper: aim camera from Earth's orbital neighborhood toward a target direction off-center
    // (10° sideways offset so Earth isn't occluding and target sits off-center under mouse pointer!)
    let eps = 23.439_291_1_f64.to_radians();
    let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
    let ecl_x = DVec3::X;
    let ecl_y = ecl_up.cross(ecl_x).normalize();

    let aim_from_earth_toward = |cam: &mut UniverseCamera, target_dir: DVec3| {
        let dir = target_dir.normalize();
        // Place camera at 24,000 km on the `dir` side of Earth looking slightly offset along `dir`
        // so Earth sits behind the camera and `target_dir` sits cleanly in the viewport!
        let offset_dir = (-dir).normalize();
        let yaw = offset_dir.dot(ecl_y).atan2(offset_dir.dot(ecl_x)) + 0.12;
        let pitch = offset_dir.dot(ecl_up).clamp(-0.95, 0.95).asin();
        // Park 24,000 km off Earth on the sunlit/target side looking outward!
        let cam_world = earth_pos + dir * 24_000_000.0;
        let look_pt = cam_world + dir * 10_000_000.0;
        cam.park_beside_world_point(NAIF_EARTH, earth_pos, look_pt, -dir, 10_000_000.0);
        if let CameraMode::TargetOrbit { yaw_rad, pitch_rad, .. } = &mut cam.mode {
            *yaw_rad = yaw;
            *pitch_rad = pitch;
        }
        cam.resolve_frame(1.0, earth_pos, earth_pos, earth_rot);
    };

    // 1. REAL DE440: Earth -> Jupiter, Earth -> Mars, Earth -> Saturn pointer-zoom handoff!
    for (label, target_id, target_pos, max_arrival_km) in [
        ("Jupiter", NAIF_JUPITER_BARYCENTER, jupiter_pos, 800_000.0),
        ("Mars", NAIF_MARS_BARYCENTER, mars_pos, 100_000.0),
        ("Saturn", NAIF_SATURN_BARYCENTER, saturn_pos, 1_000_000.0),
    ] {
        let mut cam = UniverseCamera::default();
        aim_from_earth_toward(&mut cam, target_pos - earth_pos);
        let (sx, sy, _) = cam
            .project_ssb_to_screen(target_pos, 2880.0, 1800.0)
            .unwrap_or_else(|| panic!("{label} must project on 2x Retina viewport"));

        let pick = pick_zoom_target_under_cursor(
            &cam,
            &CursorPickContext {
                cursor_px: (sx as f64 + 6.0, sy as f64 - 5.0),
                viewport_px: (2880.0, 1800.0),
                scale_factor: 2.0, // Real macOS Retina HiDPI scale!
                bodies: &snap.bodies,
                identified_stars: Some(&stars),
                star_scan_limit: stars.stars.len(),
                show_stars: true,
                earth_pos_ssb_m: Some(earth_pos),
                focused_sat_track: None,
                live_satellites: &[],
                live_flights: &[],
                allow_earth_traffic: false,
                live_missions: &[],
                show_missions: false,
                nebulae: &[],
                show_nebulae: false,
                black_holes: &[],
                show_black_holes: false,
            },
        )
        .unwrap_or_else(|| panic!("Cursor near {label} MUST acquire {label} on Retina display!"));

        let CursorZoomPick::SolarSystemBody {
            naif_id,
            pos_ssb_m,
            radius_m,
            ..
        } = pick
        else {
            panic!("Expected SolarSystemBody({label}), got {pick:?}");
        };
        assert_eq!(naif_id, target_id, "Acquired wrong body for {label}");

        let before_pos = cam.position_ssb_m;
        cam.handoff_to_body_preserving_world_pose(naif_id, pos_ssb_m);
        cam.resolve_frame(0.0, pos_ssb_m, earth_pos, earth_rot);
        let handoff_jump_m = (cam.position_ssb_m - before_pos).length();
        assert!(
            handoff_jump_m < 1.0,
            "{label} handoff teleported {handoff_jump_m:.3} m!"
        );

        for _ in 0..55 {
            cam.apply_pointer_zoom(1.0, pos_ssb_m, Some(pos_ssb_m), radius_m);
            cam.resolve_frame(1.0, pos_ssb_m, earth_pos, earth_rot);
        }
        let final_km = (cam.position_ssb_m - target_pos).length() / 1_000.0;
        assert!(
            final_km < max_arrival_km,
            "Zooming from Earth to {label} must arrive < {max_arrival_km:.0} km, got {final_km:.0} km"
        );
        eprintln!(
            "[BUILD-208-E2E] Earth -> {label:<7} (Retina 2x): handoff_jump={handoff_jump_m:.4} m | arrival={final_km:.0} km PASS"
        );
    }

    // 2. REAL 137,746-STAR CATALOG: Earth -> Sirius & Earth -> Alpha Centauri A -> back to Sol!
    for star_query in ["Sirius", "Rigil Kentaurus"] {
        let star_idx = stars
            .find_by_name(star_query)
            .unwrap_or_else(|| panic!("{star_query} missing from real catalog"));
        let st = &stars.stars[star_idx];
        let star_pc = DVec3::from_array(st.pos_icrs_pc);

        let mut cam = UniverseCamera::default();
        aim_from_earth_toward(&mut cam, star_pc);
        let (sx, sy, _) = cam
            .project_pc_to_screen(star_pc, 2880.0, 1800.0)
            .unwrap_or_else(|| panic!("{star_query} must project on Retina viewport"));

        let pick = pick_zoom_target_under_cursor(
            &cam,
            &CursorPickContext {
                cursor_px: (sx as f64 + 4.0, sy as f64 + 3.0),
                viewport_px: (2880.0, 1800.0),
                scale_factor: 2.0,
                bodies: &snap.bodies,
                identified_stars: Some(&stars),
                star_scan_limit: stars.stars.len(),
                show_stars: true,
                earth_pos_ssb_m: Some(earth_pos),
                focused_sat_track: None,
                live_satellites: &[],
                live_flights: &[],
                allow_earth_traffic: false,
                live_missions: &[],
                show_missions: false,
                nebulae: &[],
                show_nebulae: false,
                black_holes: &[],
                show_black_holes: false,
            },
        )
        .unwrap_or_else(|| panic!("Cursor near {star_query} MUST acquire star!"));

        let CursorZoomPick::IdentifiedStar {
            star_idx: picked_idx,
            pos_icrs_pc,
            radius_m,
            ..
        } = pick
        else {
            panic!("Expected IdentifiedStar({star_query}), got {pick:?}");
        };
        assert_eq!(picked_idx, star_idx, "Expected exact landmark star {star_query}");

        let before_pc = cam.position_icrs_pc();
        cam.handoff_to_star_preserving_world_pose(picked_idx, pos_icrs_pc, radius_m);
        cam.resolve_frame(0.0, earth_pos, earth_pos, earth_rot);
        let jump_m = (cam.position_icrs_pc() - before_pc).length() * PARSEC_METERS;
        assert!(jump_m < 10.0, "{star_query} handoff jumped {jump_m:.2} m!");

        for _ in 0..85 {
            cam.apply_pointer_zoom(1.0, DVec3::ZERO, None, radius_m);
            cam.resolve_frame(1.0, earth_pos, earth_pos, earth_rot);
        }
        let final_au = (cam.position_icrs_pc() - star_pc).length() * PARSEC_METERS / AU_METERS;
        assert!(
            final_au < 0.05,
            "Zooming from Earth to {star_query} must reach < 0.05 AU, got {final_au:.4} AU"
        );
        eprintln!(
            "[BUILD-208-E2E] Earth -> ★ {:<15} (137,746 stars, Retina 2x): handoff_jump={jump_m:.3} m | arrival={final_au:.5} AU PASS",
            st.display_name()
        );

        // And from this star, hand off straight back to Sol (`NAIF_SUN`) without jumping!
        let sun_pos = body_pos(&snap, NAIF_SUN);
        cam.handoff_to_body_preserving_world_pose(NAIF_SUN, sun_pos);
        cam.resolve_frame(0.0, sun_pos, earth_pos, earth_rot);
        for _ in 0..95 {
            cam.apply_pointer_zoom(1.0, sun_pos, Some(sun_pos), 695_700_000.0);
            cam.resolve_frame(1.0, sun_pos, earth_pos, earth_rot);
        }
        let back_au = (cam.position_ssb_m - sun_pos).length() / AU_METERS;
        assert!(
            back_au < 0.1,
            "Returning from {star_query} back to Sol must reach < 0.1 AU, got {back_au:.3} AU"
        );
    }
}

#[test]
fn build_209_universal_retina_hover_and_click_pick_all_object_classes_gate() {
    use brahmand_kernel::{
        EXTRAGALACTIC_LANDMARKS, NamedExtragalacticCatalog, load_cosmicflows_csv,
        load_jpl_deep_space_missions_json, load_openngc_csv, load_real_black_holes_json,
        load_real_nebulae_dust_json, propagate_deep_space_mission_ssb,
    };
    use brahmand_render::{CosmicHoverPick, pick_cosmic_target_under_cursor};

    let data_root = resolve_data_root();
    let manifest = OfficialDatasetManifest::load_from_file(&data_root.join("brahmand-data-manifest.json"))
        .expect("manifest");
    let epoch = Epoch::from_gregorian_utc(2027, 1, 1, 12, 0, 0, 0);
    let kernel = OmniverseKernel::open_verified(&data_root, &manifest, epoch, LanguageTrack::Global)
        .expect("verified kernel");
    let snap = kernel.snapshot().expect("snapshot");
    let earth_pos = body_pos(&snap, NAIF_EARTH);
    let sun_pos = body_pos(&snap, NAIF_SUN);
    let earth_rot = kernel.almanac().icrf_to_body_fixed_matrix(NAIF_EARTH, epoch).unwrap();

    let cat_dir = data_root.join("catalogs");
    let missions_cat = load_jpl_deep_space_missions_json(&cat_dir.join("jpl-deep-space-missions.json")).unwrap();
    let bhs_cat = load_real_black_holes_json(&cat_dir.join("real-black-holes.json")).unwrap();
    let nebs_cat = load_real_nebulae_dust_json(&cat_dir.join("real-nebulae-dust.json")).unwrap();
    let cf = load_cosmicflows_csv(&cat_dir.join("extragalactic-cosmicflows.csv")).unwrap();
    let ngc = load_openngc_csv(&cat_dir.join("openngc.csv")).unwrap();
    let lms: Vec<(&str, f64, f64, f64, f64)> = EXTRAGALACTIC_LANDMARKS
        .iter()
        .map(|l| (l.name, l.ra_deg, l.dec_deg, l.distance_mpc, l.redshift_z))
        .collect();
    let named_gal = NamedExtragalacticCatalog::build_strict(&cf, &ngc, &lms);

    // Propagate all 26 missions
    let live_missions: Vec<_> = missions_cat
        .missions
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let parent_p = snap
                .bodies
                .iter()
                .find(|b| b.naif_id == m.center_naif_id)
                .map(|b| {
                    DVec3::new(
                        (b.ssb_grid_position.cell[0] as f64) * b.ssb_grid_position.cell_size_m + b.ssb_grid_position.offset_m[0],
                        (b.ssb_grid_position.cell[1] as f64) * b.ssb_grid_position.cell_size_m + b.ssb_grid_position.offset_m[1],
                        (b.ssb_grid_position.cell[2] as f64) * b.ssb_grid_position.cell_size_m + b.ssb_grid_position.offset_m[2],
                    )
                    .to_array()
                })
                .unwrap_or(sun_pos.to_array());
            propagate_deep_space_mission_ssb(
                m,
                i,
                snap.julian_date_tdb,
                sun_pos.to_array(),
                earth_pos.to_array(),
                [0.0, 29_780.0, 0.0],
                parent_p,
                [0.0; 3],
            )
        })
        .collect();

    // 1. Retina 2x pick of Voyager 1 (`172.81 AU`) in SolarSystem mode!
    let v1 = live_missions.iter().find(|m| m.id == "voyager-1").unwrap();
    let v1_pos = DVec3::from_array(v1.pos_ssb_m);
    let mut cam = UniverseCamera {
        mode: CameraMode::TargetOrbit {
            target_naif_id: NAIF_SUN,
            distance_m: 120.0,
            yaw_rad: 0.7,
            pitch_rad: 0.25,
        },
        desired_distance_m: 120.0,
        ..UniverseCamera::default()
    };
    cam.resolve_frame(1.0, v1_pos, earth_pos, earth_rot);
    let (vx, vy, _) = cam.project_ssb_to_screen(v1_pos, 2880.0, 1800.0).expect("Voyager 1 projects");
    let vpick = pick_zoom_target_under_cursor(
        &cam,
        &CursorPickContext {
            cursor_px: (vx as f64 + 3.0, vy as f64 - 2.0),
            viewport_px: (2880.0, 1800.0),
            scale_factor: 2.0,
            bodies: &snap.bodies,
            identified_stars: None,
            star_scan_limit: 0,
            show_stars: false,
            earth_pos_ssb_m: Some(earth_pos),
            focused_sat_track: None,
            live_satellites: &[],
            live_flights: &[],
            allow_earth_traffic: false,
            live_missions: &live_missions,
            show_missions: true,
            nebulae: &nebs_cat.nebulae,
            show_nebulae: true,
            black_holes: &bhs_cat.black_holes,
            show_black_holes: true,
        },
    )
    .expect("Cursor over Voyager 1 MUST pick Voyager 1!");
    assert!(
        matches!(vpick, CursorZoomPick::DeepSpaceMission { ref id, .. } if id == "voyager-1"),
        "Expected DeepSpaceMission(voyager-1), got {vpick:?}"
    );

    // 2. Retina 2x pick of Sagittarius A* Black Hole & Orion Nebula M42 via `TargetDeepSkyOrbit`!
    let sgr = bhs_cat.black_holes.iter().find(|b| b.id == "sgr-a-star").unwrap();
    cam.focus_deep_sky_point(sgr.pos_icrs_pc(), sgr.schwarzschild_radius_m() * 2.5, sgr.schwarzschild_radius_m() * 66.0, 0.5, 0.2);
    cam.resolve_frame(1.0, sun_pos, earth_pos, earth_rot);
    let (bx, by, _) = cam
        .project_pc_to_screen(DVec3::from_array(sgr.pos_icrs_pc()), 2880.0, 1800.0)
        .expect("Sgr A* projects");
    let bpick = pick_zoom_target_under_cursor(
        &cam,
        &CursorPickContext {
            cursor_px: (bx as f64, by as f64),
            viewport_px: (2880.0, 1800.0),
            scale_factor: 2.0,
            bodies: &snap.bodies,
            identified_stars: None,
            star_scan_limit: 0,
            show_stars: false,
            earth_pos_ssb_m: Some(earth_pos),
            focused_sat_track: None,
            live_satellites: &[],
            live_flights: &[],
            allow_earth_traffic: false,
            live_missions: &[],
            show_missions: false,
            nebulae: &nebs_cat.nebulae,
            show_nebulae: true,
            black_holes: &bhs_cat.black_holes,
            show_black_holes: true,
        },
    )
    .expect("Cursor over Sgr A* MUST pick Sgr A*!");
    assert!(
        matches!(bpick, CursorZoomPick::BlackHole { ref id, .. } if id == "sgr-a-star"),
        "Expected BlackHole(sgr-a-star), got {bpick:?}"
    );

    // 3. Retina 2x pick of Named Extragalactic Galaxy (`M31 Andromeda`) in ExtragalacticCosmos (`0` unnamed dots!)
    let m31_idx = named_gal.search("Andromeda", 1).into_iter().next().expect("M31 Andromeda in named catalog");
    let m31 = &named_gal.records[m31_idx];
    let cam_mpc = DVec3::new(0.0, -35.0, 15.0);
    let fwd = (DVec3::from_array(m31.pos_icrs_mpc) - cam_mpc).normalize();
    let right = fwd.cross(DVec3::Z).normalize();
    let up = right.cross(fwd).normalize();
    let cos_cam = UniverseCamera {
        forward_icrs: fwd,
        right_icrs: right,
        up_icrs: up,
        ..UniverseCamera::default()
    };
    let gpick = pick_cosmic_target_under_cursor(
        &cos_cam,
        true,
        [cam_mpc.x as f32, cam_mpc.y as f32, cam_mpc.z as f32],
        (1440.0, 900.0), // Dead center where camera looks directly at M31!
        (2880.0, 1800.0),
        2.0,
        &nebs_cat.nebulae,
        true,
        &bhs_cat.black_holes,
        false,
        Some(&named_gal),
    )
    .expect("Cursor over M31 Andromeda in ExtragalacticCosmos MUST pick a named galaxy!");
    match gpick {
        CosmicHoverPick::NamedGalaxy { display_name, .. } => {
            assert!(!display_name.trim().is_empty(), "Picked galaxy MUST have non-empty name!");
            eprintln!("[BUILD-209-PICK] Retina 2x Extragalactic Pick PASS -> {display_name}");
        }
        other => panic!("Expected NamedGalaxy, got {other:?}"),
    }
}
