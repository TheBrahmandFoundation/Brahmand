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
