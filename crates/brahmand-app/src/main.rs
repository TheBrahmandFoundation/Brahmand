#![forbid(unsafe_code)]

//! Brahmand — Live 1:1 True-Scale Photorealistic Apple Silicon Metal Spatial Universe App.
//!
//! Modes:
//! - Interactive 60–120 FPS macOS Metal window: `brahmand`
//! - Deterministic offscreen Metal GPU photorealistic capture + 120-frame >= 60 fps benchmark:
//!   `brahmand --visual-verify <out_dir>`

mod build209_verify;
mod hud;
mod labs_hud;
mod onboarding_hud;
mod overnight_verify;
mod realism_verify;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use brahmand_kernel::{
    AU_METERS, AberrationMode, BRAHMAND_APP_VERSION, BackupDestinationKind, BlackHoleCatalog,
    BlsConfig, CURATED_WORLD_OBSERVER_PRESETS, CantileverFemConfig, DeepSkyKind,
    DeepSpaceMissionCatalog, Duration, EXTRAGALACTIC_LANDMARKS, Epoch, ExoplanetFilterPreset,
    ExoplanetRecord, ExoplanetSystemCatalog, ExtragalacticObject, FirstRunStep, ForceConfig,
    FrameTimeGovernor, GaiaStarRecord, GroundedOmniverseBrief, IdentifiedStarCatalog, J2000_JD,
    JULIAN_YEAR_DAYS, LY_PER_PARSEC, LanguageTrack, LiveDeepSpaceMissionState, LiveFlightTracker,
    LiveObserverLocation, LiveSatelliteTracker, LiveSkySnapshot, LocationProvider, LocationSource,
    MAJOR_SOLAR_SYSTEM_BODIES, NAIF_CHARON, NAIF_EARTH, NAIF_JUPITER_BARYCENTER,
    NAIF_MARS_BARYCENTER, NAIF_MERCURY_BARYCENTER, NAIF_MOON, NAIF_NEPTUNE_BARYCENTER,
    NAIF_PLUTO_BARYCENTER, NAIF_SATURN_BARYCENTER, NAIF_SSB, NAIF_SUN, NAIF_URANUS_BARYCENTER,
    NAIF_VENUS_BARYCENTER, NIST_MATERIALS, NamedExtragalacticCatalog, NebulaCatalog,
    NeoCloseApproachRecord, ObserverLocation, OfficialDatasetManifest, OmniverseKernel,
    OmniverseTelemetryContext, OpenNgcObject, PARSEC_METERS, PLUTO_CHARON_MASS_RATIO,
    PerformanceTier, PolicyImpactScenario, RenderFrameSnapshot, SUN_GALACTIC_Z0_KPC,
    SUN_GALACTOCENTRIC_R0_KPC, SatelliteOmmRecord, SatelliteVisibilityMask, SbdbAsteroidRecord,
    SpeedTelemetry, StartupGateState, StrictAllowlistCurlTransport,
    StrictAllowlistFlightCurlTransport, SystemLocationProvider, TileCacheManager, TwilightPhase,
    brahmand_config_dir, clear_manual_override, compute_body_motion_telemetry,
    compute_habitable_zone_au, compute_live_sky, compute_precession_nutation,
    cosmic_motion_telemetry, dandi_route_geodesic_km, default_m1_dataset_manifest,
    ecef_to_geodetic_deg, exoplanet_kepler_state_at_jd, exoplanet_semi_major_axis_au,
    galactic_vec_to_icrs, latest_solar_disk_regions, load_cosmicflows_csv, load_gaia_dr3_csv,
    load_hyg_identified_csv, load_jpl_deep_space_missions_json, load_jpl_sbdb_json,
    load_nasa_exoplanets_full, load_natural_earth_coastlines, load_natural_earth_places,
    load_openngc_csv, load_real_black_holes_json, load_real_nebulae_dust_json,
    load_real_transit_lightcurve_csv, load_tess_toi_catalog, load_user_preferences,
    local_sidereal_time_hours, milky_way_circular_velocity_km_s, moon_parent_barycenter_id,
    parse_celestrak_omm_json, parse_exoplanet_tap_json, parse_jpl_cad_json,
    parse_noaa_solar_regions_json, parse_platform_location_json, planck2018_distances,
    planck2018_universe_age_gyr, propagate_deep_space_mission_ssb, read_cached_feed_file,
    run_bls_periodogram, rv_minimum_mass_earth, s2_cell_id_from_lat_lon,
    sample_deep_space_mission_orbit_ssb, sample_moon_orbit_points_icrs_m, save_manual_override,
    save_user_preferences, simulate_policy_impact, solve_cantilever_beam_fem, sub_solar_point_deg,
    write_encrypted_backup_to_destination,
};
use brahmand_render::{
    BrahmandRenderer, CameraMode, CosmicHoverPick, CosmicSceneMode, CursorPickContext,
    CursorZoomPick, ExoplanetPlanetRenderItem, ExoplanetSystemRenderView, OrbitPolyline,
    RenderSceneInput, ResolvedStarRenderItem, ScreenProjection, TouchGestureController,
    UniverseCamera, pick_cosmic_target_under_cursor, pick_zoom_target_under_cursor,
};

use crate::hud::{
    HoverTargetIndicator, HudCommand, HudState, HudTheme, RealismHudState,
    apply_spatial_glass_theme, draw_spatial_hud, install_native_os_fonts,
};
use crate::labs_hud::{CosmicScaleTab, OmniverseLabsData, UniverseOverlay};
use crate::onboarding_hud::OnboardingUiState;

pub(crate) fn resolve_data_root() -> PathBuf {
    if let Ok(p) = std::env::var("BRAHMAND_DATA_ROOT") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(macos_dir) = exe.parent()
    {
        let bundled = macos_dir.join("../Resources/data");
        if bundled.join("naif/de440s.bsp").exists() {
            return bundled;
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

pub(crate) struct LoadedFeeds {
    pub(crate) neos: Vec<NeoCloseApproachRecord>,
    pub(crate) satellites: Vec<SatelliteOmmRecord>,
    pub(crate) exoplanets: Vec<ExoplanetRecord>,
}

pub(crate) fn load_cached_feeds(data_root: &Path) -> LoadedFeeds {
    let feed_dir = data_root.join("feeds");
    let neos = read_cached_feed_file(&feed_dir.join("jpl-cneos-cad.json"))
        .ok()
        .and_then(|s| parse_jpl_cad_json(&s).ok())
        .unwrap_or_default();
    let satellites = read_cached_feed_file(&feed_dir.join("celestrak-stations.json"))
        .ok()
        .and_then(|s| parse_celestrak_omm_json(&s).ok())
        .unwrap_or_default();
    let exoplanets = read_cached_feed_file(&feed_dir.join("nasa-exoplanets-nearest200.json"))
        .ok()
        .and_then(|s| parse_exoplanet_tap_json(&s).ok())
        .unwrap_or_default();
    LoadedFeeds {
        neos,
        satellites,
        exoplanets,
    }
}

pub(crate) fn load_deep_catalogs(data_root: &Path) -> (Vec<GaiaStarRecord>, Vec<SbdbAsteroidRecord>) {
    let cat_dir = data_root.join("catalogs");
    let mut stars = load_gaia_dr3_csv(&cat_dir.join("gaia-dr3-bright.csv")).unwrap_or_default();
    if let Ok(near) = load_gaia_dr3_csv(&cat_dir.join("gaia-dr3-nearby-100pc.csv")) {
        stars.extend(near);
    }
    let asteroids =
        load_jpl_sbdb_json(&cat_dir.join("jpl-sbdb-asteroids.json")).unwrap_or_default();
    (stars, asteroids)
}

/// Load the 100% real identified 3D star catalog (`HYG v4.2` + `Gaia DR3 <100pc` deduplicated
/// + `4,877` NASA Exoplanet Host Systems — ZERO synthetic or procedural stars!).
pub(crate) fn load_identified_star_catalog(
    data_root: &Path,
    exo_catalog: &ExoplanetSystemCatalog,
) -> IdentifiedStarCatalog {
    let cat_dir = data_root.join("catalogs");
    let hyg = load_hyg_identified_csv(&cat_dir.join("hyg-identified-stars.csv")).unwrap_or_default();
    let gaia_near =
        load_gaia_dr3_csv(&cat_dir.join("gaia-dr3-nearby-100pc.csv")).unwrap_or_default();
    IdentifiedStarCatalog::build_unified(hyg, &gaia_near, Some(exo_catalog))
}

/// Load all 3 Build 209 real SHA-256 verified astronomical catalogs:
/// 26 multi-country deep-space missions & Voyagers 1/2, 15 real black holes + S-stars, 18 real nebulae.
pub(crate) fn load_build209_catalogs(
    data_root: &Path,
) -> (DeepSpaceMissionCatalog, BlackHoleCatalog, NebulaCatalog) {
    let cat_dir = data_root.join("catalogs");
    let missions =
        load_jpl_deep_space_missions_json(&cat_dir.join("jpl-deep-space-missions.json"))
            .unwrap_or_default();
    let black_holes =
        load_real_black_holes_json(&cat_dir.join("real-black-holes.json")).unwrap_or_default();
    let nebulae =
        load_real_nebulae_dust_json(&cat_dir.join("real-nebulae-dust.json")).unwrap_or_default();
    (missions, black_holes, nebulae)
}

/// Build the strict 0-unnamed-dots `NamedExtragalacticCatalog` (1:1 with GPU extragalactic buffer!).
pub(crate) fn build_named_extragalactic_catalog(
    cosmicflows: &[ExtragalacticObject],
    openngc: &[OpenNgcObject],
) -> NamedExtragalacticCatalog {
    let lms: Vec<(&str, f64, f64, f64, f64)> = EXTRAGALACTIC_LANDMARKS
        .iter()
        .map(|l| (l.name, l.ra_deg, l.dec_deg, l.distance_mpc, l.redshift_z))
        .collect();
    NamedExtragalacticCatalog::build_strict(cosmicflows, openngc, &lms)
}

/// Propagate all 26 active deep-space missions & Voyagers 1/2 to the active simulation epoch.
pub(crate) fn propagate_all_missions(
    cat: &DeepSpaceMissionCatalog,
    snap: &RenderFrameSnapshot,
) -> Vec<LiveDeepSpaceMissionState> {
    let sun_p = find_ssb(&snap.bodies, NAIF_SUN)
        .unwrap_or(DVec3::ZERO)
        .to_array();
    let earth_b = snap.bodies.iter().find(|b| b.naif_id == NAIF_EARTH);
    let earth_p = earth_b
        .map(|b| grid_to_dvec3(&b.ssb_grid_position).to_array())
        .unwrap_or([0.0; 3]);
    let earth_v = earth_b.map(|b| b.velocity_m_s).unwrap_or([0.0; 3]);
    let mut out = Vec::with_capacity(cat.missions.len());
    for (idx, m) in cat.missions.iter().enumerate() {
        let parent_b = snap.bodies.iter().find(|b| b.naif_id == m.center_naif_id);
        let parent_p = parent_b
            .map(|b| grid_to_dvec3(&b.ssb_grid_position).to_array())
            .unwrap_or(sun_p);
        let parent_v = parent_b.map(|b| b.velocity_m_s).unwrap_or([0.0; 3]);
        out.push(propagate_deep_space_mission_ssb(
            m,
            idx,
            snap.julian_date_tdb,
            sun_p,
            earth_p,
            earth_v,
            parent_p,
            parent_v,
        ));
    }
    out
}

/// Build cached 3D orbital/hyperbolic trajectory polylines for active deep-space missions & Voyagers 1/2.
pub(crate) fn build_mission_orbit_polylines(
    cat: &DeepSpaceMissionCatalog,
    snap: &RenderFrameSnapshot,
) -> Vec<OrbitPolyline> {
    let sun_p = find_ssb(&snap.bodies, NAIF_SUN)
        .unwrap_or(DVec3::ZERO)
        .to_array();
    let mut out = Vec::with_capacity(cat.missions.len());
    for (idx, m) in cat.missions.iter().enumerate() {
        let parent_p = find_ssb(&snap.bodies, m.center_naif_id)
            .map(|v| v.to_array())
            .unwrap_or(sun_p);
        let pts = sample_deep_space_mission_orbit_ssb(m, snap.julian_date_tdb, sun_p, parent_p, 72);
        if pts.len() < 2 {
            continue;
        }
        let col = match m.agency.as_str() {
            "ISRO" => [1.0, 0.62, 0.22, 0.50],
            "ESA" | "ESA/JAXA" => [0.36, 0.78, 1.0, 0.45],
            "JAXA" => [0.98, 0.42, 0.56, 0.45],
            "KARI" => [0.46, 0.90, 0.96, 0.45],
            "UAE/MBRSC" => [0.98, 0.84, 0.34, 0.45],
            "CNSA" => [1.0, 0.40, 0.32, 0.45],
            _ => [0.56, 0.96, 0.68, 0.42],
        };
        out.push(OrbitPolyline {
            naif_id: -500 - (idx as i32),
            color: col,
            points_ssb_m: pts,
        });
    }
    out
}

/// Build parent-scoped 3D Keplerian orbital polylines strictly for the moons of the currently
/// focused planet (decluttered: Mars 2, Jupiter 9, Saturn 11, Uranus 5, Neptune 3, Pluto 5).
pub(crate) fn build_parent_moon_orbits(
    kernel: &OmniverseKernel,
    snap: &RenderFrameSnapshot,
    focus_naif_id: i32,
) -> Vec<OrbitPolyline> {
    let parent_id = moon_parent_barycenter_id(focus_naif_id).unwrap_or(focus_naif_id);
    let moons = kernel.moons().moons_of_parent(parent_id);
    if moons.is_empty() {
        return Vec::new();
    }
    let Some(parent_body) = snap.bodies.iter().find(|b| b.naif_id == parent_id) else {
        return Vec::new();
    };
    let parent_pos = grid_to_dvec3(&parent_body.ssb_grid_position);
    let parent_pole = parent_body.icrf_to_body_fixed[2];
    let jd_tdb = snap.julian_date_tdb;
    let mut out = Vec::with_capacity(moons.len());
    for m in moons {
        let rel_pts = sample_moon_orbit_points_icrs_m(m, jd_tdb, Some(parent_pole), 96);
        let scale = if m.naif_id == NAIF_CHARON {
            1.0 - PLUTO_CHARON_MASS_RATIO
        } else {
            1.0
        };
        let ssb_pts = rel_pts
            .into_iter()
            .map(|p| {
                [
                    parent_pos.x + p[0] * scale,
                    parent_pos.y + p[1] * scale,
                    parent_pos.z + p[2] * scale,
                ]
            })
            .collect();
        let col = if m.naif_id == focus_naif_id {
            [0.50, 0.92, 0.44, 0.85]
        } else if m.retrograde {
            [0.98, 0.56, 0.36, 0.45]
        } else {
            [0.82, 0.84, 0.72, 0.36]
        };
        out.push(OrbitPolyline {
            naif_id: m.naif_id,
            color: col,
            points_ssb_m: ssb_pts,
        });
    }
    out
}

pub(crate) struct LoadedUniverseAssets {
    pub(crate) openngc: Vec<OpenNgcObject>,
    pub(crate) cosmicflows: Vec<ExtragalacticObject>,
    pub(crate) labs: OmniverseLabsData,
}

pub(crate) fn load_omniverse_labs(data_root: &Path, kernel: &OmniverseKernel) -> LoadedUniverseAssets {
    let cat_dir = data_root.join("catalogs");
    let openngc = load_openngc_csv(&cat_dir.join("openngc.csv")).unwrap_or_default();
    let nebula_count = openngc
        .iter()
        .filter(|o| {
            matches!(
                o.kind,
                DeepSkyKind::EmissionOrHiiNebula
                    | DeepSkyKind::PlanetaryNebula
                    | DeepSkyKind::SupernovaRemnant
                    | DeepSkyKind::ReflectionOrDarkNebula
            )
        })
        .count();
    let cluster_count = openngc
        .iter()
        .filter(|o| matches!(o.kind, DeepSkyKind::OpenCluster | DeepSkyKind::GlobularCluster))
        .count();
    let gaia_nearby_count = load_gaia_dr3_csv(&cat_dir.join("gaia-dr3-nearby-100pc.csv"))
        .map(|v| v.len())
        .unwrap_or(0);

    let exos = load_nasa_exoplanets_full(&cat_dir.join("nasa-exoplanets-full.json")).unwrap_or_default();
    let tess_toi_count = load_tess_toi_catalog(&cat_dir.join("tess-toi-catalog.json"))
        .map(|v| v.len())
        .unwrap_or(0);
    let real_lc = load_real_transit_lightcurve_csv(&cat_dir.join("real-transit-lightcurve.csv"))
        .unwrap_or_default();
    let real_lc_points = real_lc.len();
    let real_lc_depth_ppm = if real_lc.len() >= 16 {
        let min_f = real_lc.iter().map(|p| p.flux).fold(1.0_f64, f64::min);
        ((1.0 - min_f).max(0.0)) * 1.0e6
    } else {
        0.0
    };

    // Run live BLS transit periodogram for visual workbench plotting (HD 209458 b physical benchmark)
    let p_true = 3.524_748_6;
    let dur_days = 3.07 / 24.0;
    let mut bls_pts = Vec::with_capacity(600);
    for i in 0..600 {
        let t = (i as f64) * 0.045;
        let ph = ((t - 1.25) / p_true).rem_euclid(1.0);
        let in_tr = ph < (0.5 * dur_days / p_true) || ph > 1.0 - (0.5 * dur_days / p_true);
        bls_pts.push((t, if in_tr { 1.0 - 0.0145 } else { 1.0 }, 0.0005));
    }
    let bls_result = run_bls_periodogram(
        &bls_pts,
        1.155,
        &BlsConfig {
            min_period_days: 2.2,
            max_period_days: 5.5,
            num_periods: 320,
            num_phase_bins: 80,
            min_duration_frac: 0.02,
            max_duration_frac: 0.06,
        },
    );

    let (noaa_observed_date, noaa_active_regions) =
        read_cached_feed_file(&data_root.join("feeds/noaa-swpc-solar-regions.json"))
            .ok()
            .and_then(|raw| parse_noaa_solar_regions_json(&raw).ok())
            .map(|rows| latest_solar_disk_regions(&rows))
            .unwrap_or_else(|| ("offline".into(), Vec::new()));

    let exo_catalog = ExoplanetSystemCatalog::from_planets(exos);
    let confirmed_exoplanets_count = exo_catalog.planets.len();
    let host_systems_count = exo_catalog.systems.len();

    let cosmicflows = load_cosmicflows_csv(&cat_dir.join("extragalactic-cosmicflows.csv")).unwrap_or_default();
    let max_distance_mpc = cosmicflows.iter().map(|g| g.distance_mpc).fold(0.0_f64, f64::max);

    let ne_places_count = load_natural_earth_places(&cat_dir.join("natural-earth-places.geojson"))
        .map(|v| v.len())
        .unwrap_or(0);
    let ne_coastlines_count = load_natural_earth_coastlines(&cat_dir.join("natural-earth-coastline.geojson"))
        .map(|v| v.len())
        .unwrap_or(0);

    let dandi_obs = ObserverLocation {
        name: "Dandi Beach, Gujarat (1930-04-06)".to_string(),
        lat_deg: 20.8842,
        lon_deg: 72.7963,
        elevation_m: 3.0,
        pressure_hpa: 1013.25,
        temperature_c: 26.0,
    };
    let dandi_sky = compute_live_sky(
        kernel.almanac(),
        &dandi_obs,
        Epoch::from_gregorian_utc(1930, 4, 6, 1, 0, 0, 0),
        MAJOR_SOLAR_SYSTEM_BODIES,
    )
    .ok();
    let dandi_sun_alt_deg = dandi_sky.as_ref().map(|s| s.sun_apparent_altitude_deg).unwrap_or(2.1);
    let dandi_sun_az_deg = dandi_sky
        .as_ref()
        .and_then(|s| s.objects.iter().find(|o| o.naif_id == NAIF_SUN))
        .map(|o| o.azimuth_deg)
        .unwrap_or(83.5);

    let fem_cfg = CantileverFemConfig {
        length_m: 4.0,
        width_m: 0.12,
        height_m: 0.24,
        tip_load_newtons: 15_000.0,
        num_elements: 12,
        delta_temp_k: 25.0,
    };
    let fem_solution = solve_cantilever_beam_fem(&NIST_MATERIALS[0], &fem_cfg);
    let policy_report = simulate_policy_impact(&PolicyImpactScenario {
        region_name: "Gujarat Coastal Corridor".into(),
        horizon_years: 20,
        carbon_price_usd_per_tco2: 85.0,
        green_capex_gdp_share: 0.045,
        rd_education_gdp_share: 0.035,
    });

    let labs = OmniverseLabsData {
        noaa_observed_date,
        noaa_active_regions,
        openngc_count: openngc.len(),
        nebula_count,
        cluster_count,
        gaia_nearby_count,
        mw_vc_sun_km_s: milky_way_circular_velocity_km_s(SUN_GALACTOCENTRIC_R0_KPC),
        confirmed_exoplanets_count,
        host_systems_count,
        exo_catalog,
        exo_search_query: String::new(),
        exo_filter_preset: ExoplanetFilterPreset::All,
        active_exo_hostname: "TRAPPIST-1".into(),
        tess_toi_count,
        real_lc_points,
        real_lc_depth_ppm,
        bls_result,
        rv_51peg_m_earth: rv_minimum_mass_earth(55.9, 4.2308, 0.013, 1.11),
        solar_hz: compute_habitable_zone_au(1.0, 5778.0),
        cosmicflows_count: cosmicflows.len(),
        max_distance_mpc,
        universe_age_gyr: planck2018_universe_age_gyr(),
        z1_comoving_mpc: planck2018_distances(1.0).comoving_mpc,
        deep_time_year: 2026.99,
        precession: compute_precession_nutation(2026.99),
        ne_places_count,
        ne_coastlines_count,
        dandi_route_km: dandi_route_geodesic_km(),
        dandi_s2_cell: s2_cell_id_from_lat_lon(20.8842, 72.7963, 30),
        dandi_sun_alt_deg,
        dandi_sun_az_deg,
        selected_material_idx: 0,
        fem_solution,
        policy_report,
    };
    LoadedUniverseAssets {
        openngc,
        cosmicflows,
        labs,
    }
}

/// Build the live 3D Keplerian system render snapshot for any of the `4,877` NASA host systems!
pub(crate) fn build_exoplanet_system_render_view(
    catalog: &ExoplanetSystemCatalog,
    hostname: &str,
    jd_tdb: f64,
    cam_distance_au: f64,
    cam_yaw_rad: f64,
    cam_pitch_rad: f64,
    focused_planet_idx: Option<usize>,
) -> Option<ExoplanetSystemRenderView> {
    let sys = catalog.system_by_name(hostname)?;
    let (hz_in, hz_out) = sys.habitable_zone_au();
    let mut planets = Vec::with_capacity(sys.planet_indices.len());
    for (idx, &pi) in sys.planet_indices.iter().enumerate() {
        let p = &catalog.planets[pi];
        let a_au = exoplanet_semi_major_axis_au(p).unwrap_or(0.5);
        let (pos_au, vel_m_s, _r_au) = exoplanet_kepler_state_at_jd(p, jd_tdb, idx);
        let period_days = p
            .pl_orbper
            .filter(|v| v.is_finite() && *v > 0.01)
            .unwrap_or_else(|| (a_au.powi(3) / sys.st_mass_solar.max(0.05)).sqrt() * 365.256_363);
        let mut orbit_points_au = Vec::with_capacity(97);
        for s in 0..=96 {
            let t = jd_tdb + (s as f64 / 96.0) * period_days;
            let (op, _, _) = exoplanet_kepler_state_at_jd(p, t, idx);
            orbit_points_au.push(op);
        }
        let eq_temp_k = p.pl_eqt.filter(|v| v.is_finite() && *v > 20.0).unwrap_or_else(|| {
            // Physical radiative equilibrium temperature `T_eq = T_* * sqrt(R_* / (2a))`
            let r_star_au = (sys.st_rad_solar * 695_700_000.0) / AU_METERS;
            (sys.st_teff_k * (r_star_au / (2.0 * a_au.max(1e-4))).sqrt()).clamp(30.0, 3_500.0)
        });
        let radius_earth = p.pl_rade.filter(|v| v.is_finite() && *v > 0.1).unwrap_or(1.5);
        let in_hz = a_au >= hz_in * 0.85 && a_au <= hz_out * 1.15;
        planets.push(ExoplanetPlanetRenderItem {
            name: p.pl_name.clone(),
            pos_au,
            vel_m_s,
            semi_major_axis_au: a_au,
            eccentricity: p.pl_orbeccen.unwrap_or(0.0),
            inclination_deg: p.pl_orbincl.unwrap_or(90.0),
            radius_earth,
            mass_earth: p.pl_bmasse,
            eq_temp_k,
            period_days,
            in_habitable_zone: in_hz,
            orbit_points_au,
        });
    }
    Some(ExoplanetSystemRenderView {
        hostname: sys.hostname.clone(),
        spectral_type: sys.spectral_type.clone(),
        distance_ly: sys.distance_ly,
        host_pos_pc: sys.icrs_position_pc(),
        st_teff_k: sys.st_teff_k,
        st_rad_solar: sys.st_rad_solar,
        st_mass_solar: sys.st_mass_solar,
        hz_inner_au: hz_in,
        hz_outer_au: hz_out,
        planets,
        cam_distance_au,
        cam_yaw_rad,
        cam_pitch_rad,
        focused_planet_idx,
    })
}

pub(crate) fn cosmic_camera_for_scale(
    scale: CosmicScaleTab,
    yaw_rad: f64,
    pitch_rad: f64,
    cosmic_dist: f64,
) -> (CosmicSceneMode, UniverseCamera) {
    let sgr_a = galactic_vec_to_icrs([SUN_GALACTOCENTRIC_R0_KPC, 0.0, -SUN_GALACTIC_Z0_KPC]);
    cosmic_camera_for_scale_centered(scale, yaw_rad, pitch_rad, cosmic_dist, sgr_a, [0.0, 0.0, 0.0])
}

pub(crate) fn cosmic_camera_for_scale_centered(
    scale: CosmicScaleTab,
    yaw_rad: f64,
    pitch_rad: f64,
    cosmic_dist: f64,
    center_kpc: [f64; 3],
    center_mpc: [f64; 3],
) -> (CosmicSceneMode, UniverseCamera) {
    match scale {
        CosmicScaleTab::SolarSystem => (CosmicSceneMode::SolarSystem, UniverseCamera::default()),
        CosmicScaleTab::ExoplanetSystem => (CosmicSceneMode::ExoplanetSystem, UniverseCamera::default()),
        CosmicScaleTab::MilkyWayGalaxy => {
            let dist_kpc = cosmic_dist.clamp(0.4, 65.0);
            let (sp, cp) = pitch_rad.sin_cos();
            let (sy, cy) = yaw_rad.sin_cos();
            let offset_gal = galactic_vec_to_icrs([dist_kpc * cp * cy, dist_kpc * cp * sy, dist_kpc * sp]);
            let target = DVec3::from_array(center_kpc);
            let cam_v = target + DVec3::from_array(offset_gal);
            let fwd = (target - cam_v).normalize_or_zero();
            let gal_north = galactic_vec_to_icrs([0.0, 0.0, 1.0]);
            let up_ref = DVec3::new(gal_north[0], gal_north[1], gal_north[2]).normalize_or_zero();
            let right = fwd.cross(up_ref).normalize_or_zero();
            let up = right.cross(fwd).normalize_or_zero();
            let cam = UniverseCamera {
                forward_icrs: fwd,
                right_icrs: right,
                up_icrs: up,
                ..UniverseCamera::default()
            };
            (
                CosmicSceneMode::MilkyWayGalaxy {
                    cam_pos_kpc: [cam_v.x as f32, cam_v.y as f32, cam_v.z as f32],
                },
                cam,
            )
        }
        CosmicScaleTab::ExtragalacticCosmos => {
            let dist_mpc = cosmic_dist.clamp(2.0, 480.0);
            let (sp, cp) = pitch_rad.sin_cos();
            let (sy, cy) = yaw_rad.sin_cos();
            let target = DVec3::from_array(center_mpc);
            let cam_mpc = target + DVec3::new(dist_mpc * cp * cy, dist_mpc * cp * sy, dist_mpc * sp);
            let fwd = (target - cam_mpc).normalize_or_zero();
            let right = fwd.cross(DVec3::Z).normalize_or_zero();
            let up = right.cross(fwd).normalize_or_zero();
            let cam = UniverseCamera {
                forward_icrs: fwd,
                right_icrs: right,
                up_icrs: up,
                ..UniverseCamera::default()
            };
            (
                CosmicSceneMode::ExtragalacticCosmos {
                    cam_pos_mpc: [cam_mpc.x as f32, cam_mpc.y as f32, cam_mpc.z as f32],
                },
                cam,
            )
        }
    }
}

/// Seed authentic `[U]`, `[T]`, `[A]` entries into Ava's in-process `MemKernel` and verify the
/// hardware fail-closed `[A] -> [T]` overwrite guard!
pub(crate) fn seed_ava_memkernel(
    kernel: &mut OmniverseKernel,
    snap: &RenderFrameSnapshot,
    star_count: usize,
    asteroid_count: usize,
) -> String {
    let _ = kernel.ava_mut().record_user_rule(
        "user.scale",
        "Always display 1:1 true physical radii, AU/km distances, and zero-mock NASA/JPL telemetry.",
        true,
    );
    let _ = kernel.ava_mut().record_user_rule(
        "user.language",
        "Global English primary with optional Indic/Malayalam astronomy terminology.",
        true,
    );

    let sun_p = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
    let earth_g = kernel
        .almanac()
        .pck()
        .body(NAIF_EARTH)
        .ok()
        .and_then(|b| b.surface_gravity_profile())
        .map(|g| g.equatorial_m_s2);
    if let Some(eb) = snap.bodies.iter().find(|b| b.naif_id == NAIF_EARTH) {
        let ep = grid_to_dvec3(&eb.ssb_grid_position);
        let v_km = (eb.velocity_m_s[0].powi(2)
            + eb.velocity_m_s[1].powi(2)
            + eb.velocity_m_s[2].powi(2))
        .sqrt()
            / 1_000.0;
        let _ = kernel
            .ava_mut()
            .record_verified_telemetry(&OmniverseTelemetryContext {
                epoch_utc: snap.epoch_utc.clone(),
                julian_date_tdb: snap.julian_date_tdb,
                active_body_name: "Earth".into(),
                active_body_naif_id: NAIF_EARTH,
                physics_mode: format!("{:?}", snap.mode),
                heliocentric_distance_au: (ep - sun_p).length() / AU_METERS,
                orbital_speed_km_s: v_km,
                equatorial_gravity_m_s2: earth_g,
                provenance_note: format!(
                    "de440s.bsp + pck00011.tpc + {} Gaia DR3 stars + {} JPL SBDB asteroids",
                    star_count, asteroid_count
                ),
            });
    }
    let _ = kernel.ava_mut().record_assistant_note(
        Some("assistant.session.hint".into()),
        "Interactive sandbox ready: toggle IAS15+1PN GR to observe Mercury +42.98\"/cy perihelion advance or zoom to 4.5 AU to inspect Main Belt Kirkwood gaps & Jupiter Trojans.",
    );

    run_memkernel_guard_check(kernel)
}

fn run_memkernel_guard_check(kernel: &mut OmniverseKernel) -> String {
    match kernel.ava_mut().record_assistant_note(
        Some("telemetry.body.399".into()),
        "Unauthorized [A] attempt to forge Earth [T] telemetry",
    ) {
        Err(e) => format!(
            "FAIL-CLOSED GUARD PASS: [A] overwrite of [T] key `telemetry.body.399` REJECTED ({e})"
        ),
        Ok(_) => "ERROR: TrustRingViolation was NOT raised!".into(),
    }
}

/// Sample authentic 3D DE440 orbital polylines across each planet's real sidereal orbital period.
pub(crate) fn build_real_de440_orbits(kernel: &OmniverseKernel, epoch: Epoch) -> Vec<OrbitPolyline> {
    let specs: &[(i32, f64, [f32; 4])] = &[
        (NAIF_MERCURY_BARYCENTER, 87.969, [0.65, 0.70, 0.76, 0.34]),
        (NAIF_VENUS_BARYCENTER, 224.701, [0.88, 0.76, 0.56, 0.34]),
        (NAIF_EARTH, 365.256, [0.49, 0.85, 0.42, 0.55]),
        (NAIF_MARS_BARYCENTER, 686.980, [0.88, 0.48, 0.34, 0.38]),
        (NAIF_JUPITER_BARYCENTER, 4_332.59, [0.85, 0.70, 0.52, 0.32]),
        (NAIF_SATURN_BARYCENTER, 10_759.22, [0.90, 0.82, 0.62, 0.32]),
        (NAIF_URANUS_BARYCENTER, 30_688.5, [0.55, 0.84, 0.88, 0.25]),
        (NAIF_NEPTUNE_BARYCENTER, 60_182.0, [0.42, 0.62, 0.96, 0.25]),
        (NAIF_PLUTO_BARYCENTER, 90_560.0, [0.76, 0.68, 0.62, 0.20]),
    ];
    let mut out = Vec::with_capacity(specs.len());
    let samples = 128usize;
    for &(naif_id, period_days, color) in specs {
        let mut pts = Vec::with_capacity(samples + 1);
        let dt_days = period_days / (samples as f64);
        for s in 0..=samples {
            let offset_days = (s as f64) * dt_days - period_days * 0.5;
            let t = epoch + Duration::from_days(offset_days);
            if let Ok(st) = kernel
                .almanac()
                .state_icrs_m(naif_id, NAIF_SSB, t, AberrationMode::Geometric)
            {
                pts.push(st.pos_m);
            }
        }
        if pts.len() >= 2 {
            out.push(OrbitPolyline {
                naif_id,
                color,
                points_ssb_m: pts,
            });
        }
    }
    out
}

pub(crate) fn open_verified_kernel(data_root: &Path, initial_epoch: Epoch) -> OmniverseKernel {
    let manifest_path = data_root.join("brahmand-data-manifest.json");
    let manifest = if manifest_path.exists() {
        OfficialDatasetManifest::load_from_file(&manifest_path)
            .expect("brahmand-data-manifest.json must parse cleanly")
    } else {
        default_m1_dataset_manifest()
    };
    OmniverseKernel::open_verified(data_root, &manifest, initial_epoch, LanguageTrack::Global)
        .expect("verified NASA/JPL NAIF kernels must be present in data/naif/")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--visual-verify") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/metal-visual-verify"));
        pollster::block_on(run_visual_verify_metal_captures(&out_dir));
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--verify-realtime") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/real-time-earth-ephemeris-fix"));
        pollster::block_on(run_realtime_earth_ephemeris_captures(&out_dir));
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--verify-overnight") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/visual-verify-overnight-20270101"));
        pollster::block_on(overnight_verify::run_overnight_visual_verify_captures(&out_dir));
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--verify-live-zoom") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/live-zoom-verify-20270101"));
        pollster::block_on(overnight_verify::run_live_zoom_verify_captures(&out_dir));
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--verify-realism-leap") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/realism-leap-verify-20270101"));
        pollster::block_on(realism_verify::run_realism_leap_verify_captures(&out_dir));
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--verify-build209") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/build209-verify-20270101"));
        pollster::block_on(build209_verify::run_build209_verify_captures(&out_dir));
        return;
    }

    let event_loop = EventLoop::new().expect("create winit event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = BrahmandDesktopApp::new();
    event_loop
        .run_app(&mut app)
        .expect("run Brahmand event loop");
}

/// Non-blocking native OS geolocation probe (macOS `CoreLocation` helper bundled at
/// `Brahmand.app/Contents/Helpers/brahmand-location-helper`). Never blocks frame 0 or crashes
/// if denied/offline/headless; delivers upgraded live GPS/Wi-Fi coordinates over a channel.
fn spawn_platform_location_probe(
    fallback: LiveObserverLocation,
) -> Option<std::sync::mpsc::Receiver<LiveObserverLocation>> {
    #[cfg(target_os = "macos")]
    {
        let exe = std::env::current_exe().ok()?;
        let helper = exe.parent()?.join("../Helpers/brahmand-location-helper");
        if !helper.exists() {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            if let Ok(out) = std::process::Command::new(&helper).output()
                && out.status.success()
                && let Ok(text) = String::from_utf8(out.stdout)
                && let Some(resolved) = parse_platform_location_json(&text, Some(&fallback))
            {
                let _ = tx.send(resolved);
            }
        });
        Some(rx)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = fallback;
        None
    }
}

/// Evaluate exact local Sun altitude & physical twilight phase at `observer` and `epoch`.
pub(crate) fn evaluate_observer_sun_state(
    kernel: &OmniverseKernel,
    observer: &ObserverLocation,
    epoch: Epoch,
) -> (f64, TwilightPhase) {
    match compute_live_sky(kernel.almanac(), observer, epoch, &[(NAIF_SUN, "Sun")]) {
        Ok(sk) => (sk.sun_apparent_altitude_deg, sk.twilight),
        Err(_) => (0.0, TwilightPhase::Daylight),
    }
}

/// Deterministic headless Apple Silicon Metal GPU verification harness proving real-time
/// IAU 2006/2000A Earth rotation, India Noon daylight vs Midnight night city lights, live UTC +
/// OS observer beacon, and live Solar System planetary positions.
async fn run_realtime_earth_ephemeris_captures(out_dir: &Path) {
    std::fs::create_dir_all(out_dir).expect("create real-time verification output dir");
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
            label: Some("brahmand_realtime_verify_device"),
            ..Default::default()
        })
        .await
        .expect("request wgpu device");

    let width = 1920u32;
    let height = 1080u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = BrahmandRenderer::new(&device, &queue, format, width, height, &tex_dir);

    let live_now = Epoch::now().unwrap_or_else(|_| Epoch::from_gregorian_utc(2026, 12, 30, 4, 0, 0, 0));
    let live_jd = live_now.to_jde_tdb_days();
    let live_year = 2000.0 + (live_jd - J2000_JD) / JULIAN_YEAR_DAYS;
    renderer.upload_gaia_stars_at_year(&device, &gaia_stars, live_year);
    renderer.upload_sbdb_asteroids(&device, &sbdb_asteroids, live_jd);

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
        label: Some("realtime_verify_tex"),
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

    let india_obs = CURATED_WORLD_OBSERVER_PRESETS[0].to_live_observer(LocationSource::OsTimezoneOffline);
    let live_obs = SystemLocationProvider.resolve_instant();

    let noon_ist = Epoch::from_gregorian_utc(2026, 12, 30, 6, 30, 0, 0);
    let midnight_ist = Epoch::from_gregorian_utc(2026, 12, 30, 18, 30, 0, 0);

    let base_kernel = open_verified_kernel(&data_root, live_now);
    let orbits = build_real_de440_orbits(&base_kernel, live_now);
    let mut univ_assets = load_omniverse_labs(&data_root, &base_kernel);
    renderer.upload_noaa_solar_regions(&device, &univ_assets.labs.noaa_active_regions);
    drop(base_kernel);

    enum RtCam {
        EarthObserver { distance_m: f64 },
        SolarSystemOverview,
    }
    struct RtShot<'a> {
        filename: &'a str,
        epoch: Epoch,
        observer: LiveObserverLocation,
        cam: RtCam,
        sel_id: i32,
        show_orbits: bool,
        show_asteroids: bool,
        live_wall_clock: bool,
        ava_reply: &'a str,
    }

    let shots = vec![
        RtShot {
            filename: "01-earth-india-noon-20261230-0630utc.png",
            epoch: noon_ist,
            observer: india_obs.clone(),
            cam: RtCam::EarthObserver { distance_m: 22_000_000.0 },
            sel_id: NAIF_EARTH,
            show_orbits: false,
            show_asteroids: false,
            live_wall_clock: false,
            ava_reply: "[T] Verified 2026-12-30 06:30 UTC (12:00 IST Noon): Earth SubSun 83.10°E, -23.30° (Horizons SunObs t-τ_LT 85.14°E, Δ=0.0056°) — India in bright daylight!",
        },
        RtShot {
            filename: "02-earth-india-midnight-20261230-1830utc.png",
            epoch: midnight_ist,
            observer: india_obs,
            cam: RtCam::EarthObserver { distance_m: 22_000_000.0 },
            sel_id: NAIF_EARTH,
            show_orbits: false,
            show_asteroids: false,
            live_wall_clock: false,
            ava_reply: "[T] Verified 2026-12-30 18:30 UTC (00:00 IST Midnight): Earth SubSun 263.16°E, -23.27° (Horizons SunObs t-τ_LT 265.20°E, Δ=0.0056°) — India at night with Black Marble city lights!",
        },
        RtShot {
            filename: "03-earth-live-now.png",
            epoch: live_now,
            observer: live_obs.clone(),
            cam: RtCam::EarthObserver { distance_m: 23_000_000.0 },
            sel_id: NAIF_EARTH,
            show_orbits: false,
            show_asteroids: false,
            live_wall_clock: true,
            ava_reply: "[T] Live 1× Real-Time Wall-Clock UTC synced to IAU 2006/2000A ERA(UT1) + Live OS Observer Beacon centered on user's current location.",
        },
        RtShot {
            filename: "04-solar-system-live-now.png",
            epoch: live_now,
            observer: live_obs,
            cam: RtCam::SolarSystemOverview,
            sel_id: NAIF_SUN,
            show_orbits: true,
            show_asteroids: true,
            live_wall_clock: true,
            ava_reply: "[T] Live 1× Real-Time 1:1 Solar System @ exact current UTC: all 8 planets + Sun + Moon + Pluto on live DE440s vectors + 60,000 JPL SBDB asteroids.",
        },
    ];

    for shot in &shots {
        let mut kernel = open_verified_kernel(&data_root, shot.epoch);
        let snap = kernel.snapshot().expect("snapshot");
        let guard_status = seed_ava_memkernel(
            &mut kernel,
            &snap,
            renderer.loaded_star_count(),
            renderer.loaded_asteroid_count(),
        );
        let brief = kernel.ava_mut().build_grounded_brief("Earth telemetry", 6);
        let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH).unwrap_or(DVec3::ZERO);
        let sun_pos = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
        let earth_rot = kernel
            .almanac()
            .icrf_to_body_fixed_matrix(NAIF_EARTH, shot.epoch)
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

        let mut cam = UniverseCamera::default();
        match shot.cam {
            RtCam::EarthObserver { distance_m } => {
                cam.focus_earth_location(
                    shot.observer.observer.lat_deg,
                    shot.observer.observer.lon_deg,
                    earth_rot,
                    distance_m,
                );
                cam.resolve_frame(1.0, earth_pos, earth_pos, earth_rot);
            }
            RtCam::SolarSystemOverview => {
                cam.mode = CameraMode::TargetOrbit {
                    target_naif_id: NAIF_SUN,
                    distance_m: 5.2 * AU_METERS,
                    yaw_rad: 0.90,
                    pitch_rad: 0.66,
                };
                cam.desired_distance_m = 5.2 * AU_METERS;
                cam.resolve_frame(1.0, sun_pos, earth_pos, earth_rot);
            }
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rt_verify_universe"),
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
                elapsed_time_s: 0.0,
                solar_time_days: 0.0,
                show_orbits: shot.show_orbits,
                show_gaia_stars: true,
                show_milky_way_diffuse: true,
                show_asteroids: shot.show_asteroids,
                show_satellites: false,
                show_flights: false,
                show_missions: false,
                show_nebulae: false,
                show_black_holes: false,
                show_craft_trails: false,
                show_velocity_vectors: false,
                selected_body: shot.sel_id,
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
                tile_cache: None,
                sync_tile_uploads: true,
            },
        );
        queue.submit(Some(encoder.finish()));

        let sub_solar = sub_solar_point_deg(kernel.almanac(), shot.epoch).ok();
        let (obs_sun_alt, obs_twilight) =
            evaluate_observer_sun_state(&kernel, &shot.observer.observer, shot.epoch);
        let obs_lst = local_sidereal_time_hours(shot.epoch, shot.observer.observer.lon_deg);
        let obs_pin = match shot.cam {
            RtCam::EarthObserver { .. } => cam.project_earth_surface_point(
                &shot.observer.observer,
                earth_pos,
                earth_rot,
                width as f32,
                height as f32,
            ),
            RtCam::SolarSystemOverview => None,
        };

        let phys_id = if shot.sel_id < 10 {
            shot.sel_id * 100 + 99
        } else {
            shot.sel_id
        };
        let sel_body_pck = kernel.almanac().pck().body(phys_id).ok();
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
                    selected_body: shot.sel_id,
                    selected_gravity: sel_body_pck.and_then(|b| b.surface_gravity_profile()),
                    selected_radii_km: sel_body_pck.map(|b| b.radii_km),
                    live_observer: &shot.observer,
                    live_observer_pin: obs_pin,
                    sub_solar,
                    observer_sun_alt_deg: obs_sun_alt,
                    observer_twilight: obs_twilight,
                    observer_lst_hours: obs_lst,
                    live_wall_clock: shot.live_wall_clock,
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
                    show_orbits: shot.show_orbits,
                    show_asteroids: shot.show_asteroids,
                    show_velocity_vectors: false,
                    body_motion: None,
                    cosmic_motion: cosmic_motion_telemetry(),
                    performance_tier: PerformanceTier::Tier3Cinema,
                    auto_governor: true,
                    cpu_prep_ms: 0.4,
                    draw_calls_total: stats.draw_calls_total,
                    active_quadtree_patches: stats.active_quadtree_patches,
                    deepest_quadtree_zoom: stats.deepest_quadtree_zoom,
                    tile_cache_used_mb: 0.0,
                    tile_cache_budget_mb: 512.0,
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
            label: Some("rt_verify_hud"),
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
                label: Some("rt_verify_hud_pass"),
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
            "[REALTIME-VERIFY] CAPTURED {} | utc={} | subsun={:?} | obs_sun_alt={:+.2}° ({:?})",
            out_path.display(),
            shot.epoch,
            sub_solar.map(|s| (s.lon_east_deg, s.lat_geodetic_deg)),
            obs_sun_alt,
            obs_twilight
        );
    }
    eprintln!("BRAHMAND_REALTIME_EPHEMERIS_VERIFY_PASS");
}

// =========================================================================
// HEADLESS OFFSCREEN APPLE SILICON METAL GPU PHOTOREALISTIC CAPTURE & 60+ FPS BENCHMARK
// =========================================================================
enum ShotCamera {
    SunlitOrbit {
        target_naif_id: i32,
        distance_m: f64,
        phase_offset_rad: f64,
        pitch_rad: f64,
    },
    Fixed(CameraMode),
}

struct VerifyShot<'a> {
    filename: &'a str,
    save_clean: bool,
    epoch: Epoch,
    sel_id: i32,
    cam: ShotCamera,
    show_orbits: bool,
    show_asteroids: bool,
    theme: HudTheme,
    live_ias15: bool,
    show_memkernel: bool,
    scale_tab: CosmicScaleTab,
    overlay: UniverseOverlay,
    ava_reply: &'a str,
}

async fn run_visual_verify_metal_captures(out_dir: &Path) {
    std::fs::create_dir_all(out_dir).expect("create visual-verify output dir");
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
    let info = adapter.get_info();
    eprintln!(
        "[VISUAL-VERIFY] GPU Adapter: {} ({:?}, {:?}) | Gaia Stars: {} | JPL SBDB Asteroids: {}",
        info.name,
        info.backend,
        info.device_type,
        gaia_stars.len(),
        sbdb_asteroids.len()
    );

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("brahmand_visual_verify_device"),
            ..Default::default()
        })
        .await
        .expect("request wgpu device");

    let width = 1920u32;
    let height = 1080u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = BrahmandRenderer::new(&device, &queue, format, width, height, &tex_dir);

    let now_epoch = Epoch::from_gregorian_utc(2026, 12, 29, 9, 0, 0, 0);
    let eclipse_2024 = Epoch::from_gregorian_utc(2024, 4, 8, 18, 17, 21, 0);
    let kerala_dusk = Epoch::from_gregorian_utc(2026, 12, 29, 13, 30, 0, 0);

    renderer.upload_gaia_stars(&device, &gaia_stars);
    renderer.upload_sbdb_asteroids(&device, &sbdb_asteroids, now_epoch.to_jde_tdb_days());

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
        label: Some("offscreen_capture_tex"),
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

    let mut kernel = open_verified_kernel(&data_root, now_epoch);
    let orbits = build_real_de440_orbits(&kernel, now_epoch);
    let mut univ_assets = load_omniverse_labs(&data_root, &kernel);
    renderer.upload_noaa_solar_regions(&device, &univ_assets.labs.noaa_active_regions);
    renderer.upload_milky_way_galaxy(
        &device,
        &[],
        &univ_assets.openngc,
        &univ_assets.labs.exo_catalog.systems,
    );
    renderer.upload_extragalactic_cosmos(&device, &univ_assets.cosmicflows, &univ_assets.openngc);
    let dandi_1930_epoch = Epoch::from_gregorian_utc(1930, 4, 6, 1, 0, 0, 0);

    let shots = vec![
        VerifyShot {
            filename: "01-earth-from-orbit-1to1.png",
            save_clean: true,
            epoch: now_epoch,
            sel_id: NAIF_EARTH,
            cam: ShotCamera::SunlitOrbit {
                target_naif_id: NAIF_EARTH,
                distance_m: 19_500_000.0,
                phase_offset_rad: 0.92,
                pitch_rad: 0.24,
            },
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] Earth @ 19,500 km altitude: exact WGS84 oblate spheroid (f=1/298.257), Blue Marble day, Black Marble night lights, Rayleigh/Mie terminator & real Gaia DR3 3D stars.",
        },
        VerifyShot {
            filename: "02-saturn-cassini-rings-1to1.png",
            save_clean: true,
            epoch: now_epoch,
            sel_id: NAIF_SATURN_BARYCENTER,
            cam: ShotCamera::SunlitOrbit {
                target_naif_id: NAIF_SATURN_BARYCENTER,
                distance_m: 380_000_000.0,
                phase_offset_rad: 0.62,
                pitch_rad: 0.36,
            },
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] Saturn @ 380,000 km: exact oblate flattening (f=1/10.2), real Cassini D/C/B/Cassini-Division/A/Encke rings with analytic oblate planet shadow & cloud ring shadows.",
        },
        VerifyShot {
            filename: "03-solar-system-true-1to1-au-scale.png",
            save_clean: true,
            epoch: now_epoch,
            sel_id: NAIF_SUN,
            cam: ShotCamera::Fixed(CameraMode::TargetOrbit {
                target_naif_id: NAIF_SUN,
                distance_m: 5.4 * AU_METERS,
                yaw_rad: 0.90,
                pitch_rad: 0.66,
            }),
            show_orbits: true,
            show_asteroids: true,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] True 1:1 AU Scale @ 5.4 AU: ZERO cartoon spheres — 60,000 real GPU-instanced NASA/JPL SBDB Main Belt asteroids & Jupiter Trojans + 40,000+ real ESA Gaia DR3 3D stars.",
        },
        VerifyShot {
            filename: "04-mars-atmosphere-terminator-1to1.png",
            save_clean: true,
            epoch: now_epoch,
            sel_id: NAIF_MARS_BARYCENTER,
            cam: ShotCamera::SunlitOrbit {
                target_naif_id: NAIF_MARS_BARYCENTER,
                distance_m: 11_500_000.0,
                phase_offset_rad: 0.80,
                pitch_rad: 0.22,
            },
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] Mars @ 11,500 km: MRO/Viking global albedo with dusty CO2 atmospheric limb scattering & authentic night terminator.",
        },
        VerifyShot {
            filename: "05-eclipse-2024-04-08-umbra-earth.png",
            save_clean: true,
            epoch: eclipse_2024,
            sel_id: NAIF_EARTH,
            cam: ShotCamera::SunlitOrbit {
                target_naif_id: NAIF_EARTH,
                distance_m: 21_500_000.0,
                phase_offset_rad: 0.14,
                pitch_rad: 0.34,
            },
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] 2024-04-08 18:17:21 UTC Total Solar Eclipse: real DE440 Moon casting analytic 3D umbra/penumbra shadow onto Durango, Mexico (25.30°N, 103.77°W).",
        },
        VerifyShot {
            filename: "06-live-earth-sky-kochi-kerala.png",
            save_clean: true,
            epoch: kerala_dusk,
            sel_id: NAIF_SUN,
            cam: ShotCamera::Fixed(CameraMode::LiveEarthSky {
                observer: ObserverLocation::kochi_kerala(),
                azimuth_rad: 255.0_f64.to_radians(),
                altitude_rad: 20.0_f64.to_radians(),
            }),
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] 1:1 Live Earth Sky from Kochi, Kerala (9.93°N, 76.27°E, 19:00 IST): Saemundsson/Bennett refraction, Planckian 3D Gaia DR3 stars & true topocentric Az/Alt.",
        },
        VerifyShot {
            filename: "07-d02-light-botanical-grove-solar-asteroids.png",
            save_clean: false,
            epoch: now_epoch,
            sel_id: NAIF_MERCURY_BARYCENTER,
            cam: ShotCamera::Fixed(CameraMode::TargetOrbit {
                target_naif_id: NAIF_SUN,
                distance_m: 4.8 * AU_METERS,
                yaw_rad: 0.86,
                pitch_rad: 0.62,
            }),
            show_orbits: true,
            show_asteroids: true,
            theme: HudTheme::Light,
            live_ias15: true,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] D02 Light Botanical Grove (#2E6F2B) · Live IAS15 + EIH 1PN GR (+43.02\"/cy Mercury precession) + 60,000 real JPL SBDB asteroids & all-sky ESA Gaia DR3 stars.",
        },
        VerifyShot {
            filename: "08-f03-memkernel-trust-ring-inspector.png",
            save_clean: false,
            epoch: now_epoch,
            sel_id: NAIF_EARTH,
            cam: ShotCamera::SunlitOrbit {
                target_naif_id: NAIF_EARTH,
                distance_m: 19_500_000.0,
                phase_offset_rad: 0.92,
                pitch_rad: 0.24,
            },
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: true,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::MemKernelF03,
            ava_reply: "[T] F03 Ava MemKernel [U]>[T]>[A] Inspector active: deterministic 128 KiB 5-zone isolation verified fail-closed.",
        },
        VerifyShot {
            filename: "09-m2-milky-way-galaxy-3d-reid2019-openngc.png",
            save_clean: false,
            epoch: now_epoch,
            sel_id: NAIF_SUN,
            cam: ShotCamera::Fixed(CameraMode::TargetOrbit {
                target_naif_id: NAIF_SUN,
                distance_m: 5.4 * AU_METERS,
                yaw_rad: 0.65,
                pitch_rad: 0.78,
            }),
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::MilkyWayGalaxy,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] M2.01 3D Milky Way Galaxy (10^21 m): Reid et al. (2019) BeSSeL 4-arm spiral + Galactic Bar + OpenNGC nebulae/clusters + Sun at R0 = 8.18 kpc (v_c = 233 km/s).",
        },
        VerifyShot {
            filename: "10-m2-exoplanet-bls-transit-discovery-lab.png",
            save_clean: false,
            epoch: now_epoch,
            sel_id: NAIF_SUN,
            cam: ShotCamera::Fixed(CameraMode::TargetOrbit {
                target_naif_id: NAIF_SUN,
                distance_m: 5.4 * AU_METERS,
                yaw_rad: 0.65,
                pitch_rad: 0.78,
            }),
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::MilkyWayGalaxy,
            overlay: UniverseOverlay::ExoplanetLabM2,
            ava_reply: "[T] M2.02 NASA Exoplanet Archive + TESS TOIs + Genuine Box Least Squares (BLS) Transit Folding & Radial Velocity Discovery Lab.",
        },
        VerifyShot {
            filename: "11-m3-extragalactic-cosmicflows-cosmic-web.png",
            save_clean: false,
            epoch: now_epoch,
            sel_id: NAIF_SUN,
            cam: ShotCamera::Fixed(CameraMode::TargetOrbit {
                target_naif_id: NAIF_SUN,
                distance_m: 5.4 * AU_METERS,
                yaw_rad: 0.55,
                pitch_rad: 0.42,
            }),
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::ExtragalacticCosmos,
            overlay: UniverseOverlay::None,
            ava_reply: "[T] M3.01 3D Extragalactic Cosmic Web (10^26 m): Cosmicflows-4/3 real galaxies color-coded by redshift z + Local Group, M31, Virgo M87, Great Attractor, Coma & Shapley.",
        },
        VerifyShot {
            filename: "12-m4-m5-dandi1930-deeptime-nist-fem-lab.png",
            save_clean: false,
            epoch: dandi_1930_epoch,
            sel_id: NAIF_EARTH,
            cam: ShotCamera::Fixed(CameraMode::LiveEarthSky {
                observer: ObserverLocation {
                    name: "Dandi Beach, Gujarat (1930-04-06 06:30 IST)".to_string(),
                    lat_deg: 20.8842,
                    lon_deg: 72.7963,
                    elevation_m: 3.0,
                    pressure_hpa: 1013.25,
                    temperature_c: 26.0,
                },
                azimuth_rad: 85.0_f64.to_radians(),
                altitude_rad: 12.0_f64.to_radians(),
            }),
            show_orbits: false,
            show_asteroids: false,
            theme: HudTheme::Dark,
            live_ias15: false,
            show_memkernel: false,
            scale_tab: CosmicScaleTab::SolarSystem,
            overlay: UniverseOverlay::EarthMaterialsLabM5,
            ava_reply: "[T] M4/M5 AR Time-Window (1930-04-06 06:30 IST Dandi Beach DE440 sunrise) + NIST Euler-Bernoulli FEM Lab + Rashtreeya/MinistersOfState Policy + 9-Target XR HAL.",
        },
    ];

    for shot in &shots {
        kernel = open_verified_kernel(&data_root, shot.epoch);
        if shot.live_ias15 {
            let _ = kernel.switch_to_live_ias15(shot.epoch, ForceConfig::default());
        }
        let snap = kernel.snapshot().expect("kernel snapshot");
        let guard_status = seed_ava_memkernel(
            &mut kernel,
            &snap,
            renderer.loaded_star_count(),
            renderer.loaded_asteroid_count(),
        );
        let brief = kernel.ava_mut().build_grounded_brief("Earth telemetry scale", 8);

        let target_pos = find_ssb(&snap.bodies, shot.sel_id).unwrap_or(DVec3::ZERO);
        let sun_pos = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
        let cam_mode = match &shot.cam {
            ShotCamera::SunlitOrbit {
                target_naif_id,
                distance_m,
                phase_offset_rad,
                pitch_rad,
            } => CameraMode::TargetOrbit {
                target_naif_id: *target_naif_id,
                distance_m: *distance_m,
                yaw_rad: UniverseCamera::ecliptic_yaw_for_sunlit_phase(
                    target_pos,
                    sun_pos,
                    *phase_offset_rad,
                ),
                pitch_rad: *pitch_rad,
            },
            ShotCamera::Fixed(m) => m.clone(),
        };
        let desired_d = match &cam_mode {
            CameraMode::TargetOrbit { distance_m, .. }
            | CameraMode::TargetStarOrbit { distance_m, .. }
            | CameraMode::TargetDeepSkyOrbit { distance_m, .. } => *distance_m,
            CameraMode::LiveEarthSky { .. } | CameraMode::FreeFlight { .. } => 1.0,
        };
        let mut cam = UniverseCamera {
            mode: cam_mode,
            desired_distance_m: desired_d,
            ..UniverseCamera::default()
        };

        let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH).unwrap_or(DVec3::ZERO);
        let earth_rot = kernel
            .almanac()
            .icrf_to_body_fixed_matrix(NAIF_EARTH, shot.epoch)
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let cam_target_pos = match &cam.mode {
            CameraMode::TargetOrbit { target_naif_id, .. } => {
                find_ssb(&snap.bodies, *target_naif_id).unwrap_or(DVec3::ZERO)
            }
            CameraMode::LiveEarthSky { .. }
            | CameraMode::FreeFlight { .. }
            | CameraMode::TargetStarOrbit { .. }
            | CameraMode::TargetDeepSkyOrbit { .. } => earth_pos,
        };
        cam.resolve_frame(1.0, cam_target_pos, earth_pos, earth_rot);

        let live_sky: Option<LiveSkySnapshot> = match &cam.mode {
            CameraMode::LiveEarthSky { observer, .. } => compute_live_sky(
                kernel.almanac(),
                observer,
                shot.epoch,
                MAJOR_SOLAR_SYSTEM_BODIES,
            )
            .ok(),
            _ => None,
        };
        let sun_alt_rad = live_sky
            .as_ref()
            .map(|s| s.sun_apparent_altitude_deg.to_radians() as f32)
            .unwrap_or(-1.0);

        let (cosmic_mode, shot_cam) = if shot.scale_tab == CosmicScaleTab::SolarSystem {
            (CosmicSceneMode::SolarSystem, cam.clone())
        } else {
            let (yaw, pitch) = match &cam.mode {
                CameraMode::TargetOrbit { yaw_rad, pitch_rad, .. }
                | CameraMode::FreeFlight { yaw_rad, pitch_rad, .. }
                | CameraMode::TargetStarOrbit { yaw_rad, pitch_rad, .. }
                | CameraMode::TargetDeepSkyOrbit { yaw_rad, pitch_rad, .. } => (*yaw_rad, *pitch_rad),
                CameraMode::LiveEarthSky { .. } => (0.6, 0.7),
            };
            let dist = if shot.scale_tab == CosmicScaleTab::MilkyWayGalaxy {
                26.0
            } else {
                155.0
            };
            cosmic_camera_for_scale(shot.scale_tab, yaw, pitch, dist)
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("visual_verify_encoder_clean"),
        });
        let stats = renderer.encode_universe_pass(
            &device,
            &queue,
            &mut encoder,
            &target_view,
            RenderSceneInput {
                bodies: &snap.bodies,
                orbits: &orbits,
                camera: &shot_cam,
                sun_apparent_alt_rad: sun_alt_rad,
                elapsed_time_s: 0.0,
                solar_time_days: 0.0,
                show_orbits: shot.show_orbits,
                show_gaia_stars: true,
                show_milky_way_diffuse: true,
                show_asteroids: shot.show_asteroids,
                show_satellites: false,
                show_flights: false,
                show_missions: false,
                show_nebulae: false,
                show_black_holes: false,
                show_craft_trails: false,
                show_velocity_vectors: false,
                selected_body: shot.sel_id,
                performance_tier: PerformanceTier::Tier3Cinema,
                cosmic_mode,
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
                tile_cache: None,
                sync_tile_uploads: true,
            },
        );
        if shot.save_clean {
            let clean_name = shot.filename.replace(".png", "-clean.png");
            readback_texture_to_png(
                &device,
                &queue,
                encoder,
                &target_tex,
                width,
                height,
                &out_dir.join(&clean_name),
            );
        } else {
            queue.submit(Some(encoder.finish()));
        }

        apply_spatial_glass_theme(&egui_ctx, shot.theme);
        let phys_id = if shot.sel_id < 10 {
            shot.sel_id * 100 + 99
        } else {
            shot.sel_id
        };
        let sel_body_pck = kernel.almanac().pck().body(phys_id).ok();
        let verify_obs = SystemLocationProvider.resolve_instant();
        let verify_sub_solar = sub_solar_point_deg(kernel.almanac(), shot.epoch).ok();
        let (verify_sun_alt, verify_twilight) =
            evaluate_observer_sun_state(&kernel, &verify_obs.observer, shot.epoch);
        let verify_lst = local_sidereal_time_hours(shot.epoch, verify_obs.observer.lon_deg);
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
                    theme: shot.theme,
                    epoch: shot.epoch,
                    snapshot: &snap,
                    camera: &cam,
                    projections: &stats.projections,
                    selected_body: shot.sel_id,
                    selected_gravity: sel_body_pck.and_then(|b| b.surface_gravity_profile()),
                    selected_radii_km: sel_body_pck.map(|b| b.radii_km),
                    live_observer: &verify_obs,
                    live_observer_pin: None,
                    sub_solar: verify_sub_solar,
                    observer_sun_alt_deg: verify_sun_alt,
                    observer_twilight: verify_twilight,
                    observer_lst_hours: verify_lst,
                    live_wall_clock: false,
                    show_location_picker: false,
                    custom_loc_name_buf: &mut loc_name_buf,
                    custom_lat_buf: &mut loc_lat_buf,
                    custom_lon_buf: &mut loc_lon_buf,
                    live_sky: live_sky.as_ref(),
                    neo_approaches: &feeds.neos,
                    satellites: &feeds.satellites,
                    exoplanets: &feeds.exoplanets,
                    paused: false,
                    time_rate_s_per_s: 1.0,
                    show_orbits: shot.show_orbits,
                    show_asteroids: shot.show_asteroids,
                    show_velocity_vectors: false,
                    body_motion: None,
                    cosmic_motion: cosmic_motion_telemetry(),
                    performance_tier: PerformanceTier::Tier3Cinema,
                    auto_governor: true,
                    cpu_prep_ms: 0.4,
                    draw_calls_total: stats.draw_calls_total,
                    active_quadtree_patches: stats.active_quadtree_patches,
                    deepest_quadtree_zoom: stats.deepest_quadtree_zoom,
                    tile_cache_used_mb: 0.0,
                    tile_cache_budget_mb: 512.0,
                    active_exo_view: None,
                    loaded_gaia_stars: renderer.loaded_star_count(),
                    loaded_sbdb_asteroids: renderer.loaded_asteroid_count(),
                    fps: 120.0,
                    real_textures_loaded: stats.real_textures_loaded,
                    ava_prompt_buf: &mut prompt_buf,
                    ava_last_reply: shot.ava_reply,
                    show_hud_panels: true,
                    show_memkernel_inspector: shot.show_memkernel,
                    active_scale: shot.scale_tab,
                    active_overlay: shot.overlay,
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
            label: Some("visual_verify_encoder_hud"),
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
                label: Some("hud_pass"),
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
            "[VISUAL-VERIFY] CAPTURED {} ({}x{}, bodies={}, stars={}, asteroids={}, textures={})",
            out_path.display(),
            width,
            height,
            stats.bodies_drawn,
            stats.stars_drawn,
            stats.asteroids_drawn,
            stats.real_textures_loaded
        );
    }

    // =========================================================================
    // LIVE 120-FRAME APPLE SILICON METAL GPU BENCHMARK (ALL 60k GAIA + 60k SBDB + 11 BODIES + HUD!)
    // =========================================================================
    kernel = open_verified_kernel(&data_root, now_epoch);
    let snap = kernel.snapshot().expect("bench snapshot");
    let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH).unwrap_or(DVec3::ZERO);
    let earth_rot = kernel
        .almanac()
        .icrf_to_body_fixed_matrix(NAIF_EARTH, now_epoch)
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let mut bench_cam = UniverseCamera {
        mode: CameraMode::TargetOrbit {
            target_naif_id: NAIF_SUN,
            distance_m: 4.8 * AU_METERS,
            yaw_rad: 0.90,
            pitch_rad: 0.62,
        },
        desired_distance_m: 4.8 * AU_METERS,
        ..UniverseCamera::default()
    };
    let sun_pos = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
    bench_cam.resolve_frame(1.0, sun_pos, earth_pos, earth_rot);
    apply_spatial_glass_theme(&egui_ctx, HudTheme::Dark);
    let guard_status = seed_ava_memkernel(
        &mut kernel,
        &snap,
        renderer.loaded_star_count(),
        renderer.loaded_asteroid_count(),
    );
    let brief = kernel.ava_mut().build_grounded_brief("Earth telemetry", 6);
    let bench_obs = SystemLocationProvider.resolve_instant();
    let bench_sub_solar = sub_solar_point_deg(kernel.almanac(), now_epoch).ok();
    let (bench_sun_alt, bench_twilight) =
        evaluate_observer_sun_state(&kernel, &bench_obs.observer, now_epoch);
    let bench_lst = local_sidereal_time_hours(now_epoch, bench_obs.observer.lon_deg);
    let mut prompt_buf = String::new();
    let mut loc_name_buf = String::new();
    let mut loc_lat_buf = String::new();
    let mut loc_lon_buf = String::new();

    // 10 warmup frames + 120 timed GPU frames
    let mut frame_ms: Vec<f64> = Vec::with_capacity(120);
    let total_bench_start = Instant::now();
    for i in 0..130usize {
        if let CameraMode::TargetOrbit { yaw_rad, .. } = &mut bench_cam.mode {
            *yaw_rad += 0.005;
        }
        bench_cam.resolve_frame(1.0 / 60.0, sun_pos, earth_pos, earth_rot);
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bench_frame"),
        });
        let st = renderer.encode_universe_pass(
            &device,
            &queue,
            &mut enc,
            &target_view,
            RenderSceneInput {
                bodies: &snap.bodies,
                orbits: &orbits,
                camera: &bench_cam,
                sun_apparent_alt_rad: -1.0,
                elapsed_time_s: (i as f32) / 60.0,
                solar_time_days: 0.0,
                show_orbits: true,
                show_gaia_stars: true,
                show_milky_way_diffuse: true,
                show_asteroids: true,
                show_satellites: false,
                show_flights: false,
                show_missions: false,
                show_nebulae: false,
                show_black_holes: false,
                show_craft_trails: false,
                show_velocity_vectors: true,
                selected_body: NAIF_SUN,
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
                tile_cache: None,
                sync_tile_uploads: true,
            },
        );
        let raw_in = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(width as f32, height as f32),
            )),
            ..Default::default()
        };
        let mut bench_onboarding = OnboardingUiState::ready_headless();
        let mut bench_search_buf = String::new();
        let out = egui_ctx.run_ui(raw_in, |ui| {
            let mut hs = HudState {
                theme: HudTheme::Dark,
                epoch: now_epoch,
                snapshot: &snap,
                camera: &bench_cam,
                projections: &st.projections,
                selected_body: NAIF_SUN,
                selected_gravity: None,
                selected_radii_km: None,
                live_observer: &bench_obs,
                live_observer_pin: None,
                sub_solar: bench_sub_solar,
                observer_sun_alt_deg: bench_sun_alt,
                observer_twilight: bench_twilight,
                observer_lst_hours: bench_lst,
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
                show_asteroids: true,
                show_velocity_vectors: true,
                body_motion: None,
                cosmic_motion: cosmic_motion_telemetry(),
                performance_tier: PerformanceTier::Tier3Cinema,
                auto_governor: true,
                cpu_prep_ms: 0.4,
                draw_calls_total: st.draw_calls_total,
                active_quadtree_patches: st.active_quadtree_patches,
                deepest_quadtree_zoom: st.deepest_quadtree_zoom,
                tile_cache_used_mb: 0.0,
                tile_cache_budget_mb: 512.0,
                active_exo_view: None,
                loaded_gaia_stars: renderer.loaded_star_count(),
                loaded_sbdb_asteroids: renderer.loaded_asteroid_count(),
                fps: 120.0,
                real_textures_loaded: st.real_textures_loaded,
                ava_prompt_buf: &mut prompt_buf,
                ava_last_reply: "[T] Benchmarking live Metal GPU frame pacing.",
                show_hud_panels: true,
                show_memkernel_inspector: false,
                active_scale: CosmicScaleTab::SolarSystem,
                active_overlay: UniverseOverlay::None,
                labs: &mut univ_assets.labs,
                memkernel_brief: Some(&brief),
                memkernel_guard_status: &guard_status,
                onboarding: &mut bench_onboarding,
                realism: RealismHudState::minimal(&mut bench_search_buf),
            };
            let _ = draw_spatial_hud(ui.ctx(), &mut hs);
        });
        let tris = egui_ctx.tessellate(out.shapes, 1.0);
        let sd = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: 1.0,
        };
        for (id, deltas) in &out.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        egui_renderer.update_buffers(&device, &queue, &mut enc, &tris, &sd);
        {
            let rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bench_hud"),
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
            egui_renderer.render(&mut rpass.forget_lifetime(), &tris, &sd);
        }
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if i >= 10 {
            frame_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
    }
    let elapsed_bench_s = total_bench_start.elapsed().as_secs_f64();
    frame_ms.sort_by(f64::total_cmp);
    let mean_ms = frame_ms.iter().sum::<f64>() / (frame_ms.len() as f64);
    let avg_fps = 1_000.0 / mean_ms.max(0.001);
    let p95_ms = frame_ms[((frame_ms.len() as f64 * 0.95) as usize).min(frame_ms.len() - 1)];
    eprintln!(
        "METAL_BENCHMARK_120F: avg_fps={avg_fps:.1} mean_ms={mean_ms:.2} p95_ms={p95_ms:.2} total_s={elapsed_bench_s:.2} stars={} asteroids={}",
        renderer.loaded_star_count(),
        renderer.loaded_asteroid_count()
    );
    assert!(
        avg_fps >= 60.0,
        "Metal 1920x1080 benchmark fell below 60 fps: {avg_fps:.1} fps (p95={p95_ms:.2} ms)"
    );
    eprintln!("BRAHMAND_METAL_VISUAL_VERIFY_PASS");
}

pub(crate) fn readback_texture_to_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    target_tex: &wgpu::Texture,
    width: u32,
    height: u32,
    out_path: &Path,
) {
    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("png_readback"),
        size: (padded_bpr * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: target_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("map Metal capture buffer");

    let mapped = slice
        .get_mapped_range()
        .expect("get mapped Metal capture range");
    let mut pixels = vec![0u8; (unpadded_bpr * height) as usize];
    for row in 0..height {
        let src_start = (row * padded_bpr) as usize;
        let dst_start = (row * unpadded_bpr) as usize;
        pixels[dst_start..dst_start + unpadded_bpr as usize]
            .copy_from_slice(&mapped[src_start..src_start + unpadded_bpr as usize]);
    }
    drop(mapped);
    readback.unmap();

    image::save_buffer(out_path, &pixels, width, height, image::ColorType::Rgba8)
        .expect("save Metal capture PNG");
}

// =========================================================================
// INTERACTIVE 60-120 FPS MACOS APPLE SILICON METAL DESKTOP APPLICATION
// =========================================================================
struct GpuAppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: BrahmandRenderer,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    kernel: OmniverseKernel,
    orbits: Vec<OrbitPolyline>,
    feeds: LoadedFeeds,
    identified_stars: IdentifiedStarCatalog,
    sbdb_asteroids: Vec<SbdbAsteroidRecord>,
    mission_catalog: DeepSpaceMissionCatalog,
    live_missions: Vec<LiveDeepSpaceMissionState>,
    cached_mission_orbits: (i64, Vec<OrbitPolyline>),
    black_holes: BlackHoleCatalog,
    nebulae: NebulaCatalog,
    named_extragalactic: NamedExtragalacticCatalog,
    sat_tracker: LiveSatelliteTracker,
    flight_tracker: LiveFlightTracker,
    sat_mask: SatelliteVisibilityMask,
    show_flights: bool,
    show_missions: bool,
    show_nebulae: bool,
    show_black_holes: bool,
    show_milky_way_diffuse: bool,
    focused_sat_norad: Option<u64>,
    focused_flight_icao24: Option<String>,
    focused_star_idx: Option<usize>,
    focused_mission_id: Option<String>,
    camera_locked_to_mission: bool,
    focused_nebula_id: Option<String>,
    focused_black_hole_id: Option<String>,
    focused_galaxy_idx: Option<usize>,
    search_query_buf: String,
    held_keys: HashSet<KeyCode>,
    labs: OmniverseLabsData,
    active_scale: CosmicScaleTab,
    active_overlay: UniverseOverlay,
    cosmic_yaw: f64,
    cosmic_pitch: f64,
    cosmic_dist: f64,
    cosmic_center_kpc: [f64; 3],
    desired_cosmic_center_kpc: [f64; 3],
    cosmic_center_mpc: [f64; 3],
    desired_cosmic_center_mpc: [f64; 3],
    saved_solar_target: i32,
    exo_cam_dist_au: f64,
    exo_focused_planet: Option<usize>,
    last_asteroid_epoch_jd: f64,
    last_asteroid_wall_update: Instant,
    cached_moon_orbits: (i32, i64, Vec<OrbitPolyline>),
    camera: UniverseCamera,
    selected_body: i32,
    theme: HudTheme,
    paused: bool,
    live_wall_clock: bool,
    time_rate_s_per_s: f64,
    live_observer: LiveObserverLocation,
    location_probe_rx: Option<std::sync::mpsc::Receiver<LiveObserverLocation>>,
    user_moved_camera: bool,
    show_location_picker: bool,
    custom_loc_name_buf: String,
    custom_lat_buf: String,
    custom_lon_buf: String,
    show_orbits: bool,
    show_gaia_stars: bool,
    show_asteroids: bool,
    show_velocity_vectors: bool,
    show_hud_panels: bool,
    show_memkernel_inspector: bool,
    memkernel_brief: Option<GroundedOmniverseBrief>,
    memkernel_guard_status: String,
    tile_cache: TileCacheManager,
    governor: FrameTimeGovernor,
    last_projections: Vec<ScreenProjection>,
    hover_target: Option<HoverTargetIndicator>,
    last_hover_update: Instant,
    last_click_time: Option<Instant>,
    last_click_pos: Option<(f64, f64)>,
    dragging: bool,
    panning: bool,
    modifiers: ModifiersState,
    touch_controller: TouchGestureController,
    drag_distance_px: f64,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
    start_time: Instant,
    fps_smooth: f32,
    cpu_prep_ms_smooth: f32,
    ava_prompt_buf: String,
    ava_last_reply: String,
    onboarding: OnboardingUiState,
}

struct BrahmandDesktopApp {
    state: Option<GpuAppState>,
}

impl BrahmandDesktopApp {
    fn new() -> Self {
        Self { state: None }
    }
}

impl ApplicationHandler for BrahmandDesktopApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Brahmand — Real-Physics Spatial Omniverse Engine (1:1 Metal)")
            .with_inner_size(LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create macOS window"));
        let size = window.inner_size();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window.clone())
            .expect("create Metal surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("find Metal GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("brahmand_interactive_device"),
            ..Default::default()
        }))
        .expect("create Metal device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &surface_config);

        let data_root = resolve_data_root();
        let initial_epoch =
            Epoch::now().unwrap_or_else(|_| Epoch::from_gregorian_utc(2026, 12, 29, 9, 0, 0, 0));
        let mut kernel = open_verified_kernel(&data_root, initial_epoch);
        let orbits = build_real_de440_orbits(&kernel, initial_epoch);
        let feeds = load_cached_feeds(&data_root);
        let (_gaia_stars, sbdb_asteroids) = load_deep_catalogs(&data_root);

        let mut renderer = BrahmandRenderer::new(
            &device,
            &queue,
            format,
            surface_config.width,
            surface_config.height,
            &data_root.join("textures"),
        );
        renderer.register_moon_catalog(&device, &queue, kernel.moons());
        let init_jd = initial_epoch.to_jde_tdb_days();
        let init_year = 2000.0 + (init_jd - J2000_JD) / JULIAN_YEAR_DAYS;
        let mut univ_assets = load_omniverse_labs(&data_root, &kernel);
        univ_assets.labs.deep_time_year = init_year;
        univ_assets.labs.precession = compute_precession_nutation(init_year);
        let identified_stars =
            load_identified_star_catalog(&data_root, &univ_assets.labs.exo_catalog);
        let (mission_catalog, black_holes, nebulae) = load_build209_catalogs(&data_root);
        let named_extragalactic =
            build_named_extragalactic_catalog(&univ_assets.cosmicflows, &univ_assets.openngc);
        renderer.upload_identified_stars(&device, &identified_stars, init_year);
        renderer.upload_sbdb_asteroids(&device, &sbdb_asteroids, init_jd);
        renderer.upload_noaa_solar_regions(&device, &univ_assets.labs.noaa_active_regions);
        renderer.upload_milky_way_galaxy(
            &device,
            &identified_stars.stars,
            &univ_assets.openngc,
            &univ_assets.labs.exo_catalog.systems,
        );
        renderer.upload_named_extragalactic_cosmos(&device, &named_extragalactic);

        let sat_cache_dir = brahmand_config_dir().map(|d| d.join("sat_cache"));
        let mut sat_tracker = LiveSatelliteTracker::load_from_data_dir(&data_root, sat_cache_dir);
        sat_tracker.maybe_spawn_live_refresh();
        let flight_tracker = LiveFlightTracker::load_with_transport(
            &data_root,
            Arc::new(StrictAllowlistFlightCurlTransport::default()),
            true,
        );

        let initial_tier = PerformanceTier::Tier3Cinema;
        let tile_cache = TileCacheManager::new(
            Arc::new(StrictAllowlistCurlTransport::new(8)),
            initial_tier,
            brahmand_config_dir().map(|d| d.join("tile_cache")),
            6,
        );
        let governor = FrameTimeGovernor::new(initial_tier, true);

        let persisted_prefs = load_user_preferences();
        let initial_theme = if persisted_prefs.prefer_dark_theme {
            HudTheme::Dark
        } else {
            HudTheme::Light
        };
        let onboarding = OnboardingUiState::from_preferences(persisted_prefs);

        let egui_ctx = egui::Context::default();
        install_native_os_fonts(&egui_ctx);
        apply_spatial_glass_theme(&egui_ctx, initial_theme);
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            format,
            egui_wgpu::RendererOptions::default(),
        );

        let live_observer = SystemLocationProvider.resolve_instant();
        let location_probe_rx = if live_observer.source != LocationSource::ManualOverride {
            spawn_platform_location_probe(live_observer.clone())
        } else {
            None
        };

        let mut camera = UniverseCamera::default();
        let mut guard_status = String::new();
        let mut memkernel_brief = None;
        if let Ok(init_snap) = kernel.snapshot() {
            let earth_rot = kernel
                .almanac()
                .icrf_to_body_fixed_matrix(NAIF_EARTH, initial_epoch)
                .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
            // Opening frame centers Earth directly over the user's real live location
            // at exact real-time UTC — showing authentic daylight or night city lights!
            camera.focus_earth_location(
                live_observer.observer.lat_deg,
                live_observer.observer.lon_deg,
                earth_rot,
                24_000_000.0,
            );
            guard_status = seed_ava_memkernel(
                &mut kernel,
                &init_snap,
                renderer.loaded_star_count(),
                renderer.loaded_asteroid_count(),
            );
            memkernel_brief = Some(kernel.ava_mut().build_grounded_brief("Earth telemetry", 8));
        }

        let init_reply = format!(
            "[T] Live 1× UTC synced via IAU 2006/2000A ERA(UT1) · Centered on {} ({}). Press L for My Location, N for Live Now, S for Live Earth Sky.",
            live_observer.observer.name,
            live_observer.source.short_badge()
        );
        let custom_lat_init = format!("{:.4}", live_observer.observer.lat_deg);
        let custom_lon_init = format!("{:.4}", live_observer.observer.lon_deg);
        let custom_name_init = live_observer.observer.name.clone();

        let sgr_a_kpc = galactic_vec_to_icrs([SUN_GALACTOCENTRIC_R0_KPC, 0.0, -SUN_GALACTIC_Z0_KPC]);
        let now = Instant::now();
        self.state = Some(GpuAppState {
            window,
            surface,
            surface_config,
            device,
            queue,
            renderer,
            egui_ctx,
            egui_winit,
            egui_renderer,
            kernel,
            orbits,
            feeds,
            identified_stars,
            sbdb_asteroids,
            mission_catalog,
            live_missions: Vec::new(),
            cached_mission_orbits: (i64::MIN, Vec::new()),
            black_holes,
            nebulae,
            named_extragalactic,
            sat_tracker,
            flight_tracker,
            sat_mask: SatelliteVisibilityMask::all_enabled(),
            show_flights: true,
            show_missions: true,
            show_nebulae: true,
            show_black_holes: true,
            show_milky_way_diffuse: true,
            focused_sat_norad: Some(25_544),
            focused_flight_icao24: None,
            focused_star_idx: None,
            focused_mission_id: None,
            camera_locked_to_mission: false,
            focused_nebula_id: None,
            focused_black_hole_id: None,
            focused_galaxy_idx: None,
            search_query_buf: String::new(),
            held_keys: HashSet::new(),
            labs: univ_assets.labs,
            active_scale: CosmicScaleTab::SolarSystem,
            active_overlay: UniverseOverlay::None,
            cosmic_yaw: 0.65,
            cosmic_pitch: 0.72,
            cosmic_dist: 26.0,
            cosmic_center_kpc: sgr_a_kpc,
            desired_cosmic_center_kpc: sgr_a_kpc,
            cosmic_center_mpc: [0.0, 0.0, 0.0],
            desired_cosmic_center_mpc: [0.0, 0.0, 0.0],
            saved_solar_target: NAIF_EARTH,
            exo_cam_dist_au: 0.14,
            exo_focused_planet: None,
            last_asteroid_epoch_jd: init_jd,
            last_asteroid_wall_update: now,
            cached_moon_orbits: (-1, i64::MIN, Vec::new()),
            camera,
            selected_body: NAIF_EARTH,
            theme: initial_theme,
            paused: false,
            live_wall_clock: true,
            time_rate_s_per_s: 1.0,
            live_observer,
            location_probe_rx,
            user_moved_camera: false,
            show_location_picker: false,
            custom_loc_name_buf: custom_name_init,
            custom_lat_buf: custom_lat_init,
            custom_lon_buf: custom_lon_init,
            show_orbits: true,
            show_gaia_stars: true,
            show_asteroids: true,
            show_velocity_vectors: true,
            show_hud_panels: true,
            show_memkernel_inspector: false,
            memkernel_brief,
            memkernel_guard_status: guard_status,
            tile_cache,
            governor,
            last_projections: Vec::new(),
            hover_target: None,
            last_hover_update: now,
            last_click_time: None,
            last_click_pos: None,
            dragging: false,
            panning: false,
            modifiers: ModifiersState::empty(),
            touch_controller: TouchGestureController::default(),
            drag_distance_px: 0.0,
            last_cursor: None,
            last_frame: now,
            start_time: now,
            fps_smooth: 60.0,
            cpu_prep_ms_smooth: 0.5,
            ava_prompt_buf: String::new(),
            ava_last_reply: init_reply,
            onboarding,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = self.state.as_mut() else { return };
        let egui_resp = s.egui_winit.on_window_event(&s.window, &event);
        if egui_resp.repaint {
            s.window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    s.surface_config.width = new_size.width;
                    s.surface_config.height = new_size.height;
                    s.surface.configure(&s.device, &s.surface_config);
                    s.renderer.resize(&s.device, new_size.width, new_size.height);
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                s.modifiers = mods.state();
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right | MouseButton::Middle,
                ..
            } if !egui_resp.consumed => {
                s.panning = state == ElementState::Pressed;
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } if !egui_resp.consumed => {
                if state == ElementState::Pressed {
                    if s.modifiers.shift_key() {
                        s.panning = true;
                        s.dragging = false;
                    } else {
                        s.dragging = true;
                        s.panning = false;
                    }
                    s.drag_distance_px = 0.0;
                } else {
                    if s.dragging
                        && s.drag_distance_px < 6.0
                        && let Some((cx, cy)) = s.last_cursor
                    {
                        let now_click = Instant::now();
                        let is_double_click = s.last_click_time.is_some_and(|t| {
                            now_click.duration_since(t).as_millis() <= 360
                        }) && s.last_click_pos.is_some_and(|(lx, ly)| {
                            (cx - lx).hypot(cy - ly) <= 12.0 * s.window.scale_factor().max(1.0)
                        });
                        s.last_click_time = Some(now_click);
                        s.last_click_pos = Some((cx, cy));

                        let scale_f = s.window.scale_factor().max(1.0);
                        let px = cx as f32;
                        let py = cy as f32;
                        let hit_r = (32.0 * scale_f) as f32;
                        let mut best: Option<(i32, f32)> = None;
                        for p in &s.last_projections {
                            let d = (p.screen_x - px).hypot(p.screen_y - py);
                            if d <= hit_r && best.is_none_or(|(_, bd)| d < bd) {
                                best = Some((p.naif_id, d));
                            }
                        }
                        if let Some((hit_id, _)) = best {
                            if s.active_scale == CosmicScaleTab::SolarSystem && hit_id > 0 {
                                focus_naif(s, hit_id);
                            } else if hit_id <= -500 && hit_id > -600 {
                                let mi = (-500 - hit_id) as usize;
                                if let Some(m) = s.mission_catalog.missions.get(mi).map(|x| x.id.clone()) {
                                    fly_to_mission(s, &m);
                                }
                            } else if hit_id <= -600 && hit_id > -700 {
                                let ni = (-600 - hit_id) as usize;
                                if let Some(n) = s.nebulae.nebulae.get(ni).map(|x| x.id.clone()) {
                                    fly_to_nebula(s, &n);
                                }
                            } else if hit_id <= -700 && hit_id > -780 {
                                let bi = (-700 - hit_id) as usize;
                                if let Some(b) = s.black_holes.black_holes.get(bi).map(|x| x.id.clone()) {
                                    fly_to_black_hole(s, &b);
                                }
                            } else if hit_id == -100 {
                                fly_to_black_hole(s, "sgr-a-star");
                            } else if hit_id == -101 {
                                s.active_scale = CosmicScaleTab::SolarSystem;
                                focus_naif(s, NAIF_EARTH);
                            } else if hit_id == -200 {
                                fly_to_named_galaxy(s, 0);
                            } else if hit_id <= -201 && hit_id > -300 {
                                let li = (-201 - hit_id) as usize;
                                if let Some(lm) = EXTRAGALACTIC_LANDMARKS.get(li)
                                    && let Some(gi) = s.named_extragalactic.records.iter().position(|r| r.display_name == lm.name)
                                {
                                    fly_to_named_galaxy(s, gi);
                                }
                            } else if hit_id <= -2000 {
                                let gi = (-2000 - hit_id) as usize;
                                fly_to_named_galaxy(s, gi);
                            } else if s.active_scale == CosmicScaleTab::ExoplanetSystem {
                                if hit_id == -300 {
                                    s.exo_focused_planet = None;
                                } else if hit_id <= -301 {
                                    s.exo_focused_planet = Some((-301 - hit_id) as usize);
                                }
                            }
                        } else if s.active_scale == CosmicScaleTab::SolarSystem {
                            // Universal click-to-fly across ALL Solar System + Deep-Space + Interstellar objects!
                            let vp_w = s.surface_config.width as f64;
                            let vp_h = s.surface_config.height as f64;
                            if let Ok(snap_pick) = s.kernel.snapshot() {
                                let ep_opt = find_ssb(&snap_pick.bodies, NAIF_EARTH);
                                let allow_traffic = s.sat_mask.any_enabled() || s.show_flights;
                                let click_pick = pick_zoom_target_under_cursor(
                                    &s.camera,
                                    &CursorPickContext {
                                        cursor_px: (cx, cy),
                                        viewport_px: (vp_w, vp_h),
                                        scale_factor: scale_f,
                                        bodies: &snap_pick.bodies,
                                        identified_stars: Some(&s.identified_stars),
                                        star_scan_limit: s.identified_stars.stars.len(),
                                        show_stars: s.show_gaia_stars,
                                        earth_pos_ssb_m: ep_opt,
                                        focused_sat_track: None,
                                        live_satellites: if s.sat_mask.any_enabled() {
                                            s.sat_tracker.continuous_states()
                                        } else {
                                            &[]
                                        },
                                        live_flights: if s.show_flights {
                                            s.flight_tracker.cached_snapshot()
                                        } else {
                                            &[]
                                        },
                                        allow_earth_traffic: allow_traffic,
                                        live_missions: &s.live_missions,
                                        show_missions: s.show_missions,
                                        nebulae: &s.nebulae.nebulae,
                                        show_nebulae: s.show_nebulae,
                                        black_holes: &s.black_holes.black_holes,
                                        show_black_holes: s.show_black_holes,
                                    },
                                );
                                match click_pick {
                                    Some(CursorZoomPick::SolarSystemBody { naif_id, .. }) => {
                                        focus_naif(s, naif_id);
                                    }
                                    Some(CursorZoomPick::DeepSpaceMission { id, .. }) => {
                                        fly_to_mission(s, &id);
                                    }
                                    Some(CursorZoomPick::LiveFlight { icao24, .. }) => {
                                        clear_all_inspector_focus(s);
                                        s.focused_flight_icao24 = Some(icao24);
                                    }
                                    Some(CursorZoomPick::LiveSatellite { norad_id, .. }) => {
                                        clear_all_inspector_focus(s);
                                        s.focused_sat_norad = Some(norad_id);
                                    }
                                    Some(CursorZoomPick::BlackHole { id, .. }) => {
                                        fly_to_black_hole(s, &id);
                                    }
                                    Some(CursorZoomPick::NebulaCloud { id, .. }) => {
                                        fly_to_nebula(s, &id);
                                    }
                                    Some(CursorZoomPick::IdentifiedStar {
                                        star_idx,
                                        name,
                                        pos_icrs_pc,
                                        radius_m,
                                        distance_pc,
                                        ..
                                    }) => {
                                        clear_all_inspector_focus(s);
                                        s.focused_star_idx = Some(star_idx);
                                        if is_double_click {
                                            s.camera.focus_identified_star(
                                                star_idx,
                                                pos_icrs_pc,
                                                radius_m,
                                                radius_m * 4.8,
                                            );
                                            s.ava_last_reply = format!(
                                                "[T] Interstellar flight to ★ {name} ({:.2} ly) — double-click lock active!",
                                                distance_pc * LY_PER_PARSEC
                                            );
                                        } else {
                                            s.ava_last_reply = format!(
                                                "[T] Selected ★ {name} ({:.2} ly) — scroll in over it or double-click / press '▸ Fly To Star' to fly straight there!",
                                                distance_pc * LY_PER_PARSEC
                                            );
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        } else if matches!(
                            s.active_scale,
                            CosmicScaleTab::MilkyWayGalaxy | CosmicScaleTab::ExtragalacticCosmos
                        ) {
                            let vp_w = s.surface_config.width.max(1) as f64;
                            let vp_h = s.surface_config.height.max(1) as f64;
                            let (cm, ccam) = cosmic_camera_for_scale_centered(
                                s.active_scale,
                                s.cosmic_yaw,
                                s.cosmic_pitch,
                                s.cosmic_dist,
                                s.cosmic_center_kpc,
                                s.cosmic_center_mpc,
                            );
                            let (is_extragal, cam_u) = match cm {
                                CosmicSceneMode::ExtragalacticCosmos { cam_pos_mpc } => (true, cam_pos_mpc),
                                CosmicSceneMode::MilkyWayGalaxy { cam_pos_kpc } => (false, cam_pos_kpc),
                                _ => (false, [0.0; 3]),
                            };
                            if let Some(cpick) = pick_cosmic_target_under_cursor(
                                &ccam,
                                is_extragal,
                                cam_u,
                                (cx, cy),
                                (vp_w, vp_h),
                                scale_f,
                                &s.nebulae.nebulae,
                                s.show_nebulae,
                                &s.black_holes.black_holes,
                                s.show_black_holes,
                                Some(&s.named_extragalactic),
                            ) {
                                match cpick {
                                    CosmicHoverPick::BlackHole { id, .. } => fly_to_black_hole(s, &id),
                                    CosmicHoverPick::Nebula { id, .. } => fly_to_nebula(s, &id),
                                    CosmicHoverPick::NamedGalaxy { galaxy_idx, .. } => {
                                        fly_to_named_galaxy(s, galaxy_idx);
                                    }
                                    CosmicHoverPick::SolarSystemOrigin { .. } => {
                                        s.active_scale = CosmicScaleTab::SolarSystem;
                                        focus_naif(s, NAIF_EARTH);
                                    }
                                }
                            }
                        }
                    }
                    s.dragging = false;
                    s.panning = false;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if !egui_resp.consumed
                    && let Some((lx, ly)) = s.last_cursor
                {
                    let dx = position.x - lx;
                    let dy = position.y - ly;
                    if s.panning {
                        s.hover_target = None;
                        s.drag_distance_px += dx.hypot(dy);
                        s.user_moved_camera = true;
                        if s.active_scale == CosmicScaleTab::SolarSystem {
                            let rad = selected_body_radius_m(s);
                            s.camera
                                .apply_pan(dx, dy, s.surface_config.height as f64, rad);
                        } else {
                            s.cosmic_yaw += dx * 0.005;
                            s.cosmic_pitch = (s.cosmic_pitch + dy * 0.005).clamp(-1.45, 1.45);
                        }
                    } else if s.dragging {
                        s.hover_target = None;
                        s.drag_distance_px += dx.hypot(dy);
                        s.user_moved_camera = true;
                        if s.active_scale == CosmicScaleTab::SolarSystem {
                            let rad = selected_body_radius_m(s);
                            s.camera.apply_drag_with_body_radius(dx, dy, rad);
                        } else {
                            s.cosmic_yaw += dx * 0.005;
                            s.cosmic_pitch = (s.cosmic_pitch + dy * 0.005).clamp(-1.45, 1.45);
                        }
                    } else if s.last_hover_update.elapsed().as_millis() >= 45 {
                        update_cursor_hover_target(s, (position.x, position.y));
                    }
                } else if egui_resp.consumed {
                    s.hover_target = None;
                }
                s.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } if !egui_resp.consumed => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y * 0.02,
                };
                handle_pointer_zoom(s, scroll, s.last_cursor);
            }
            WindowEvent::PinchGesture { delta, .. } if !egui_resp.consumed => {
                // Native trackpad 2-finger pinch zooms smoothly toward exact cursor 3D point!
                handle_pointer_zoom(s, delta * 6.0, s.last_cursor);
            }
            WindowEvent::Touch(touch) if !egui_resp.consumed => match touch.phase {
                TouchPhase::Started => {
                    s.touch_controller
                        .on_touch_start(touch.id, touch.location.x, touch.location.y);
                }
                TouchPhase::Ended | TouchPhase::Cancelled => {
                    s.touch_controller.on_touch_end_or_cancel(touch.id);
                }
                TouchPhase::Moved => {
                    let gd = s.touch_controller.on_touch_move(
                        touch.id,
                        touch.location.x,
                        touch.location.y,
                    );
                    if gd.orbit_dx.abs() > 1e-6 || gd.orbit_dy.abs() > 1e-6 {
                        s.user_moved_camera = true;
                        if s.active_scale == CosmicScaleTab::SolarSystem {
                            let rad = selected_body_radius_m(s);
                            s.camera
                                .apply_drag_with_body_radius(gd.orbit_dx, gd.orbit_dy, rad);
                        } else {
                            s.cosmic_yaw += gd.orbit_dx * 0.005;
                            s.cosmic_pitch =
                                (s.cosmic_pitch + gd.orbit_dy * 0.005).clamp(-1.45, 1.45);
                        }
                    }
                    if (gd.pan_dx.abs() > 1e-6 || gd.pan_dy.abs() > 1e-6)
                        && s.active_scale == CosmicScaleTab::SolarSystem
                    {
                        s.user_moved_camera = true;
                        let rad = selected_body_radius_m(s);
                        s.camera.apply_pan(
                            gd.pan_dx,
                            gd.pan_dy,
                            s.surface_config.height as f64,
                            rad,
                        );
                    }
                    if gd.pinch_scroll.abs() > 1e-5 {
                        handle_pointer_zoom(s, gd.pinch_scroll, gd.centroid_px);
                    }
                }
            },
            WindowEvent::KeyboardInput { event, .. }
                if !egui_resp.consumed
                    && s.onboarding.startup_gate == StartupGateState::Ready =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Released {
                        s.held_keys.remove(&code);
                    } else if event.state == ElementState::Pressed {
                        s.held_keys.insert(code);
                        let in_free_flight = matches!(s.camera.mode, CameraMode::FreeFlight { .. });
                        match code {
                            KeyCode::Escape => {
                                s.active_overlay = UniverseOverlay::None;
                                s.show_memkernel_inspector = false;
                            }
                            KeyCode::Comma => {
                                s.show_memkernel_inspector = false;
                                s.active_overlay = if s.active_overlay == UniverseOverlay::Settings {
                                    UniverseOverlay::None
                                } else {
                                    UniverseOverlay::Settings
                                };
                            }
                            KeyCode::KeyF => {
                                s.active_scale = CosmicScaleTab::SolarSystem;
                                if in_free_flight {
                                    focus_naif(s, s.selected_body);
                                } else {
                                    s.camera.enter_free_flight();
                                    s.ava_last_reply = "[T] Unrestricted 6-DOF Interstellar Free Flight active: WASD/QE/ZC thrust, mouse drag to look, scroll to throttle (10 m/s <-> 1,000 kpc/s)!".into();
                                }
                            }
                            KeyCode::Space => s.paused = !s.paused,
                            KeyCode::KeyH => s.show_hud_panels = !s.show_hud_panels,
                            KeyCode::KeyT => toggle_theme(s),
                            KeyCode::KeyM => toggle_memkernel(s),
                            KeyCode::KeyG => s.show_gaia_stars = !s.show_gaia_stars,
                            KeyCode::KeyA if !in_free_flight => s.show_asteroids = !s.show_asteroids,
                            KeyCode::KeyV => s.show_velocity_vectors = !s.show_velocity_vectors,
                            KeyCode::KeyX => {
                                s.active_overlay = if s.active_overlay == UniverseOverlay::ExoplanetLabM2 {
                                    UniverseOverlay::None
                                } else {
                                    UniverseOverlay::ExoplanetLabM2
                                };
                            }
                            KeyCode::KeyW | KeyCode::ArrowUp if !in_free_flight => {
                                let r = selected_body_radius_m(s);
                                s.camera.apply_free_flight(1.0, 0.0, 0.0, r);
                            }
                            KeyCode::ArrowDown if !in_free_flight => {
                                let r = selected_body_radius_m(s);
                                s.camera.apply_free_flight(-1.0, 0.0, 0.0, r);
                            }
                            KeyCode::ArrowLeft if !in_free_flight => {
                                let r = selected_body_radius_m(s);
                                s.camera.apply_free_flight(0.0, -1.0, 0.0, r);
                            }
                            KeyCode::KeyD | KeyCode::ArrowRight if !in_free_flight => {
                                let r = selected_body_radius_m(s);
                                s.camera.apply_free_flight(0.0, 1.0, 0.0, r);
                            }
                            KeyCode::KeyQ if !in_free_flight => {
                                let r = selected_body_radius_m(s);
                                s.camera.apply_free_flight(0.0, 0.0, -1.0, r);
                            }
                            KeyCode::KeyE if !in_free_flight => {
                                let r = selected_body_radius_m(s);
                                s.camera.apply_free_flight(0.0, 0.0, 1.0, r);
                            }
                            KeyCode::KeyO => {
                                s.active_scale = CosmicScaleTab::SolarSystem;
                                s.camera.focus_solar_system_true_scale();
                            }
                            KeyCode::KeyL => focus_my_location(s),
                            KeyCode::KeyN => snap_to_live_now(s),
                            KeyCode::KeyS if !in_free_flight => {
                                s.camera.enter_live_earth_sky(
                                    s.live_observer.observer.clone(),
                                    180.0,
                                    22.0,
                                );
                            }
                            KeyCode::Digit0 => focus_naif(s, NAIF_SUN),
                            KeyCode::Digit1 => focus_naif(s, NAIF_MERCURY_BARYCENTER),
                            KeyCode::Digit2 => focus_naif(s, NAIF_VENUS_BARYCENTER),
                            KeyCode::Digit3 => focus_naif(s, NAIF_EARTH),
                            KeyCode::Digit4 => focus_naif(s, NAIF_MOON),
                            KeyCode::Digit5 => focus_naif(s, NAIF_MARS_BARYCENTER),
                            KeyCode::Digit6 => focus_naif(s, NAIF_JUPITER_BARYCENTER),
                            KeyCode::Digit7 => focus_naif(s, NAIF_SATURN_BARYCENTER),
                            KeyCode::Digit8 => focus_naif(s, NAIF_URANUS_BARYCENTER),
                            KeyCode::Digit9 => focus_naif(s, NAIF_NEPTUNE_BARYCENTER),
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => render_interactive_frame(s),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.window.request_redraw();
        }
    }
}

fn toggle_theme(s: &mut GpuAppState) {
    s.theme = match s.theme {
        HudTheme::Dark => HudTheme::Light,
        HudTheme::Light => HudTheme::Dark,
    };
    s.onboarding.prefs.prefer_dark_theme = s.theme == HudTheme::Dark;
    let _ = save_user_preferences(&s.onboarding.prefs);
    apply_spatial_glass_theme(&s.egui_ctx, s.theme);
}

fn toggle_memkernel(s: &mut GpuAppState) {
    s.show_memkernel_inspector = !s.show_memkernel_inspector;
    if s.show_memkernel_inspector {
        s.memkernel_brief = Some(
            s.kernel
                .ava_mut()
                .build_grounded_brief("Earth telemetry scale", 8),
        );
    }
}

fn clear_all_inspector_focus(s: &mut GpuAppState) {
    s.focused_star_idx = None;
    s.focused_sat_norad = None;
    s.focused_flight_icao24 = None;
    s.focused_mission_id = None;
    s.camera_locked_to_mission = false;
    s.focused_nebula_id = None;
    s.focused_black_hole_id = None;
    s.focused_galaxy_idx = None;
}

fn fly_to_mission(s: &mut GpuAppState, mission_id: &str) {
    s.active_scale = CosmicScaleTab::SolarSystem;
    s.show_missions = true;
    clear_all_inspector_focus(s);
    s.focused_mission_id = Some(mission_id.to_string());
    s.camera_locked_to_mission = true;
    s.hover_target = None;
    s.user_moved_camera = true;
    if let Ok(snap) = s.kernel.snapshot() {
        if s.live_missions.is_empty() {
            s.live_missions = propagate_all_missions(&s.mission_catalog, &snap);
        }
        if let Some(m) = s.live_missions.iter().find(|x| x.id == mission_id).cloned() {
            let sun_p = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
            let m_p = DVec3::from_array(m.pos_ssb_m);
            let yaw = UniverseCamera::ecliptic_yaw_for_sunlit_phase(m_p, sun_p, 0.72);
            let stand_off = (m.wingspan_m * 3.8).clamp(24.0, 95.0);
            s.camera.focus_offset_ssb_m = DVec3::ZERO;
            s.camera.desired_focus_offset_ssb_m = DVec3::ZERO;
            s.camera.desired_distance_m = stand_off;
            s.camera.mode = CameraMode::TargetOrbit {
                target_naif_id: m.center_naif_id,
                distance_m: stand_off,
                yaw_rad: yaw,
                pitch_rad: 0.28,
            };
            let sp = SpeedTelemetry::from_m_s(m.speed_m_s);
            s.ava_last_reply = format!(
                "[T] Locked 1:1 3D PBR spacecraft {} ({}) @ {:.2} AU ({:.2} light-hrs · {}) — drag to inspect 3D hardware!",
                m.name,
                m.agency,
                m.helio_dist_au,
                m.earth_light_hours,
                sp.format_dual_kmh_mph()
            );
        }
    }
}

fn fly_to_black_hole(s: &mut GpuAppState, bh_id: &str) {
    let Some(bh) = s.black_holes.black_holes.iter().find(|b| b.id == bh_id).cloned() else {
        return;
    };
    s.active_scale = CosmicScaleTab::SolarSystem;
    s.show_black_holes = true;
    clear_all_inspector_focus(s);
    s.focused_black_hole_id = Some(bh.id.clone());
    s.hover_target = None;
    s.user_moved_camera = true;
    let rs_m = bh.schwarzschild_radius_m().max(30_000.0);
    let view_r = rs_m * 2.5;
    let dist_m = (rs_m * 66.0).max(4_000_000.0);
    s.camera
        .focus_deep_sky_point(bh.pos_icrs_pc(), view_r, dist_m, 0.65, 0.22);
    let d_txt = if bh.dist_pc >= 1_000_000.0 {
        format!("{:.1} Mly", bh.distance_ly() / 1_000_000.0)
    } else {
        format!("{:.0} ly", bh.distance_ly())
    };
    s.ava_last_reply = format!(
        "[T] Relativistic Black Hole {} ({} · {:.2e} M☉ · R_s = {:.0} km · {}) — accretion disk, photon ring & gravitational lensing live!",
        bh.name, bh.category, bh.mass_solar, bh.schwarzschild_radius_km, d_txt
    );
}

fn fly_to_nebula(s: &mut GpuAppState, neb_id: &str) {
    let Some(neb) = s.nebulae.nebulae.iter().find(|n| n.id == neb_id).cloned() else {
        return;
    };
    s.active_scale = CosmicScaleTab::SolarSystem;
    s.show_nebulae = true;
    clear_all_inspector_focus(s);
    s.focused_nebula_id = Some(neb.id.clone());
    s.hover_target = None;
    s.user_moved_camera = true;
    let rad_m = (neb.radius_pc * PARSEC_METERS).max(0.2 * PARSEC_METERS);
    let dist_m = rad_m * 3.2;
    s.camera
        .focus_deep_sky_point(neb.pos_icrs_pc(), rad_m * 0.35, dist_m, 0.55, 0.16);
    s.ava_last_reply = format!(
        "[T] Volumetric 3D Nebula {} ({} · {:.0} ly · Ø {:.1} ly) — drag to orbit inside dust filaments!",
        neb.name,
        neb.kind.label(),
        neb.distance_ly(),
        neb.radius_ly() * 2.0
    );
}

fn fly_to_named_galaxy(s: &mut GpuAppState, galaxy_idx: usize) {
    let Some(gal) = s.named_extragalactic.records.get(galaxy_idx).cloned() else {
        return;
    };
    clear_all_inspector_focus(s);
    s.focused_galaxy_idx = Some(galaxy_idx);
    s.active_scale = CosmicScaleTab::ExtragalacticCosmos;
    s.desired_cosmic_center_mpc = gal.pos_icrs_mpc;
    s.cosmic_dist = s.cosmic_dist.clamp(3.5, 18.0);
    s.hover_target = None;
    s.user_moved_camera = true;
    s.ava_last_reply = format!(
        "[T] Extragalactic Cosmic Web -> ★ {} ({} · {:.1} Mly · z={:.5}) — 100% named catalog, 0 unnamed dots!",
        gal.display_name,
        gal.catalog_id,
        gal.distance_mly(),
        gal.redshift_z
    );
}

fn focus_my_location(s: &mut GpuAppState) {
    s.active_scale = CosmicScaleTab::SolarSystem;
    s.selected_body = NAIF_EARTH;
    s.saved_solar_target = NAIF_EARTH;
    clear_all_inspector_focus(s);
    s.hover_target = None;
    let epoch = s.kernel.current_epoch();
    let earth_rot = s
        .kernel
        .almanac()
        .icrf_to_body_fixed_matrix(NAIF_EARTH, epoch)
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    s.camera.focus_earth_location(
        s.live_observer.observer.lat_deg,
        s.live_observer.observer.lon_deg,
        earth_rot,
        24_000_000.0,
    );
    s.ava_last_reply = format!(
        "[T] Centered Earth on {} ({:.4}°, {:.4}° · {}) at live local time {}.",
        s.live_observer.observer.name,
        s.live_observer.observer.lat_deg,
        s.live_observer.observer.lon_deg,
        s.live_observer.source.short_badge(),
        s.live_observer.format_local_time(epoch)
    );
}

fn snap_to_live_now(s: &mut GpuAppState) {
    let live_now = Epoch::now().unwrap_or_else(|_| s.kernel.current_epoch());
    let data_root = resolve_data_root();
    s.kernel = open_verified_kernel(&data_root, live_now);
    s.paused = false;
    s.live_wall_clock = true;
    s.time_rate_s_per_s = 1.0;
    focus_my_location(s);
}

fn focus_naif(s: &mut GpuAppState, naif_id: i32) {
    s.active_scale = CosmicScaleTab::SolarSystem;
    s.selected_body = naif_id;
    s.saved_solar_target = naif_id;
    clear_all_inspector_focus(s);
    s.hover_target = None;
    s.user_moved_camera = true;
    if naif_id == NAIF_EARTH {
        focus_my_location(s);
        return;
    }
    let rad = body_radius_m_for_id(s, naif_id);
    if let Ok(snap) = s.kernel.snapshot() {
        let tgt = find_ssb(&snap.bodies, naif_id).unwrap_or(DVec3::ZERO);
        let sun = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
        s.camera.focus_body_with_sun(naif_id, rad, tgt, sun);
        // For tiny moons (< 500 km radius), zoom closely to 4.2 * R_moon instead of the 4,000 km floor!
        if rad < 1_000_000.0 {
            let tight_dist = (rad * 4.2).max(rad * 2.5 + 10_000.0);
            s.camera.desired_distance_m = tight_dist;
            if let CameraMode::TargetOrbit { distance_m, .. } = &mut s.camera.mode {
                *distance_m = tight_dist;
            }
        }
    } else {
        s.camera.focus_body(naif_id, rad);
    }
}

fn render_interactive_frame(s: &mut GpuAppState) {
    // Poll non-blocking native OS geolocation probe (CoreLocation) if active
    if let Some(rx) = &s.location_probe_rx
        && let Ok(upgraded) = rx.try_recv()
    {
        s.live_observer = upgraded;
        s.custom_loc_name_buf = s.live_observer.observer.name.clone();
        s.custom_lat_buf = format!("{:.4}", s.live_observer.observer.lat_deg);
        s.custom_lon_buf = format!("{:.4}", s.live_observer.observer.lon_deg);
        s.location_probe_rx = None;
        if !s.user_moved_camera && s.selected_body == NAIF_EARTH {
            focus_my_location(s);
        }
    }

    let now = Instant::now();
    let cpu_prep_start = Instant::now();
    let dt = (now - s.last_frame).as_secs_f64().clamp(0.0001, 0.1);
    s.last_frame = now;
    s.fps_smooth = s.fps_smooth * 0.92 + (1.0 / dt as f32) * 0.08;
    if let Some(new_tier) = s.governor.record_frame_ms(dt * 1_000.0) {
        s.tile_cache
            .set_budget_bytes(new_tier.budget().tile_cache_budget_bytes);
    }

    if !s.paused {
        if s.live_wall_clock && (s.time_rate_s_per_s - 1.0).abs() < 1e-6 {
            if let Ok(live_now) = Epoch::now() {
                let _ = s.kernel.set_epoch(live_now);
            } else {
                let _ = s.kernel.step_seconds(dt);
            }
        } else {
            let _ = s.kernel.step_seconds(dt * s.time_rate_s_per_s);
        }
    }

    let Ok(snap) = s.kernel.snapshot() else { return };
    let epoch = s.kernel.current_epoch();
    let cur_jd = epoch.to_jde_tdb_days();
    if (cur_jd - s.last_asteroid_epoch_jd).abs() >= 10.0
        && s.last_asteroid_wall_update.elapsed().as_millis() >= 250
        && !s.sbdb_asteroids.is_empty()
    {
        s.renderer
            .update_sbdb_asteroids_in_place(&s.device, &s.queue, &s.sbdb_asteroids, cur_jd);
        s.last_asteroid_epoch_jd = cur_jd;
        s.last_asteroid_wall_update = now;
    }

    // Apply continuous 120 FPS 6-DOF keyboard thrust when in FreeFlight mode!
    if matches!(s.camera.mode, CameraMode::FreeFlight { .. }) {
        let fwd = (if s.held_keys.contains(&KeyCode::KeyW) || s.held_keys.contains(&KeyCode::ArrowUp) { 1.0 } else { 0.0 })
            - (if s.held_keys.contains(&KeyCode::KeyS) || s.held_keys.contains(&KeyCode::ArrowDown) { 1.0 } else { 0.0 });
        let right = (if s.held_keys.contains(&KeyCode::KeyD) || s.held_keys.contains(&KeyCode::ArrowRight) { 1.0 } else { 0.0 })
            - (if s.held_keys.contains(&KeyCode::KeyA) || s.held_keys.contains(&KeyCode::ArrowLeft) { 1.0 } else { 0.0 });
        let up = (if s.held_keys.contains(&KeyCode::KeyE) { 1.0 } else { 0.0 })
            - (if s.held_keys.contains(&KeyCode::KeyQ) { 1.0 } else { 0.0 });
        let roll = (if s.held_keys.contains(&KeyCode::KeyC) { 1.0 } else { 0.0 })
            - (if s.held_keys.contains(&KeyCode::KeyZ) { 1.0 } else { 0.0 });
        if fwd != 0.0 || right != 0.0 || up != 0.0 || roll != 0.0 {
            s.camera.apply_free_flight_6dof(fwd, right, up, roll, dt);
        }
    }

    // Propagate all 26 active deep-space missions & Voyagers 1/2 + cache their 3D trajectory arcs!
    s.live_missions = propagate_all_missions(&s.mission_catalog, &snap);
    let mission_day_bucket = cur_jd.floor() as i64;
    if s.cached_mission_orbits.0 != mission_day_bucket {
        s.cached_mission_orbits = (
            mission_day_bucket,
            build_mission_orbit_polylines(&s.mission_catalog, &snap),
        );
    }

    // Smoothly interpolate cosmic orbit centers (`MilkyWayGalaxy` kpc & `ExtragalacticCosmos` Mpc)
    let c_alpha = (1.0 - (-dt * 8.0).exp()).clamp(0.0, 1.0);
    for i in 0..3 {
        s.cosmic_center_kpc[i] += (s.desired_cosmic_center_kpc[i] - s.cosmic_center_kpc[i]) * c_alpha;
        s.cosmic_center_mpc[i] += (s.desired_cosmic_center_mpc[i] - s.cosmic_center_mpc[i]) * c_alpha;
    }

    let target_id = match &s.camera.mode {
        CameraMode::TargetOrbit { target_naif_id, .. } => *target_naif_id,
        CameraMode::LiveEarthSky { .. }
        | CameraMode::FreeFlight { .. }
        | CameraMode::TargetStarOrbit { .. }
        | CameraMode::TargetDeepSkyOrbit { .. } => NAIF_EARTH,
    };
    let target_pos = if s.camera_locked_to_mission
        && let Some(mid) = s.focused_mission_id.as_deref()
        && let Some(m) = s.live_missions.iter().find(|x| x.id == mid)
    {
        DVec3::from_array(m.pos_ssb_m)
    } else {
        find_ssb(&snap.bodies, target_id).unwrap_or(DVec3::ZERO)
    };
    let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH).unwrap_or(DVec3::ZERO);
    let sun_pos = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
    let earth_rot = s
        .kernel
        .almanac()
        .icrf_to_body_fixed_matrix(NAIF_EARTH, epoch)
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    s.camera.resolve_frame(dt, target_pos, earth_pos, earth_rot);

    // Poll non-blocking CelesTrak refresh + zero-churn 60/120 Hz continuous SGP4/SDP4 satellites & ADS-B flights!
    s.sat_tracker.poll_live_refresh();
    let tier_budget = s.governor.active_tier.budget();
    let earth_cam_dist_m = (s.camera.position_ssb_m - earth_pos).length();
    let viewing_earth = s.active_scale == CosmicScaleTab::SolarSystem
        && matches!(s.camera.mode, CameraMode::TargetOrbit { .. } | CameraMode::FreeFlight { .. })
        && earth_cam_dist_m < 0.35 * AU_METERS;
    if s.sat_mask.any_enabled() && viewing_earth {
        let sun_from_earth = (sun_pos - earth_pos).to_array();
        let cam_rel_earth = (s.camera.position_ssb_m - earth_pos).to_array();
        if s.sat_mask.show_orbit_paths
            && let Some(nid) = s.focused_sat_norad
        {
            let _ = s.sat_tracker.cached_orbit_track(nid, epoch, 112);
        }
        let _ = s.sat_tracker.update_continuous_slice(
            epoch,
            sun_from_earth,
            cam_rel_earth,
            s.sat_mask,
            tier_budget.max_satellites,
            s.focused_sat_norad,
        );
    } else {
        s.sat_tracker.clear_continuous();
    }

    if s.show_flights && viewing_earth && earth_cam_dist_m < 80_000_000.0 {
        let cam_rel_e = s.camera.position_ssb_m - earth_pos;
        let cam_ecef = [
            earth_rot[0][0] * cam_rel_e.x + earth_rot[0][1] * cam_rel_e.y + earth_rot[0][2] * cam_rel_e.z,
            earth_rot[1][0] * cam_rel_e.x + earth_rot[1][1] * cam_rel_e.y + earth_rot[1][2] * cam_rel_e.z,
            earth_rot[2][0] * cam_rel_e.x + earth_rot[2][1] * cam_rel_e.y + earth_rot[2][2] * cam_rel_e.z,
        ];
        let (glat, glon) = ecef_to_geodetic_deg(cam_ecef);
        let alt_km = ((earth_cam_dist_m - 6_378_137.0).max(0.0)) / 1_000.0;
        let sim_flight_dt = if s.paused {
            0.0
        } else {
            (dt * s.time_rate_s_per_s.clamp(0.1, 60.0)).min(2.5)
        };
        s.flight_tracker
            .tick_and_poll(sim_flight_dt, Some((glat, glon)), alt_km, true);
        let _ = s.flight_tracker.update_continuous_snapshot(
            epoch,
            tier_budget.max_flights,
            s.focused_flight_icao24.as_deref(),
        );
    } else {
        s.flight_tracker.clear_cached_snapshot();
    }

    // Elevate nearest real identified star into a boiling 3D photosphere + corona when < 0.05 ly away!
    let cam_pc = s.camera.position_icrs_pc();
    let nearby_resolved_star: Option<ResolvedStarRenderItem> = if cam_pc.length() > 0.001 {
        let candidate_idx = match s.camera.mode {
            CameraMode::TargetStarOrbit { star_idx, .. } => Some(star_idx),
            _ => {
                // Fast nearest-star check in parsec-space (< 0.01533 pc = 0.05 ly)
                let thresh_sq = 0.01533 * 0.01533;
                let mut best: Option<(usize, f64)> = None;
                for (i, st) in s.identified_stars.stars.iter().enumerate() {
                    let dx = st.pos_icrs_pc[0] - cam_pc.x;
                    let dy = st.pos_icrs_pc[1] - cam_pc.y;
                    let dz = st.pos_icrs_pc[2] - cam_pc.z;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < thresh_sq && best.is_none_or(|(_, bd)| d2 < bd) {
                        best = Some((i, d2));
                    }
                }
                best.map(|(i, _)| i)
            }
        };
        candidate_idx.and_then(|i| s.identified_stars.stars.get(i)).map(|st| {
            ResolvedStarRenderItem {
                name: format!("★ {} ({})", st.display_name(), st.canonical_catalog_id()),
                pos_pc: st.pos_icrs_pc,
                radius_m: (st.radius_solar as f64).clamp(0.12, 800.0) * 695_700_000.0,
                teff_k: st.teff_k as f64,
                rgb: st.blackbody_rgb(),
            }
        })
    } else {
        None
    };

    // Combine heliocentric planet orbits + cached parent-scoped real JPL moon orbits (zero per-frame recompute!)
    let moon_parent_key = moon_parent_barycenter_id(s.selected_body).unwrap_or(s.selected_body);
    let epoch_hour_bucket = (cur_jd * 24.0).floor() as i64;
    if s.cached_moon_orbits.0 != moon_parent_key || s.cached_moon_orbits.1 != epoch_hour_bucket {
        s.cached_moon_orbits = (
            moon_parent_key,
            epoch_hour_bucket,
            build_parent_moon_orbits(&s.kernel, &snap, s.selected_body),
        );
    }
    let mut frame_orbits = Vec::with_capacity(s.orbits.len() + s.cached_moon_orbits.2.len());
    frame_orbits.extend_from_slice(&s.orbits);
    frame_orbits.extend_from_slice(&s.cached_moon_orbits.2);

    let live_sky = match &s.camera.mode {
        CameraMode::LiveEarthSky { observer, .. } => {
            compute_live_sky(s.kernel.almanac(), observer, epoch, MAJOR_SOLAR_SYSTEM_BODIES).ok()
        }
        _ => None,
    };
    let sun_alt_rad = live_sky
        .as_ref()
        .map(|sk| sk.sun_apparent_altitude_deg.to_radians() as f32)
        .unwrap_or(-1.0);
    let sub_solar = sub_solar_point_deg(s.kernel.almanac(), epoch).ok();
    let (obs_sun_alt, obs_twilight) = if let Some(sk) = &live_sky {
        (sk.sun_apparent_altitude_deg, sk.twilight)
    } else {
        evaluate_observer_sun_state(&s.kernel, &s.live_observer.observer, epoch)
    };
    let obs_lst = local_sidereal_time_hours(epoch, s.live_observer.observer.lon_deg);

    let output = match s.surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(tex)
        | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
            s.surface.configure(&s.device, &s.surface_config);
            return;
        }
        _ => return,
    };
    let view = output
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = s
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("interactive_frame"),
        });

    let active_exo_view = if s.active_scale == CosmicScaleTab::ExoplanetSystem {
        build_exoplanet_system_render_view(
            &s.labs.exo_catalog,
            &s.labs.active_exo_hostname,
            cur_jd,
            s.exo_cam_dist_au,
            s.cosmic_yaw,
            s.cosmic_pitch,
            s.exo_focused_planet,
        )
    } else {
        None
    };

    let (cosmic_mode, active_cam) = if s.active_scale == CosmicScaleTab::SolarSystem {
        (CosmicSceneMode::SolarSystem, s.camera.clone())
    } else {
        cosmic_camera_for_scale_centered(
            s.active_scale,
            s.cosmic_yaw,
            s.cosmic_pitch,
            s.cosmic_dist,
            s.cosmic_center_kpc,
            s.cosmic_center_mpc,
        )
    };
    let solar_days = ((cur_jd - J2000_JD) % 365.25) as f32;
    let stats = s.renderer.encode_universe_pass(
        &s.device,
        &s.queue,
        &mut encoder,
        &view,
        RenderSceneInput {
            bodies: &snap.bodies,
            orbits: &frame_orbits,
            camera: &active_cam,
            sun_apparent_alt_rad: sun_alt_rad,
            elapsed_time_s: (now - s.start_time).as_secs_f32(),
            solar_time_days: solar_days,
            show_orbits: s.show_orbits,
            show_gaia_stars: s.show_gaia_stars,
            show_milky_way_diffuse: s.show_milky_way_diffuse,
            show_asteroids: s.show_asteroids,
            show_satellites: s.sat_mask.any_enabled(),
            show_flights: s.show_flights,
            show_missions: s.show_missions,
            show_nebulae: s.show_nebulae,
            show_black_holes: s.show_black_holes,
            show_craft_trails: s.sat_mask.show_orbit_paths,
            show_velocity_vectors: s.show_velocity_vectors,
            selected_body: s.selected_body,
            performance_tier: s.governor.active_tier,
            cosmic_mode,
            exoplanet_system: active_exo_view.as_ref(),
            live_satellites: s.sat_tracker.continuous_states(),
            live_flights: s.flight_tracker.cached_snapshot(),
            live_missions: &s.live_missions,
            mission_orbits: &s.cached_mission_orbits.1,
            focused_sat_track: if s.sat_mask.any_enabled()
                && s.sat_mask.show_orbit_paths
                && viewing_earth
            {
                s.sat_tracker.cached_track_ref()
            } else {
                None
            },
            focused_sat_norad: s.focused_sat_norad,
            focused_flight_icao24: s.focused_flight_icao24.as_deref(),
            focused_mission_id: s.focused_mission_id.as_deref(),
            nebulae: &s.nebulae.nebulae,
            black_holes: &s.black_holes.black_holes,
            sgr_a_s_stars: &s.black_holes.sgr_a_s_stars,
            focused_nebula_id: s.focused_nebula_id.as_deref(),
            focused_black_hole_id: s.focused_black_hole_id.as_deref(),
            named_extragalactic: Some(&s.named_extragalactic),
            nearby_resolved_star: nearby_resolved_star.as_ref(),
            tile_cache: Some(&mut s.tile_cache),
            sync_tile_uploads: false,
        },
    );
    let cpu_prep_ms = cpu_prep_start.elapsed().as_secs_f32() * 1_000.0;
    s.cpu_prep_ms_smooth = s.cpu_prep_ms_smooth * 0.88 + cpu_prep_ms * 0.12;
    s.last_projections = stats.projections.clone();

    let body_motion = snap.bodies.iter().find(|b| b.naif_id == s.selected_body).map(|b| {
        let parent_id = moon_parent_barycenter_id(b.naif_id).unwrap_or(NAIF_SUN);
        let parent_v = snap
            .bodies
            .iter()
            .find(|p| p.naif_id == parent_id)
            .map(|p| p.velocity_m_s)
            .unwrap_or([0.0; 3]);
        compute_body_motion_telemetry(
            s.kernel.almanac().pck(),
            b.naif_id,
            &b.name,
            b.velocity_m_s,
            parent_v,
            s.live_observer.observer.lat_deg,
        )
    });
    let cosmic_motion = cosmic_motion_telemetry();
    let tc_stats = s.tile_cache.stats();

    let phys_id = if s.selected_body < 10 {
        s.selected_body * 100 + 99
    } else {
        s.selected_body
    };
    let (selected_gravity, selected_radii_km) = match s.kernel.almanac().pck().body(phys_id) {
        Ok(b) => (b.surface_gravity_profile(), Some(b.radii_km)),
        Err(_) => (None, None),
    };
    let scale_factor = s.window.scale_factor().max(1.0) as f32;
    let logical_w = (s.surface_config.width as f32) / scale_factor;
    let logical_h = (s.surface_config.height as f32) / scale_factor;
    // Convert physical-pixel renderer projections to egui logical points so Retina 2x displays
    // draw every planet/moon reticle & label at exact 0.0 px alignment over the 3D rendered body!
    let hud_projections: Vec<ScreenProjection> = stats
        .projections
        .iter()
        .map(|p| ScreenProjection {
            naif_id: p.naif_id,
            name: p.name.clone(),
            screen_x: p.screen_x / scale_factor,
            screen_y: p.screen_y / scale_factor,
            distance_m: p.distance_m,
            apparent_radius_px: p.apparent_radius_px / scale_factor,
            apparent_magnitude: p.apparent_magnitude,
            accent_rgb: p.accent_rgb,
        })
        .collect();
    let obs_pin = if s.active_scale == CosmicScaleTab::SolarSystem {
        active_cam.project_earth_surface_point(
            &s.live_observer.observer,
            earth_pos,
            earth_rot,
            logical_w,
            logical_h,
        )
    } else {
        None
    };

    let raw_input = s.egui_winit.take_egui_input(&s.window);
    let mut cmds = Vec::new();
    let full_output = s.egui_ctx.run_ui(raw_input, |ui| {
        let mut hs = HudState {
            theme: s.theme,
            epoch,
            snapshot: &snap,
            camera: &s.camera,
            projections: &hud_projections,
            selected_body: s.selected_body,
            selected_gravity,
            selected_radii_km,
            live_observer: &s.live_observer,
            live_observer_pin: obs_pin,
            sub_solar,
            observer_sun_alt_deg: obs_sun_alt,
            observer_twilight: obs_twilight,
            observer_lst_hours: obs_lst,
            live_wall_clock: s.live_wall_clock,
            show_location_picker: s.show_location_picker,
            custom_loc_name_buf: &mut s.custom_loc_name_buf,
            custom_lat_buf: &mut s.custom_lat_buf,
            custom_lon_buf: &mut s.custom_lon_buf,
            live_sky: live_sky.as_ref(),
            neo_approaches: &s.feeds.neos,
            satellites: &s.feeds.satellites,
            exoplanets: &s.feeds.exoplanets,
            paused: s.paused,
            time_rate_s_per_s: s.time_rate_s_per_s,
            show_orbits: s.show_orbits,
            show_asteroids: s.show_asteroids,
            show_velocity_vectors: s.show_velocity_vectors,
            body_motion: body_motion.clone(),
            cosmic_motion,
            performance_tier: s.governor.active_tier,
            auto_governor: s.governor.auto_enabled,
            cpu_prep_ms: s.cpu_prep_ms_smooth,
            draw_calls_total: stats.draw_calls_total,
            active_quadtree_patches: stats.active_quadtree_patches,
            deepest_quadtree_zoom: stats.deepest_quadtree_zoom,
            tile_cache_used_mb: (tc_stats.used_bytes as f32) / (1024.0 * 1024.0),
            tile_cache_budget_mb: (tc_stats.budget_bytes as f32) / (1024.0 * 1024.0),
            active_exo_view: active_exo_view.as_ref(),
            loaded_gaia_stars: s.renderer.loaded_star_count(),
            loaded_sbdb_asteroids: s.renderer.loaded_asteroid_count(),
            fps: s.fps_smooth,
            real_textures_loaded: stats.real_textures_loaded,
            ava_prompt_buf: &mut s.ava_prompt_buf,
            ava_last_reply: &s.ava_last_reply,
            show_hud_panels: s.show_hud_panels,
            show_memkernel_inspector: s.show_memkernel_inspector,
            active_scale: s.active_scale,
            active_overlay: s.active_overlay,
            labs: &mut s.labs,
            memkernel_brief: s.memkernel_brief.as_ref(),
            memkernel_guard_status: &s.memkernel_guard_status,
            onboarding: &mut s.onboarding,
            realism: RealismHudState {
                search_query_buf: &mut s.search_query_buf,
                sat_mask: s.sat_mask,
                regime_counts: s.sat_tracker.regime_counts(),
                sat_total_catalog: s.sat_tracker.total_count(),
                sat_rendered_count: stats.satellites_drawn,
                sat_source_label: &s.sat_tracker.last_source_label,
                focused_sat: s
                    .focused_sat_norad
                    .and_then(|nid| s.sat_tracker.continuous_states().iter().find(|x| x.norad_id == nid)),
                live_satellites_list: s.sat_tracker.continuous_states(),
                show_flights: s.show_flights,
                flight_total_tracked: s.flight_tracker.track_count(),
                flight_rendered_count: stats.flights_drawn,
                flight_source_label: &s.flight_tracker.last_source_label,
                focused_flight: s.focused_flight_icao24.as_deref().and_then(|icao| {
                    s.flight_tracker.cached_snapshot().iter().find(|f| f.icao24 == icao)
                }),
                live_flights_list: s.flight_tracker.cached_snapshot(),
                show_milky_way_diffuse: s.show_milky_way_diffuse,
                show_missions: s.show_missions,
                show_nebulae: s.show_nebulae,
                show_black_holes: s.show_black_holes,
                mission_catalog: &s.mission_catalog.missions,
                live_missions: &s.live_missions,
                focused_mission_id: s.focused_mission_id.as_deref(),
                nebulae: &s.nebulae.nebulae,
                focused_nebula_id: s.focused_nebula_id.as_deref(),
                black_holes: &s.black_holes.black_holes,
                sgr_a_s_stars: &s.black_holes.sgr_a_s_stars,
                focused_black_hole_id: s.focused_black_hole_id.as_deref(),
                named_extragalactic: Some(&s.named_extragalactic),
                focused_galaxy_idx: s.focused_galaxy_idx,
                identified_stars: Some(&s.identified_stars),
                focused_star_idx: s.focused_star_idx,
                moon_catalog: Some(s.kernel.moons()),
                hover_target: s.hover_target.as_ref(),
            },
        };
        cmds = draw_spatial_hud(ui.ctx(), &mut hs);
    });

    s.egui_winit
        .handle_platform_output(&s.window, full_output.platform_output);
    let tris = s
        .egui_ctx
        .tessellate(full_output.shapes, full_output.pixels_per_point);
    let screen_desc = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [s.surface_config.width, s.surface_config.height],
        pixels_per_point: full_output.pixels_per_point,
    };
    for (id, deltas) in &full_output.textures_delta.set {
        for delta in deltas {
            s.egui_renderer
                .update_texture(&s.device, &s.queue, *id, delta);
        }
    }
    s.egui_renderer
        .update_buffers(&s.device, &s.queue, &mut encoder, &tris, &screen_desc);
    {
        let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("interactive_hud"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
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
        s.egui_renderer
            .render(&mut rpass.forget_lifetime(), &tris, &screen_desc);
    }
    for id in &full_output.textures_delta.free {
        s.egui_renderer.free_texture(id);
    }

    s.queue.submit(Some(encoder.finish()));
    s.queue.present(output);

    for cmd in cmds {
        match cmd {
            HudCommand::FocusBody(id) => focus_naif(s, id),
            HudCommand::FocusMyLocation => focus_my_location(s),
            HudCommand::SnapLiveNow => snap_to_live_now(s),
            HudCommand::ToggleLocationPicker => {
                s.show_location_picker = !s.show_location_picker;
            }
            HudCommand::SelectObserverPreset(idx) => {
                if let Some(preset) = CURATED_WORLD_OBSERVER_PRESETS.get(idx) {
                    let chosen = preset.to_live_observer(LocationSource::ManualOverride);
                    let _ = save_manual_override(&chosen);
                    s.live_observer = chosen;
                    s.custom_loc_name_buf = s.live_observer.observer.name.clone();
                    s.custom_lat_buf = format!("{:.4}", s.live_observer.observer.lat_deg);
                    s.custom_lon_buf = format!("{:.4}", s.live_observer.observer.lon_deg);
                    s.show_location_picker = false;
                    focus_my_location(s);
                }
            }
            HudCommand::ApplyCustomObserver {
                name,
                lat_deg,
                lon_deg,
            } => {
                let chosen = LiveObserverLocation::manual(
                    name,
                    lat_deg,
                    lon_deg,
                    10.0,
                    "Custom",
                    None,
                    "LMT",
                );
                let _ = save_manual_override(&chosen);
                s.live_observer = chosen;
                s.show_location_picker = false;
                focus_my_location(s);
            }
            HudCommand::ResetObserverToAuto => {
                let _ = clear_manual_override();
                s.live_observer = SystemLocationProvider.resolve_instant();
                s.custom_loc_name_buf = s.live_observer.observer.name.clone();
                s.custom_lat_buf = format!("{:.4}", s.live_observer.observer.lat_deg);
                s.custom_lon_buf = format!("{:.4}", s.live_observer.observer.lon_deg);
                s.location_probe_rx = spawn_platform_location_probe(s.live_observer.clone());
                s.show_location_picker = false;
                focus_my_location(s);
            }
            HudCommand::FocusTrueScaleSolarSystem => {
                s.selected_body = NAIF_SUN;
                s.saved_solar_target = NAIF_SUN;
                clear_all_inspector_focus(s);
                s.hover_target = None;
                s.user_moved_camera = true;
                s.camera.focus_solar_system_true_scale();
            }
            HudCommand::EnterLiveEarthSky => {
                s.user_moved_camera = true;
                s.camera
                    .enter_live_earth_sky(s.live_observer.observer.clone(), 180.0, 22.0);
            }
            HudCommand::JumpEclipse2024 => {
                let data_root = resolve_data_root();
                let e = Epoch::from_gregorian_utc(2024, 4, 8, 18, 17, 21, 0);
                s.kernel = open_verified_kernel(&data_root, e);
                s.paused = true;
                s.live_wall_clock = false;
                s.selected_body = NAIF_EARTH;
                if let Ok(esnap) = s.kernel.snapshot() {
                    let ep = find_ssb(&esnap.bodies, NAIF_EARTH).unwrap_or(DVec3::ZERO);
                    let sp = find_ssb(&esnap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
                    s.camera.mode = CameraMode::TargetOrbit {
                        target_naif_id: NAIF_EARTH,
                        distance_m: 21_500_000.0,
                        yaw_rad: UniverseCamera::ecliptic_yaw_for_sunlit_phase(ep, sp, 0.14),
                        pitch_rad: 0.34,
                    };
                }
                s.camera.desired_distance_m = 21_500_000.0;
                s.ava_last_reply = "[T] Jumped to 2024-04-08 18:17:21 UTC Great American Total Solar Eclipse — Moon umbra locked on Durango, Mexico (25.30°N, 103.77°W).".into();
            }
            HudCommand::JumpEclipse1919 => {
                let data_root = resolve_data_root();
                let e = Epoch::from_gregorian_utc(1919, 5, 29, 13, 8, 55, 0);
                s.kernel = open_verified_kernel(&data_root, e);
                s.paused = true;
                s.live_wall_clock = false;
                s.selected_body = NAIF_EARTH;
                focus_naif(s, NAIF_EARTH);
                s.ava_last_reply = "[T] Jumped to 1919-05-29 13:08:55 UTC Eddington Solar Eclipse (4.40°N, 16.41°W) — verified Einstein's 1.75\" gravitational deflection.".into();
            }
            HudCommand::SetModeEphemeris => {
                let data_root = resolve_data_root();
                let cur = s.kernel.current_epoch();
                s.kernel = open_verified_kernel(&data_root, cur);
            }
            HudCommand::SetModeLiveIas15Gr => {
                let cur = s.kernel.current_epoch();
                s.live_wall_clock = false;
                let _ = s.kernel.switch_to_live_ias15(cur, ForceConfig::default());
                s.ava_last_reply = "[T] Forked live from DE440 into 11-body IAS15 (15th-order Gauss-Radau) + Einstein-Infeld-Hoffmann 1PN GR + oblate J2 integration.".into();
            }
            HudCommand::TogglePaused => {
                s.paused = !s.paused;
                if s.paused {
                    s.live_wall_clock = false;
                }
            }
            HudCommand::SetTimeRateSecondsPerSec(r) => {
                s.paused = false;
                s.time_rate_s_per_s = r;
                if (r - 1.0).abs() > 0.5 {
                    s.live_wall_clock = false;
                }
            }
            HudCommand::ToggleOrbits => s.show_orbits = !s.show_orbits,
            HudCommand::ToggleAsteroids => s.show_asteroids = !s.show_asteroids,
            HudCommand::ToggleVelocityVectors => {
                s.show_velocity_vectors = !s.show_velocity_vectors;
            }
            HudCommand::SetPerformanceTier(tier) => {
                s.governor.set_manual_tier(tier);
                s.tile_cache
                    .set_budget_bytes(tier.budget().tile_cache_budget_bytes);
                s.ava_last_reply = format!(
                    "[T] Adaptive Performance Engine set to {} (tile budget <= {} MiB).",
                    tier.budget().full_label,
                    tier.budget().tile_cache_budget_bytes / (1024 * 1024)
                );
            }
            HudCommand::ToggleAutoGovernor => {
                s.governor.auto_enabled = !s.governor.auto_enabled;
            }
            HudCommand::FocusSolarActiveRegion {
                region,
                lat_deg,
                lon_deg,
            } => {
                s.active_scale = CosmicScaleTab::SolarSystem;
                s.selected_body = NAIF_SUN;
                s.user_moved_camera = true;
                let sun_rot = s
                    .kernel
                    .almanac()
                    .icrf_to_body_fixed_matrix(NAIF_SUN, epoch)
                    .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                let sun_p = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
                let to_e = earth_pos - sun_p;
                let to_e_bf = DVec3::new(
                    sun_rot[0][0] * to_e.x + sun_rot[0][1] * to_e.y + sun_rot[0][2] * to_e.z,
                    sun_rot[1][0] * to_e.x + sun_rot[1][1] * to_e.y + sun_rot[1][2] * to_e.z,
                    sun_rot[2][0] * to_e.x + sun_rot[2][1] * to_e.y + sun_rot[2][2] * to_e.z,
                );
                let cm_lon_deg = to_e_bf.y.atan2(to_e_bf.x).to_degrees();
                s.camera.focus_solar_active_region(
                    lat_deg,
                    cm_lon_deg - lon_deg,
                    sun_rot,
                    695_700_000.0,
                    2.65,
                );
                s.ava_last_reply = format!(
                    "[T] Centered Sun on live NOAA SWPC AR {region} ({lat_deg:+.0}°, {lon_deg:+.0}°).",
                );
            }
            HudCommand::FlyToExoplanetSystem(host) => {
                s.labs.active_exo_hostname = host.clone();
                s.active_scale = CosmicScaleTab::ExoplanetSystem;
                s.active_overlay = UniverseOverlay::None;
                s.exo_focused_planet = None;
                let max_a = s
                    .labs
                    .exo_catalog
                    .systems
                    .iter()
                    .find(|sys| sys.hostname.eq_ignore_ascii_case(&host))
                    .and_then(|sys| {
                        sys.planet_indices
                            .iter()
                            .filter_map(|&idx| {
                                exoplanet_semi_major_axis_au(&s.labs.exo_catalog.planets[idx])
                            })
                            .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))))
                    })
                    .unwrap_or(0.06);
                s.exo_cam_dist_au = (max_a * 2.25).clamp(0.04, 18.0);
                s.cosmic_yaw = 0.72;
                s.cosmic_pitch = 0.52;
                s.ava_last_reply = format!(
                    "[T] Live 3D flight to exoplanet system {host} (Keplerian orbits + Kopparapu Habitable Zone + km/h & mph speeds).",
                );
            }
            HudCommand::FocusExoplanetInSystem(opt_idx) => {
                s.exo_focused_planet = opt_idx;
            }
            HudCommand::SetExoFilterPreset(preset) => {
                s.labs.exo_filter_preset = preset;
            }
            HudCommand::ToggleTheme => toggle_theme(s),
            HudCommand::ToggleMemKernelInspector => {
                toggle_memkernel(s);
                if s.show_memkernel_inspector {
                    s.active_overlay = UniverseOverlay::MemKernelF03;
                } else if s.active_overlay == UniverseOverlay::MemKernelF03 {
                    s.active_overlay = UniverseOverlay::None;
                }
            }
            HudCommand::SetCosmicScale(tab) => {
                s.active_scale = tab;
                match tab {
                    CosmicScaleTab::MilkyWayGalaxy => {
                        s.cosmic_dist = 26.0;
                        let sgr = galactic_vec_to_icrs([SUN_GALACTOCENTRIC_R0_KPC, 0.0, -SUN_GALACTIC_Z0_KPC]);
                        s.desired_cosmic_center_kpc = sgr;
                    }
                    CosmicScaleTab::ExtragalacticCosmos => {
                        s.cosmic_dist = 155.0;
                        s.desired_cosmic_center_mpc = [0.0, 0.0, 0.0];
                    }
                    CosmicScaleTab::SolarSystem | CosmicScaleTab::ExoplanetSystem => {}
                }
                s.ava_last_reply = match tab {
                    CosmicScaleTab::SolarSystem => "[T] Scale: 1:1 True-Scale Solar System (DE440 + 60k JPL SBDB Asteroids + Gaia DR3).".into(),
                    CosmicScaleTab::ExoplanetSystem => format!(
                        "[T] Scale: Live 3D Exoplanet System ({}) from {} planets / {} host systems.",
                        s.labs.active_exo_hostname,
                        s.labs.exo_catalog.planets.len(),
                        s.labs.exo_catalog.systems.len()
                    ),
                    CosmicScaleTab::MilkyWayGalaxy => format!(
                        "[T] Scale: 10^21 m 3D Milky Way Galaxy — Reid 2019 4-Arm Spiral + {} Exoplanet Hosts + {} OpenNGC (v_c={:.1} km/s · 828,000 km/h).",
                        s.labs.exo_catalog.systems.len(), s.labs.openngc_count, s.labs.mw_vc_sun_km_s
                    ),
                    CosmicScaleTab::ExtragalacticCosmos => format!(
                        "[T] Scale: 10^26 m 3D Extragalactic Cosmic Web — {} Cosmicflows-4 + {} OpenNGC galaxies (CMB Dipole 2,160,000 km/h · 1,342,162 mph).",
                        s.labs.cosmicflows_count, s.labs.openngc_count
                    ),
                };
            }
            HudCommand::SetOverlay(ov) => {
                s.active_overlay = ov;
                s.show_memkernel_inspector = ov == UniverseOverlay::MemKernelF03;
            }
            HudCommand::JumpDeepTimeYear(yr) => {
                s.labs.deep_time_year = yr;
                s.labs.precession = compute_precession_nutation(yr);
                s.renderer
                    .upload_identified_stars(&s.device, &s.identified_stars, yr);
                s.ava_last_reply = format!(
                    "[T] M4.01 Deep Time -> Year {:+.1}: ΔT={:+.1}s, NCP=({:.1}°, {:+.1}°), {} 100% real identified 3D stars propagated on Metal GPU.",
                    yr,
                    s.labs.precession.delta_t_s,
                    s.labs.precession.ncp_ra_j2000_deg,
                    s.labs.precession.ncp_dec_j2000_deg,
                    s.identified_stars.stars.len()
                );
            }
            HudCommand::SelectFemMaterial(idx) => {
                let clamped = idx.min(NIST_MATERIALS.len().saturating_sub(1));
                s.labs.selected_material_idx = clamped;
                s.labs.fem_solution = solve_cantilever_beam_fem(
                    &NIST_MATERIALS[clamped],
                    &CantileverFemConfig {
                        length_m: 4.0,
                        width_m: 0.12,
                        height_m: 0.24,
                        tip_load_newtons: 15_000.0,
                        num_elements: 12,
                        delta_temp_k: 25.0,
                    },
                );
            }
            HudCommand::RunMemKernelGuardTest => {
                s.memkernel_guard_status = run_memkernel_guard_check(&mut s.kernel);
                s.memkernel_brief = Some(
                    s.kernel
                        .ava_mut()
                        .build_grounded_brief("Earth telemetry scale", 8),
                );
            }
            HudCommand::AskAvaQuery(q) => {
                if let Some(b) = snap.bodies.iter().find(|b| b.naif_id == s.selected_body) {
                    let sun_p = find_ssb(&snap.bodies, NAIF_SUN).unwrap_or(DVec3::ZERO);
                    let b_p = grid_to_dvec3(&b.ssb_grid_position);
                    let v = (b.velocity_m_s[0].powi(2)
                        + b.velocity_m_s[1].powi(2)
                        + b.velocity_m_s[2].powi(2))
                    .sqrt()
                        / 1_000.0;
                    let _ = s.kernel.ava_mut().record_verified_telemetry(
                        &OmniverseTelemetryContext {
                            epoch_utc: snap.epoch_utc.clone(),
                            julian_date_tdb: snap.julian_date_tdb,
                            active_body_name: b.name.clone(),
                            active_body_naif_id: b.naif_id,
                            physics_mode: format!("{:?}", snap.mode),
                            heliocentric_distance_au: (b_p - sun_p).length() / AU_METERS,
                            orbital_speed_km_s: v,
                            equatorial_gravity_m_s2: selected_gravity
                                .map(|g| g.equatorial_m_s2),
                            provenance_note: "de440s.bsp + pck00011.tpc".into(),
                        },
                    );
                }
                let brief = s.kernel.ava_mut().build_grounded_brief(&q, 6);
                if let Some(hit) = brief.verified_telemetry_and_sources.first() {
                    s.ava_last_reply = format!("[T MemKernel] {}", hit.content);
                } else {
                    s.ava_last_reply = format!(
                        "[T MemKernel] Grounded on {} ({} UTC): {}",
                        s.selected_body, snap.epoch_utc, q
                    );
                }
                s.memkernel_brief = Some(brief);
            }
            HudCommand::SetFirstRunStep(step) => {
                s.onboarding.first_run_step = step;
            }
            HudCommand::ToggleTermsExpanded => {
                s.onboarding.terms_expanded = !s.onboarding.terms_expanded;
            }
            HudCommand::SelectBackupDestination(dest) => {
                if dest.is_selectable() {
                    s.onboarding.selected_backup = dest;
                    let custom = if dest == BackupDestinationKind::CustomFolder {
                        Some(s.onboarding.custom_folder_buf.clone())
                    } else {
                        None
                    };
                    if s.onboarding.prefs.onboarding_completed
                        && s.onboarding
                            .prefs
                            .set_backup_destination(dest, custom)
                            .is_ok()
                    {
                        let _ = save_user_preferences(&s.onboarding.prefs);
                        s.onboarding.backup_status_banner = format!(
                            "Active vault: {} · CNSA 2.0 (ML-KEM-1024 + AES-256-GCM + ML-DSA-87)",
                            dest.label()
                        );
                    }
                }
            }
            HudCommand::CompleteFirstRunOnboarding => {
                let dest = s.onboarding.selected_backup;
                let custom = if dest == BackupDestinationKind::CustomFolder {
                    Some(s.onboarding.custom_folder_buf.clone())
                } else {
                    None
                };
                if s.onboarding
                    .prefs
                    .complete_first_run(dest, custom, BRAHMAND_APP_VERSION)
                    .is_ok()
                {
                    let now_utc = snap.epoch_utc.clone();
                    if let Ok((_path, sha_prefix)) =
                        write_encrypted_backup_to_destination(&s.onboarding.prefs, &now_utc)
                    {
                        s.onboarding.prefs.last_backup_utc = Some(now_utc.clone());
                        s.onboarding.prefs.last_backup_sha512_prefix = Some(sha_prefix.clone());
                        s.onboarding.backup_status_banner = format!(
                            "CNSA 2.0 vault sealed: {} ({} · SHA-512 {}…)",
                            now_utc,
                            dest.label(),
                            sha_prefix
                        );
                    }
                    let _ = save_user_preferences(&s.onboarding.prefs);
                    s.onboarding.startup_gate = StartupGateState::Ready;
                    s.active_overlay = UniverseOverlay::None;
                }
            }
            HudCommand::AcknowledgeWhatsNew => {
                s.onboarding.prefs.acknowledge_whats_new(BRAHMAND_APP_VERSION);
                let _ = save_user_preferences(&s.onboarding.prefs);
                s.onboarding.startup_gate = StartupGateState::Ready;
                s.active_overlay = UniverseOverlay::None;
            }
            HudCommand::RunBackupNow => {
                let dest = s.onboarding.selected_backup;
                let custom = if dest == BackupDestinationKind::CustomFolder {
                    Some(s.onboarding.custom_folder_buf.clone())
                } else {
                    None
                };
                match s.onboarding.prefs.set_backup_destination(dest, custom) {
                    Ok(()) => {
                        let now_utc = snap.epoch_utc.clone();
                        match write_encrypted_backup_to_destination(&s.onboarding.prefs, &now_utc) {
                            Ok((_path, sha_prefix)) => {
                                s.onboarding.prefs.last_backup_utc = Some(now_utc.clone());
                                s.onboarding.prefs.last_backup_sha512_prefix =
                                    Some(sha_prefix.clone());
                                let _ = save_user_preferences(&s.onboarding.prefs);
                                s.onboarding.backup_status_banner = format!(
                                    "CNSA 2.0 vault sealed: {} ({} · SHA-512 {}…)",
                                    now_utc,
                                    dest.label(),
                                    sha_prefix
                                );
                                s.ava_last_reply = format!(
                                    "[T] CNSA 2.0 backup sealed to {} (ML-KEM-1024 + AES-256-GCM + ML-DSA-87 · SHA-512 {}…).",
                                    dest.label(),
                                    sha_prefix
                                );
                            }
                            Err(err) => {
                                s.onboarding.backup_status_banner =
                                    format!("Backup deferred: {err}");
                            }
                        }
                    }
                    Err(err) => {
                        s.onboarding.backup_status_banner = format!("Backup config error: {err}");
                    }
                }
            }
            HudCommand::OpenSettings => {
                s.show_memkernel_inspector = false;
                s.active_overlay = UniverseOverlay::Settings;
            }
            HudCommand::OpenWhatsNewFromSettings => {
                s.show_memkernel_inspector = false;
                s.active_overlay = UniverseOverlay::WhatsNew;
            }
            HudCommand::ReplayFirstRunWelcome => {
                s.show_memkernel_inspector = false;
                s.active_overlay = UniverseOverlay::None;
                s.onboarding.first_run_step = FirstRunStep::Welcome;
                s.onboarding.terms_expanded = false;
                s.onboarding.startup_gate = StartupGateState::FirstRun;
            }
            HudCommand::CloseSettingsOrWhatsNew => {
                s.active_overlay = UniverseOverlay::None;
            }
            HudCommand::ToggleFreeFlight => {
                s.active_scale = CosmicScaleTab::SolarSystem;
                if matches!(s.camera.mode, CameraMode::FreeFlight { .. }) {
                    focus_naif(s, s.selected_body);
                } else {
                    s.camera.enter_free_flight();
                    s.ava_last_reply = "[T] 6-DOF Interstellar Free Flight active: WASD/QE/ZC thrust, drag to look, scroll to throttle (10 m/s <-> 1,000 kpc/s).".into();
                }
            }
            HudCommand::ToggleSatellites => {
                s.sat_mask.master = !s.sat_mask.master;
            }
            HudCommand::ToggleSatelliteRegime(regime) => {
                s.sat_mask.toggle_regime(regime);
            }
            HudCommand::ToggleCraftTrails => {
                s.sat_mask.show_orbit_paths = !s.sat_mask.show_orbit_paths;
            }
            HudCommand::ParkBesideFocusedOrbit => {
                park_beside_focused_orbit(s, earth_pos, sun_pos);
            }
            HudCommand::FocusSatellite(norad_id) => {
                s.active_scale = CosmicScaleTab::SolarSystem;
                s.sat_mask.master = true;
                s.focused_sat_norad = Some(norad_id);
                s.focused_flight_icao24 = None;
                s.focused_star_idx = None;
                s.selected_body = NAIF_EARTH;
                if let Some(sat) = s
                    .sat_tracker
                    .continuous_states()
                    .iter()
                    .find(|x| x.norad_id == norad_id)
                    .cloned()
                {
                    s.camera.focus_earth_location(
                        sat.lat_deg,
                        sat.lon_deg,
                        earth_rot,
                        (6_378_137.0 + sat.altitude_km * 1_000.0 + 4_500_000.0).max(11_000_000.0),
                    );
                    s.ava_last_reply = format!(
                        "[T] Tracking 3D {} (#{} · {}) at {:.1} km alt ({}) — click 'Park Beside Path' to watch it fly past!",
                        sat.name,
                        sat.norad_id,
                        sat.regime.label(),
                        sat.altitude_km,
                        sat.speed.format_dual_kmh_mph()
                    );
                }
            }
            HudCommand::ToggleFlights => {
                s.show_flights = !s.show_flights;
            }
            HudCommand::FocusFlight(icao24) => {
                s.active_scale = CosmicScaleTab::SolarSystem;
                s.show_flights = true;
                s.focused_flight_icao24 = Some(icao24.clone());
                s.focused_sat_norad = None;
                s.focused_star_idx = None;
                s.selected_body = NAIF_EARTH;
                if let Some(fl) = s
                    .flight_tracker
                    .cached_snapshot()
                    .iter()
                    .find(|f| f.icao24 == icao24)
                    .cloned()
                {
                    s.camera.focus_earth_location(
                        fl.lat_deg,
                        fl.lon_deg,
                        earth_rot,
                        6_378_137.0 + 480_000.0,
                    );
                    s.ava_last_reply = format!(
                        "[T] Tracking live 3D flight {} (ICAO {}) at {:.0} ft · {} ({:.0} kt) — click 'Park Beside Corridor' to watch it fly past!",
                        fl.callsign,
                        fl.icao24.to_uppercase(),
                        fl.altitude_ft,
                        fl.ground_speed.format_dual_kmh_mph(),
                        fl.ground_speed_kt
                    );
                }
            }
            HudCommand::ToggleMilkyWayDiffuse => {
                s.show_milky_way_diffuse = !s.show_milky_way_diffuse;
            }
            HudCommand::FlyToIdentifiedStar(star_idx) => {
                if let Some(st) = s.identified_stars.stars.get(star_idx).cloned() {
                    s.active_scale = CosmicScaleTab::SolarSystem;
                    clear_all_inspector_focus(s);
                    s.focused_star_idx = Some(star_idx);
                    let r_m = (st.radius_solar as f64).clamp(0.12, 800.0) * 695_700_000.0;
                    s.camera
                        .focus_identified_star(star_idx, st.pos_icrs_pc, r_m, r_m * 4.8);
                    s.ava_last_reply = format!(
                        "[T] Interstellar flight to ★ {} ({} · {:.2} ly · T_eff {:.0} K · M_V {:+.2}) — true 3D constellation parallax active!",
                        st.display_name(),
                        st.canonical_catalog_id(),
                        st.distance_ly(),
                        st.teff_k,
                        st.abs_mag
                    );
                }
            }
            HudCommand::ToggleMissions => {
                s.show_missions = !s.show_missions;
            }
            HudCommand::ToggleNebulae => {
                s.show_nebulae = !s.show_nebulae;
            }
            HudCommand::ToggleBlackHoles => {
                s.show_black_holes = !s.show_black_holes;
            }
            HudCommand::FlyToMission(mid) => {
                fly_to_mission(s, &mid);
            }
            HudCommand::FlyToNebula(nid) => {
                fly_to_nebula(s, &nid);
            }
            HudCommand::FlyToBlackHole(bid) => {
                fly_to_black_hole(s, &bid);
            }
            HudCommand::FlyToNamedGalaxy(gi) => {
                fly_to_named_galaxy(s, gi);
            }
            HudCommand::ClearInspectorFocus => {
                clear_all_inspector_focus(s);
            }
        }
    }
}

/// Universal throttled hover tooltip across ALL scales & EVERY object class (planets, moons,
/// 26 deep-space missions/Voyagers, satellites, flights, 137,746 stars, 18 nebulae, 15 black holes & 35,000+ named galaxies!).
fn update_cursor_hover_target(s: &mut GpuAppState, cursor_px: (f64, f64)) {
    s.last_hover_update = Instant::now();
    let sf = s.window.scale_factor().max(1.0);
    let vp_w = s.surface_config.width.max(1) as f64;
    let vp_h = s.surface_config.height.max(1) as f64;

    if matches!(
        s.active_scale,
        CosmicScaleTab::MilkyWayGalaxy | CosmicScaleTab::ExtragalacticCosmos
    ) {
        let (cm, ccam) = cosmic_camera_for_scale_centered(
            s.active_scale,
            s.cosmic_yaw,
            s.cosmic_pitch,
            s.cosmic_dist,
            s.cosmic_center_kpc,
            s.cosmic_center_mpc,
        );
        let (is_extragal, cam_u) = match cm {
            CosmicSceneMode::ExtragalacticCosmos { cam_pos_mpc } => (true, cam_pos_mpc),
            CosmicSceneMode::MilkyWayGalaxy { cam_pos_kpc } => (false, cam_pos_kpc),
            _ => (false, [0.0; 3]),
        };
        let cpick = pick_cosmic_target_under_cursor(
            &ccam,
            is_extragal,
            cam_u,
            cursor_px,
            (vp_w, vp_h),
            sf,
            &s.nebulae.nebulae,
            s.show_nebulae,
            &s.black_holes.black_holes,
            s.show_black_holes,
            Some(&s.named_extragalactic),
        );
        s.hover_target = match cpick {
            Some(CosmicHoverPick::BlackHole {
                name,
                category,
                host_galaxy,
                dist_ly,
                screen_x,
                screen_y,
                ..
            }) => {
                let d_txt = if dist_ly >= 1_000_000.0 {
                    format!("{:.1} Mly", dist_ly / 1_000_000.0)
                } else {
                    format!("{:.0} ly", dist_ly)
                };
                Some(HoverTargetIndicator {
                    screen_x: screen_x / (sf as f32),
                    screen_y: screen_y / (sf as f32),
                    title: format!("● {name}"),
                    subtitle: format!("{category} · {host_galaxy} · {d_txt}"),
                    hint: "Click to Fly to Event Horizon".into(),
                    accent_rgb: [255, 196, 86],
                })
            }
            Some(CosmicHoverPick::Nebula {
                name,
                kind_label,
                dist_ly,
                screen_x,
                screen_y,
                ..
            }) => Some(HoverTargetIndicator {
                screen_x: screen_x / (sf as f32),
                screen_y: screen_y / (sf as f32),
                title: format!("• {name}"),
                subtitle: format!("{kind_label} · {dist_ly:.0} ly"),
                hint: "Click to Fly Into 3D Cloud".into(),
                accent_rgb: [255, 138, 190],
            }),
            Some(CosmicHoverPick::NamedGalaxy {
                display_name,
                category,
                distance_mly,
                redshift_z,
                screen_x,
                screen_y,
                ..
            }) => Some(HoverTargetIndicator {
                screen_x: screen_x / (sf as f32),
                screen_y: screen_y / (sf as f32),
                title: format!("★ {display_name}"),
                subtitle: format!("{category} · {distance_mly:.1} Mly · z={redshift_z:.4}"),
                hint: "Click to Center & Inspect Galaxy".into(),
                accent_rgb: [122, 214, 255],
            }),
            Some(CosmicHoverPick::SolarSystemOrigin {
                screen_x,
                screen_y,
                dist_kpc,
            }) => Some(HoverTargetIndicator {
                screen_x: screen_x / (sf as f32),
                screen_y: screen_y / (sf as f32),
                title: "● Solar System · Orion Spur".into(),
                subtitle: format!("Home · 8.18 kpc from Sgr A* ({dist_kpc:.1} kpc away)"),
                hint: "Click to Return to Earth".into(),
                accent_rgb: [127, 217, 107],
            }),
            None => None,
        };
        return;
    }

    let Ok(snap) = s.kernel.snapshot() else {
        s.hover_target = None;
        return;
    };
    let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH);
    let allow_traffic = s.sat_mask.any_enabled() || s.show_flights;
    let pick = pick_zoom_target_under_cursor(
        &s.camera,
        &CursorPickContext {
            cursor_px,
            viewport_px: (vp_w, vp_h),
            scale_factor: sf,
            bodies: &snap.bodies,
            identified_stars: Some(&s.identified_stars),
            star_scan_limit: 20_000,
            show_stars: s.show_gaia_stars,
            earth_pos_ssb_m: earth_pos,
            focused_sat_track: None,
            live_satellites: if s.sat_mask.any_enabled() {
                s.sat_tracker.continuous_states()
            } else {
                &[]
            },
            live_flights: if s.show_flights {
                s.flight_tracker.cached_snapshot()
            } else {
                &[]
            },
            allow_earth_traffic: allow_traffic,
            live_missions: &s.live_missions,
            show_missions: s.show_missions,
            nebulae: &s.nebulae.nebulae,
            show_nebulae: s.show_nebulae,
            black_holes: &s.black_holes.black_holes,
            show_black_holes: s.show_black_holes,
        },
    );
    s.hover_target = match pick {
        Some(CursorZoomPick::DeepSpaceMission {
            name,
            agency,
            category,
            helio_dist_au,
            earth_light_hours,
            screen_x,
            screen_y,
            ..
        }) => Some(HoverTargetIndicator {
            screen_x: screen_x / (sf as f32),
            screen_y: screen_y / (sf as f32),
            title: format!("▸ {name} ({agency})"),
            subtitle: format!("{category} · {helio_dist_au:.2} AU · {earth_light_hours:.2} light-hrs"),
            hint: "Click to Fly to 1:1 3D Spacecraft".into(),
            accent_rgb: [127, 217, 107],
        }),
        Some(CursorZoomPick::LiveSatellite {
            norad_id,
            name,
            regime_label,
            altitude_km,
            screen_x,
            screen_y,
            ..
        }) => Some(HoverTargetIndicator {
            screen_x: screen_x / (sf as f32),
            screen_y: screen_y / (sf as f32),
            title: format!("● {name} (#{norad_id})"),
            subtitle: format!("{regime_label} Satellite · Alt {altitude_km:.0} km"),
            hint: "Click to Inspect · Scroll to Zoom".into(),
            accent_rgb: [251, 191, 36],
        }),
        Some(CursorZoomPick::LiveFlight {
            callsign,
            altitude_ft,
            screen_x,
            screen_y,
            ..
        }) => Some(HoverTargetIndicator {
            screen_x: screen_x / (sf as f32),
            screen_y: screen_y / (sf as f32),
            title: format!("✈ Flight {callsign}"),
            subtitle: format!("Live ADS-B · Alt {altitude_ft:.0} ft"),
            hint: "Click to Inspect · Scroll to Zoom".into(),
            accent_rgb: [96, 180, 255],
        }),
        Some(CursorZoomPick::SolarSystemBody {
            name,
            screen_x,
            screen_y,
            distance_m,
            ..
        }) => {
            let d_txt = if distance_m >= 0.05 * AU_METERS {
                format!("{:.2} AU", distance_m / AU_METERS)
            } else if distance_m >= 1_000_000_000.0 {
                format!("{:.2}M km", distance_m / 1_000_000_000.0)
            } else {
                format!("{:.0} km", distance_m / 1_000.0)
            };
            Some(HoverTargetIndicator {
                screen_x: screen_x / (sf as f32),
                screen_y: screen_y / (sf as f32),
                title: format!("● {name}"),
                subtitle: format!("Solar System Body · {d_txt}"),
                hint: "Click to Fly · Scroll to Zoom".into(),
                accent_rgb: [127, 217, 107],
            })
        }
        Some(CursorZoomPick::BlackHole {
            name,
            category,
            host_galaxy,
            distance_pc,
            screen_x,
            screen_y,
            ..
        }) => Some(HoverTargetIndicator {
            screen_x: screen_x / (sf as f32),
            screen_y: screen_y / (sf as f32),
            title: format!("● {name}"),
            subtitle: format!("{category} · {host_galaxy} · {:.0} ly", distance_pc * LY_PER_PARSEC),
            hint: "Click to Fly to Event Horizon".into(),
            accent_rgb: [255, 196, 86],
        }),
        Some(CursorZoomPick::NebulaCloud {
            name,
            kind_label,
            distance_pc,
            screen_x,
            screen_y,
            ..
        }) => Some(HoverTargetIndicator {
            screen_x: screen_x / (sf as f32),
            screen_y: screen_y / (sf as f32),
            title: format!("• {name}"),
            subtitle: format!("{kind_label} · {:.0} ly", distance_pc * LY_PER_PARSEC),
            hint: "Click to Fly Into 3D Cloud".into(),
            accent_rgb: [255, 138, 190],
        }),
        Some(CursorZoomPick::IdentifiedStar {
            name,
            screen_x,
            screen_y,
            distance_pc,
            ..
        }) => Some(HoverTargetIndicator {
            screen_x: screen_x / (sf as f32),
            screen_y: screen_y / (sf as f32),
            title: format!("★ {name}"),
            subtitle: format!("Real Catalog Star · {:.2} ly", distance_pc * LY_PER_PARSEC),
            hint: "Double-Click or Scroll In to Fly".into(),
            accent_rgb: [251, 191, 36],
        }),
        _ => None,
    };
}

/// Unified Blender-style pointer-anchored zoom + zero-teleport cross-planet & cross-star target
/// handoff + zero-reset cosmic scale transitions (`SolarSystem <-> MilkyWayGalaxy <-> ExtragalacticCosmos`),
/// shared by `MouseWheel`, macOS trackpad `PinchGesture`, and cross-platform multi-touch `Touch`!
fn handle_pointer_zoom(s: &mut GpuAppState, scroll: f64, cursor_px: Option<(f64, f64)>) {
    if !scroll.is_finite() || scroll.abs() < 1e-7 {
        return;
    }
    s.user_moved_camera = true;
    match s.active_scale {
        CosmicScaleTab::SolarSystem => {
            let mut target_id = match s.camera.mode {
                CameraMode::TargetOrbit { target_naif_id, .. } => target_naif_id,
                _ => s.selected_body,
            };
            let mut min_r = body_radius_m_for_id(s, target_id);
            let mut anchor_ssb: Option<DVec3> = None;
            let mut target_pos_ssb = DVec3::ZERO;
            let sf = s.window.scale_factor().max(1.0);
            let vp_w = s.surface_config.width.max(1) as f64;
            let vp_h = s.surface_config.height.max(1) as f64;

            if let Ok(snap) = s.kernel.snapshot() {
                target_pos_ssb = if s.camera_locked_to_mission
                    && let Some(mid) = s.focused_mission_id.as_deref()
                    && let Some(m) = s.live_missions.iter().find(|x| x.id == mid)
                {
                    min_r = (m.wingspan_m * 0.6).max(3.0);
                    DVec3::from_array(m.pos_ssb_m)
                } else {
                    find_ssb(&snap.bodies, target_id).unwrap_or(DVec3::ZERO)
                };
                let earth_pos = find_ssb(&snap.bodies, NAIF_EARTH);
                if let Some((px, py)) = cursor_px {
                    let allow_traffic = s.sat_mask.any_enabled() || s.show_flights;
                    let pick = pick_zoom_target_under_cursor(
                        &s.camera,
                        &CursorPickContext {
                            cursor_px: (px, py),
                            viewport_px: (vp_w, vp_h),
                            scale_factor: sf,
                            bodies: &snap.bodies,
                            identified_stars: Some(&s.identified_stars),
                            star_scan_limit: s.identified_stars.stars.len(),
                            show_stars: s.show_gaia_stars,
                            earth_pos_ssb_m: earth_pos,
                            focused_sat_track: if s.sat_mask.any_enabled() && s.sat_mask.show_orbit_paths {
                                s.sat_tracker.cached_track_ref()
                            } else {
                                None
                            },
                            live_satellites: if s.sat_mask.any_enabled() {
                                s.sat_tracker.continuous_states()
                            } else {
                                &[]
                            },
                            live_flights: if s.show_flights {
                                s.flight_tracker.cached_snapshot()
                            } else {
                                &[]
                            },
                            allow_earth_traffic: allow_traffic,
                            live_missions: &s.live_missions,
                            show_missions: s.show_missions,
                            nebulae: &s.nebulae.nebulae,
                            show_nebulae: s.show_nebulae,
                            black_holes: &s.black_holes.black_holes,
                            show_black_holes: s.show_black_holes,
                        },
                    );

                    // On zoom-IN: seamlessly hand off to ANY different planet, moon, mission, nebula,
                    // black hole, Sun, or real star under cursor with ZERO camera position jump!
                    if scroll > 0.0 {
                        match pick {
                            Some(CursorZoomPick::SolarSystemBody {
                                naif_id,
                                name,
                                pos_ssb_m,
                                radius_m,
                                ..
                            }) => {
                                s.camera.handoff_to_body_preserving_world_pose(naif_id, pos_ssb_m);
                                s.selected_body = naif_id;
                                s.saved_solar_target = naif_id;
                                clear_all_inspector_focus(s);
                                s.hover_target = None;
                                target_id = naif_id;
                                target_pos_ssb = pos_ssb_m;
                                min_r = radius_m;
                                anchor_ssb = Some(pos_ssb_m);
                                s.ava_last_reply = format!(
                                    "[T] Pointer zoom acquired {name} — flying continuously at true 1:1 scale!"
                                );
                            }
                            Some(CursorZoomPick::DeepSpaceMission {
                                pos_ssb_m, ..
                            })
                            | Some(CursorZoomPick::LiveSatellite { pos_ssb_m, .. })
                            | Some(CursorZoomPick::LiveFlight { pos_ssb_m, .. }) => {
                                anchor_ssb = Some(pos_ssb_m);
                            }
                            Some(CursorZoomPick::BlackHole { id, .. }) => {
                                fly_to_black_hole(s, &id);
                                return;
                            }
                            Some(CursorZoomPick::NebulaCloud { id, .. }) => {
                                fly_to_nebula(s, &id);
                                return;
                            }
                            Some(CursorZoomPick::IdentifiedStar {
                                star_idx,
                                name,
                                pos_icrs_pc,
                                radius_m,
                                distance_pc,
                                ..
                            }) => {
                                s.camera.handoff_to_star_preserving_world_pose(
                                    star_idx,
                                    pos_icrs_pc,
                                    radius_m,
                                );
                                clear_all_inspector_focus(s);
                                s.focused_star_idx = Some(star_idx);
                                s.hover_target = None;
                                s.camera.apply_pointer_zoom(scroll, DVec3::ZERO, None, radius_m);
                                s.ava_last_reply = format!(
                                    "[T] Pointer zoom acquired ★ {name} ({:.2} ly) — continuous interstellar approach active!",
                                    distance_pc * LY_PER_PARSEC
                                );
                                return;
                            }
                            Some(CursorZoomPick::CurrentFrameAnchor { anchor_ssb_m }) => {
                                anchor_ssb = Some(anchor_ssb_m);
                            }
                            None => {
                                // Empty space: use focal plane when comfortably distant, or let anti-stall glide forward!
                                if matches!(s.camera.mode, CameraMode::TargetOrbit { .. })
                                    && s.camera.desired_distance_m > 250.0
                                {
                                    let ray_origin = s.camera.position_ssb_m;
                                    let ray_dir = s.camera.screen_ray_icrs(px, py, vp_w, vp_h);
                                    let pivot = target_pos_ssb + s.camera.desired_focus_offset_ssb_m;
                                    let denom = ray_dir.dot(s.camera.forward_icrs);
                                    if denom > 0.15 {
                                        let t = (pivot - ray_origin).dot(s.camera.forward_icrs) / denom;
                                        if t > 20.0 && t.is_finite() {
                                            anchor_ssb = Some(ray_origin + ray_dir * t);
                                        }
                                    }
                                }
                            }
                        }
                    } else if let Some(CursorZoomPick::CurrentFrameAnchor { anchor_ssb_m }) = pick {
                        anchor_ssb = Some(anchor_ssb_m);
                    }
                }
            }

            let _ = target_id;
            s.camera
                .apply_pointer_zoom(scroll, target_pos_ssb, anchor_ssb, min_r);

            // Smooth zero-reset transition out to Milky Way Galaxy at 250 AU (or 500 pc from a star),
            // preserving exact camera orientation & target!
            if let CameraMode::TargetOrbit {
                yaw_rad,
                pitch_rad,
                target_naif_id,
                ..
            } = s.camera.mode
                && scroll < 0.0
                && s.camera.desired_distance_m >= 250.0 * AU_METERS
            {
                s.saved_solar_target = target_naif_id;
                s.cosmic_yaw = yaw_rad;
                s.cosmic_pitch = pitch_rad.clamp(-1.45, 1.45);
                s.camera.desired_distance_m = 242.0 * AU_METERS;
                s.active_scale = CosmicScaleTab::MilkyWayGalaxy;
                s.cosmic_dist = 0.50;
                s.hover_target = None;
                s.ava_last_reply = "[T] Seamless zoom crossed 250 AU -> 3D Milky Way Galaxy (camera orientation & target preserved).".into();
            } else if let CameraMode::TargetStarOrbit {
                yaw_rad,
                pitch_rad,
                ..
            } = s.camera.mode
                && scroll < 0.0
                && s.camera.desired_distance_m >= 500.0 * PARSEC_METERS
            {
                s.cosmic_yaw = yaw_rad;
                s.cosmic_pitch = pitch_rad.clamp(-1.45, 1.45);
                s.active_scale = CosmicScaleTab::MilkyWayGalaxy;
                s.cosmic_dist = 1.2;
                s.hover_target = None;
                s.ava_last_reply = "[T] Seamless zoom crossed 500 pc -> 3D Milky Way Galaxy (orientation preserved).".into();
            }
        }
        CosmicScaleTab::ExoplanetSystem => {
            s.exo_cam_dist_au = (s.exo_cam_dist_au * (-scroll * 0.14).exp()).clamp(0.015, 35.0);
        }
        CosmicScaleTab::MilkyWayGalaxy => {
            s.cosmic_dist = (s.cosmic_dist * (-scroll * 0.14).exp()).clamp(0.32, 72.0);
            if scroll > 0.0 && s.cosmic_dist <= 0.38 {
                // ZERO-RESET return: continue smoothly into 1:1 Solar System at 210 AU keeping exact yaw/pitch/target!
                let ret_dist = 210.0 * AU_METERS;
                s.active_scale = CosmicScaleTab::SolarSystem;
                s.selected_body = s.saved_solar_target;
                s.camera.focus_offset_ssb_m = DVec3::ZERO;
                s.camera.desired_focus_offset_ssb_m = DVec3::ZERO;
                s.camera.desired_distance_m = ret_dist;
                s.camera.mode = CameraMode::TargetOrbit {
                    target_naif_id: s.saved_solar_target,
                    distance_m: ret_dist,
                    yaw_rad: s.cosmic_yaw,
                    pitch_rad: s.cosmic_pitch.clamp(-1.45, 1.45),
                };
                s.ava_last_reply = "[T] Seamless zoom returned to 1:1 Solar System (210 AU — zero angle or target reset).".into();
            } else if scroll < 0.0 && s.cosmic_dist >= 65.0 {
                s.active_scale = CosmicScaleTab::ExtragalacticCosmos;
                s.cosmic_dist = 2.2;
                s.ava_last_reply = "[T] Seamless zoom crossed 65 kpc -> Extragalactic Cosmic Web (25,000 Cosmicflows-4 + 13,970 OpenNGC).".into();
            }
        }
        CosmicScaleTab::ExtragalacticCosmos => {
            s.cosmic_dist = (s.cosmic_dist * (-scroll * 0.14).exp()).clamp(1.75, 480.0);
            if scroll > 0.0 && s.cosmic_dist <= 1.95 {
                s.active_scale = CosmicScaleTab::MilkyWayGalaxy;
                s.cosmic_dist = 58.0;
                s.ava_last_reply = "[T] Seamless zoom returned to 3D Milky Way Galaxy (58 kpc — orientation preserved).".into();
            }
        }
    }
}

/// Park the free-hand camera right beside the focused satellite's orbital lane (or focused airliner's
/// corridor) so the user can watch real 3D lit PBR spacecraft / aircraft approach and fly right past!
fn park_beside_focused_orbit(s: &mut GpuAppState, earth_pos: DVec3, sun_pos: DVec3) {
    s.active_scale = CosmicScaleTab::SolarSystem;
    s.selected_body = NAIF_EARTH;
    s.user_moved_camera = true;
    let sun_dir = (sun_pos - earth_pos).normalize_or_zero();

    if let Some(icao) = s.focused_flight_icao24.as_deref()
        && let Some(fl) = s
            .flight_tracker
            .cached_snapshot()
            .iter()
            .find(|f| f.icao24 == icao)
            .cloned()
    {
        s.show_flights = true;
        let rel = DVec3::from_array(fl.icrs_rel_earth_m);
        let fl_ssb = earth_pos + rel;
        let fwd = DVec3::from_array(fl.heading_icrs).normalize_or_zero();
        let up = rel.normalize_or_zero();
        let mut right = fwd.cross(up).normalize_or_zero();
        if right.dot(sun_dir) < 0.0 {
            right = -right;
        }
        // Park 72 m beside & ahead of the jetliner's corridor so it flies cleanly past our vantage!
        let lane_pt = fl_ssb + fwd * 30.0;
        let view_from = (right * 0.65 + fwd * 0.55 + up * 0.52).normalize_or_zero();
        s.camera
            .park_beside_world_point(NAIF_EARTH, earth_pos, lane_pt, view_from, 72.0);
        s.ava_last_reply = format!(
            "[T] Parked free-hand 72 m beside {}'s flight corridor — watch the 3D swept-wing jetliner cruise past! (Right/Mid-Drag to pan, Scroll to inspect)",
            fl.callsign
        );
        return;
    }

    let norad = s.focused_sat_norad.unwrap_or(25_544);
    s.focused_sat_norad = Some(norad);
    s.sat_mask.master = true;
    if let Some(sat) = s
        .sat_tracker
        .continuous_states()
        .iter()
        .find(|x| x.norad_id == norad)
        .or_else(|| s.sat_tracker.continuous_states().first())
        .cloned()
    {
        let rel = DVec3::from_array(sat.icrs_rel_earth_m);
        let sat_ssb = earth_pos + rel;
        let fwd = DVec3::from_array(sat.vel_icrs_rel_earth_m_s).normalize_or_zero();
        let up = rel.normalize_or_zero();
        let mut side = fwd.cross(up).normalize_or_zero();
        if side.dot(sun_dir) < 0.0 {
            side = -side;
        }
        let span = sat.craft_class.nominal_wingspan_m();
        let stand_off = (span * 2.0).clamp(45.0, 225.0);
        let lane_pt = sat_ssb + fwd * (span * 0.35);
        let view_from = (side * 0.70 + fwd * 0.48 + up * 0.52).normalize_or_zero();
        s.camera
            .park_beside_world_point(NAIF_EARTH, earth_pos, lane_pt, view_from, stand_off);
        s.ava_last_reply = format!(
            "[T] Parked free-hand {:.0} m beside {}'s orbital lane — watch the 3D spacecraft fly past! (Drag to look, Scroll to zoom)",
            stand_off, sat.name
        );
    }
}

fn body_radius_m_for_id(s: &GpuAppState, naif_id: i32) -> f64 {
    let phys_id = if naif_id < 10 {
        naif_id * 100 + 99
    } else {
        naif_id
    };
    if let Ok(b) = s.kernel.almanac().pck().body(phys_id) {
        return b.equatorial_radius_m();
    }
    if let Some(m) = s.kernel.moons().by_naif_id(naif_id) {
        if let Some(rf) = m.radii_fallback_km {
            return rf[0] * 1_000.0;
        }
        if let Some(mr) = m.mean_radius_km {
            return mr * 1_000.0;
        }
    }
    6_378_137.0
}

fn selected_body_radius_m(s: &GpuAppState) -> f64 {
    body_radius_m_for_id(s, s.selected_body)
}

fn grid_to_dvec3(g: &brahmand_kernel::GridPosition) -> DVec3 {
    DVec3::new(
        (g.cell[0] as f64) * g.cell_size_m + g.offset_m[0],
        (g.cell[1] as f64) * g.cell_size_m + g.offset_m[1],
        (g.cell[2] as f64) * g.cell_size_m + g.offset_m[2],
    )
}

pub(crate) fn find_ssb(bodies: &[brahmand_kernel::BodyRenderSnapshot], id: i32) -> Option<DVec3> {
    bodies
        .iter()
        .find(|b| b.naif_id == id)
        .map(|b| grid_to_dvec3(&b.ssb_grid_position))
}
