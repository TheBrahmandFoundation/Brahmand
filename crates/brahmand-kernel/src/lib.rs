#![forbid(unsafe_code)]

//! Brahmand Headless Pure-Rust Omniverse Simulation Kernel (`brahmand-kernel`).
//!
//! Zero GPU / zero Bevy / zero platform dependencies: powers Bevy (`wgpu` Metal/Vulkan/DX12),
//! visionOS `CompositorServices`, Android XR / Meta Quest `OpenXR`, optical AR glasses, and
//! deterministic scientific CI suites from one unified real-physics source of truth.

pub mod coords;
pub mod efficiency;
pub mod live_flights;
pub mod live_satellites;
pub mod location;
pub mod onboarding;
pub mod quadtree;
pub mod telemetry;
pub mod tiles;
pub mod xr_platform;

pub use brahmand_ai::{
    AiPromptRequest, AiProvider, AiProviderError, AiProviderKind, AiProviderResponse,
    BrahmandAvaCompanion, ByokEndpointConfig, GroundedOmniverseBrief, InnvtOfficialBridgeSpec,
    LanguageTrack, MemKernel, MemKernelConfig, MemKernelError, MemoryWriteRequest,
    OfflineTelemetryProvider, OmniverseMemoryEngine, OmniverseTelemetryContext, PortableMemKernel,
    RecallHit, TrustRing, WriteReceipt, ZoneUsage,
};
pub use brahmand_data::{
    AdsbProviderKind, AsteroidOrbitRecord, BRAHMAND_BACKUP_ENVELOPE_AAD,
    BRAHMAND_CATALOG_SIG_CONTEXT, BlackHoleCatalog, BlackHoleRecord, BodyPhysicalConstants,
    Build209CatalogManifest, Build209CatalogVerification, CassiniRingSample,
    CompositeEd25519MlDsa87KeyPair, ConfirmedExoplanet, DataError, DeepCatalogManifest,
    DeepCatalogVerification, DeepSkyKind, DeepSpaceMissionCatalog, DeepSpaceMissionRecord,
    EarthPlace, ExoplanetFilterPreset, ExoplanetHostSystem, ExoplanetRecord,
    ExoplanetSystemCatalog, ExtragalacticObject, GaiaStarRecord, IdentifiedStarCatalog,
    IdentifiedStarRecord, LY_PER_PARSEC, LiveAircraftRecord, LiveDeepSpaceMissionState,
    M2M5CatalogManifest, M2M5VerificationReport, MEGAPARSEC_METERS, MissionMeshKind,
    MissionOrbitFrame, MlDsa87KeyPair, MlKem1024KeyPair, NamedExtragalacticCatalog,
    NamedExtragalacticRecord, NebulaCatalog, NebulaKind, NebulaRecord, NeoCloseApproachRecord,
    NoaaSolarRegionRecord, OfficialDatasetManifest, OpenNgcObject, PARSEC_METERS,
    PC_PER_YR_TO_KM_S, PckDatabase, PlanetaryMoonCatalog, PlanetaryMoonRecord, PqcError,
    RealismLeapVerification, SatelliteOmmRecord, SbdbAsteroidRecord, SgrAStarOrbit,
    SolarActiveRegionSnapshot, SurfaceGravityProfile, TessToiCandidate, TransitLightcurvePoint,
    VerificationReport, blackbody_rgb_from_bp_rp, blackbody_rgb_from_teff,
    default_m1_dataset_manifest, exoplanet_kepler_state_at_jd, exoplanet_semi_major_axis_au,
    exoplanet_vis_viva_speed_m_s, gaia_star_icrs_position_m, generate_composite_keypair,
    generate_ml_dsa_87_keypair, generate_ml_kem_1024_keypair, keygen_composite_from_seed64,
    keygen_ml_dsa_87_from_seed, keygen_ml_kem_1024_from_seed, latest_solar_disk_regions,
    load_cosmicflows_csv, load_gaia_dr3_csv, load_hyg_identified_csv,
    load_jpl_deep_space_missions_json, load_jpl_planetary_moons_json, load_jpl_sbdb_json,
    load_nasa_exoplanets_full, load_natural_earth_coastlines, load_natural_earth_places,
    load_openngc_csv, load_real_black_holes_json, load_real_nebulae_dust_json,
    load_real_transit_lightcurve_csv, load_tess_toi_catalog, open_brahmand_backup_envelope,
    open_hybrid_envelope, parse_celestrak_omm_json, parse_exoplanet_tap_json, parse_jpl_cad_json,
    parse_jpl_sbdb_json, parse_noaa_solar_regions_json, parse_opensky_states_json,
    parse_readsb_adsb_json, pc_to_m, propagate_deep_space_mission_ssb, read_cached_feed_file,
    sample_deep_space_mission_orbit_ssb, sbdb_asteroid_heliocentric_icrs_au,
    seal_brahmand_backup_envelope, seal_hybrid_envelope, sha512_bytes,
    sign_catalog_manifest_composite, sign_composite, sign_ml_dsa_87,
    snodgrass_ulrich_omega_deg_per_day, teff_from_bv, universal_kepler_propagate,
    verify_build209_catalogs_manifest, verify_catalog_manifest_composite, verify_composite,
    verify_deep_catalogs_manifest, verify_ed25519_strict, verify_m2_m5_catalogs_manifest,
    verify_ml_dsa_87, verify_realism_leap_manifest, verify_textures_and_feeds_manifest,
};
pub use brahmand_ephemeris::{
    AberrationMode, BodyStateMeters, Duration, EARTH_SIDEREAL_OMEGA_RAD_S, EphemerisAlmanac,
    EphemerisError, Epoch, J2000_JD, JULIAN_YEAR_DAYS, LiveSkySnapshot, MODERN_DELTA_UT1_S,
    NAIF_CHARON, NAIF_EARTH, NAIF_EARTH_BARYCENTER, NAIF_JUPITER_BARYCENTER, NAIF_MARS_BARYCENTER,
    NAIF_MERCURY_BARYCENTER, NAIF_MOON, NAIF_NEPTUNE_BARYCENTER, NAIF_PLUTO_BARYCENTER,
    NAIF_SATURN_BARYCENTER, NAIF_SSB, NAIF_SUN, NAIF_TITAN, NAIF_TRITON, NAIF_URANUS_BARYCENTER,
    NAIF_VENUS_BARYCENTER, ObserverLocation, PLUTO_CHARON_MASS_RATIO, PrecessionNutationState,
    SolarEclipseKind, SolarEclipseSnapshot, SubSolarPoint, TimeScale, TopocentricSkyObject,
    TwilightPhase, apparent_visual_magnitude, bennett_refraction_deg, compute_live_sky,
    compute_precession_nutation, deep_time_secular_planet_icrs_m, delta_t_seconds,
    earth_icrf_to_itrf_matrix, earth_icrf_to_itrf_matrix_with_delta_t, earth_rotation_angle_rad,
    ecef_to_geodetic_deg, epoch_to_jd_ut1, evaluate_moon_relative_icrs_m, gmst_iau2006_rad,
    is_planetary_moon,
    local_sidereal_time_hours, moon_parent_barycenter_id, moon_parent_name,
    propagate_gaia_star_icrs_at_year, sample_moon_orbit_points_icrs_m, sub_solar_point_deg,
    synchronous_moon_icrf_to_body_fixed,
};
pub use brahmand_physics::{
    BlsConfig, BlsDetectionResult, C_M_S, CantileverFemConfig, CantileverFemSolution,
    CloseApproachPrediction, CosmologicalDistances, DANDI_1930_MARCH_ROUTE,
    EXTRAGALACTIC_LANDMARKS, EngineeringMaterial, ExoplanetTransitModel, ExtragalacticLandmark,
    ForceConfig, HabitableZoneAu, HistoricalWaypoint, Ias15Config, Ias15Integrator, Ias15StepStats,
    KILOPARSEC_METERS, LUNAR_DISTANCE_M, MILKY_WAY_SPIRAL_ARMS, NBodyBody, NIST_MATERIALS,
    Ogc3dTileNode, OsculatingElements, PLANCK2018_H0_KM_S_MPC, PLANCK2018_OMEGA_L,
    PLANCK2018_OMEGA_M, PhysicsError, PolicyImpactReport, PolicyImpactScenario,
    SOLAR_TO_EARTH_RADIUS, SUN_GALACTIC_Z0_KPC, SUN_GALACTOCENTRIC_R0_KPC, Sgp4Elements,
    Sgp4Propagation, Sgp4Propagator, SpiralArmSpec, StellarOccultationGeometry, SystemInvariants,
    WhFastIntegrator, compute_accelerations, compute_exoplanet_transit, compute_habitable_zone_au,
    compute_invariants, dandi_route_geodesic_km, elements_to_icrs_state, evaluate_milky_way_density,
    evaluate_stellar_occultation, galactic_vec_to_icrs, geodesic_distance_km, gregorian_to_jd,
    gstime_iau82, heliocentric_to_galactocentric_kpc, icrs_deg_to_galactic_deg,
    keplerian_radial_velocity_m_s, known_galactic_landmark_distance_kpc,
    milky_way_circular_velocity_km_s, ogc_tile_needs_refinement, parse_omm_epoch_to_jd,
    planck2018_distances, planck2018_universe_age_gyr, predict_neo_close_approach,
    run_bls_periodogram, run_lomb_scargle_peak, rv_minimum_mass_earth, s2_cell_id_from_lat_lon,
    simulate_policy_impact, solve_cantilever_beam_fem,
};
pub use live_flights::{
    ALLOWED_FLIGHT_URL_PREFIXES, FlightError, FlightTransport, LiveFlightState, LiveFlightTracker,
    OfflineFlightTransport, StrictAllowlistFlightCurlTransport, WGS84_MEAN_RADIUS_M,
    geodetic_heading_unit_ecef, geodetic_to_wgs84_ecef_m, is_allowed_flight_url,
    propagate_geodesic_dead_reckoning,
};
pub use live_satellites::{
    ALLOWED_CELESTRAK_URL_PREFIX, BRAHMAND_LIVE_USER_AGENT, CELESTRAK_MIN_CACHE_TTL_SECS,
    CraftClass, LiveSatelliteState, LiveSatelliteTracker, OrbitRegime, SatelliteCatalogEntry,
    SatelliteCategory, SatelliteFilter, SatelliteOrbitTrack, SatelliteVisibilityMask,
    classify_craft_class, classify_orbit_regime, classify_satellite, is_allowed_celestrak_url,
};
pub use coords::{
    COSMIC_CELL_M, CameraRelativeSubmission, CoordinateLevel, DepthFrustumPass, GridPosition,
    LocalEnuAnchor, SSB_CELL_M,
};
pub use efficiency::{
    CelestialCatalogKind, FrameTimeGovernor, FrustumPlanes, OctreeItem, PerformanceTier,
    SpatialOctree, TierBudget,
};
pub use location::{
    CURATED_WORLD_OBSERVER_PRESETS, LiveObserverLocation, LocationProvider, LocationSource,
    SystemLocationProvider, WorldObserverPreset, clear_manual_override, detect_os_iana_timezone,
    load_persisted_manual_override, manual_override_config_path, parse_platform_location_json,
    resolve_from_iana_timezone, save_manual_override,
};
pub use onboarding::{
    BRAHMAND_APP_VERSION, BRAHMAND_BACKUP_CIPHER_SUITE, BRAHMAND_BACKUP_SIG_CONTEXT,
    BackupDestinationKind, BackupError, BrahmandUserPreferences, CURRENT_WHATS_NEW,
    FIRST_RUN_HIGHLIGHTS, FirstRunStep, LocalPqcBackupIdentity, ObservationLogEntry,
    OnboardingHighlight, SavedSkyLocation, SignedPqcBackupBundle, StartupGateState,
    TERMS_PRIVACY_ATTRIBUTION_SUMMARY, TimeBookmark, WhatsNewRelease, brahmand_config_dir,
    brahmand_preferences_path, create_pqc_encrypted_backup, load_or_create_local_backup_identity,
    load_user_preferences, load_user_preferences_from, save_user_preferences,
    save_user_preferences_to, verify_and_restore_pqc_backup, write_encrypted_backup_to_destination,
};
pub use quadtree::{
    PatchSubmission, SphericalQuadtreeSelector, TileKey, TileLayerKind,
    decode_terrarium_elevation_m, encode_terrarium_rgb, lat_lon_to_unit_bf,
    tile_geographic_bounds_deg, tile_url_for_key, web_mercator_interp_lat_deg,
};
pub use telemetry::{
    BodyMotionTelemetry, CosmicMotionTelemetry, KM_S_TO_KM_H, KM_S_TO_MPH, M_S_TO_KM_H,
    M_S_TO_MPH, SpeedTelemetry, SpinSense, compute_body_motion_telemetry, cosmic_motion_telemetry,
    format_commas_f64_1, format_commas_i64,
};
pub use tiles::{
    ALLOWED_TILE_URL_PREFIXES, CallbackTileTransport, OfflineFixtureTransport, ResolvedTile,
    StrictAllowlistCurlTransport, TileCacheManager, TileCacheStats, TileError, TileTransport,
    is_allowed_tile_url,
};
pub use xr_platform::{
    PlatformCapabilityProfile, PlatformTarget, StereoEyeRig, XrEyeFov, build_default_stereo_rig,
    stereo_reverse_z_projection_col_major, xr_geospatial_anchor_enu,
};

use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

/// Exact IAU 2012 definition of the Astronomical Unit in meters (`149,597,870,700 m`).
pub const AU_METERS: f64 = 149_597_870_700.0;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("ephemeris error: {0}")]
    Ephemeris(#[from] EphemerisError),

    #[error("physics error: {0}")]
    Physics(#[from] PhysicsError),

    #[error("data error: {0}")]
    Data(#[from] DataError),
}

/// Active simulation execution mode in Brahmand Milestone 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimulationMode {
    /// Authoritative NASA/JPL DE440/DE441 Chebyshev playback (`anise`).
    AuthoritativeEphemeris { aberration: AberrationMode },
    /// Live mutual N-body + Einstein–Infeld–Hoffmann `1PN` General Relativity + `J2/J4` (`IAS15`).
    LiveNBodyIas15 { force_config: ForceConfig },
    /// Live symplectic long-horizon evolution in Jacobi coordinates (`WHFast`).
    LiveNBodyWhFast { force_config: ForceConfig },
}

/// Immutable per-body render snapshot passed across the Kernel -> Renderer boundary (`Option A+`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyRenderSnapshot {
    pub naif_id: i32,
    pub name: String,
    pub ssb_grid_position: GridPosition,
    pub velocity_m_s: [f64; 3],
    pub radii_m: [f64; 3],
    pub icrf_to_body_fixed: [[f64; 3]; 3],
}

/// Complete renderer-agnostic frame snapshot emitted by `OmniverseKernel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderFrameSnapshot {
    pub epoch_utc: String,
    pub julian_date_tdb: f64,
    pub mode: SimulationMode,
    pub bodies: Vec<BodyRenderSnapshot>,
    pub invariants: Option<SystemInvariants>,
}

/// Major Solar System bodies seeded into live N-body simulations directly from JPL `DE440` + `gm_de440.tpc`.
/// Earth (`399`) and Moon (`301`) are modeled separately so the real solar tidal quadrupole on the
/// Earth–Moon dipole and live lunar orbital dynamics are integrated explicitly!
pub const MAJOR_SOLAR_SYSTEM_BODIES: &[(i32, &str)] = &[
    (NAIF_SUN, "Sun"),
    (NAIF_MERCURY_BARYCENTER, "Mercury"),
    (NAIF_VENUS_BARYCENTER, "Venus"),
    (NAIF_EARTH, "Earth"),
    (NAIF_MOON, "Moon"),
    (NAIF_MARS_BARYCENTER, "Mars"),
    (NAIF_JUPITER_BARYCENTER, "Jupiter"),
    (NAIF_SATURN_BARYCENTER, "Saturn"),
    (NAIF_URANUS_BARYCENTER, "Uranus"),
    (NAIF_NEPTUNE_BARYCENTER, "Neptune"),
    (NAIF_PLUTO_BARYCENTER, "Pluto"),
];

/// Unified headless Omniverse Engine Kernel (Milestone 1 Real Solar System + 35 Planetary Moons).
pub struct OmniverseKernel {
    almanac: EphemerisAlmanac,
    moons: PlanetaryMoonCatalog,
    mode: SimulationMode,
    current_epoch: Epoch,
    live_bodies: Vec<NBodyBody>,
    ias15: Ias15Integrator,
    whfast: WhFastIntegrator,
    ava: BrahmandAvaCompanion,
}

impl OmniverseKernel {
    /// Boot the Omniverse Kernel strictly from SHA-256 verified NASA/JPL kernels on disk (zero mocks).
    pub fn open_verified(
        data_root: &Path,
        manifest: &OfficialDatasetManifest,
        initial_epoch: Epoch,
        language_track: LanguageTrack,
    ) -> Result<Self, KernelError> {
        let almanac = EphemerisAlmanac::load_verified(data_root, manifest)?;
        let moons_path = data_root.join("catalogs/jpl-planetary-moons.json");
        let moons = if moons_path.exists() {
            load_jpl_planetary_moons_json(&moons_path)?
        } else {
            PlanetaryMoonCatalog::default()
        };
        let live_bodies = Self::seed_nbody_from_almanac(&almanac, initial_epoch)?;
        let ias15 = Ias15Integrator::new(live_bodies.len(), 43_200.0, Ias15Config::default());
        let whfast = WhFastIntegrator::default();
        let ava = BrahmandAvaCompanion::new(language_track);

        Ok(Self {
            almanac,
            moons,
            mode: SimulationMode::AuthoritativeEphemeris {
                aberration: AberrationMode::Geometric,
            },
            current_epoch: initial_epoch,
            live_bodies,
            ias15,
            whfast,
            ava,
        })
    }

    /// Seed exact instantaneous `DE440` SSB positions, velocities, and `gm_de440.tpc` masses into N-body state.
    pub fn seed_nbody_from_almanac(
        almanac: &EphemerisAlmanac,
        epoch: Epoch,
    ) -> Result<Vec<NBodyBody>, KernelError> {
        let mut out = Vec::with_capacity(MAJOR_SOLAR_SYSTEM_BODIES.len());
        for &(naif_id, name) in MAJOR_SOLAR_SYSTEM_BODIES {
            let st = almanac.state_icrs_m(naif_id, NAIF_SSB, epoch, AberrationMode::Geometric)?;
            let gm_km3 = almanac
                .pck()
                .body(naif_id)
                .ok()
                .and_then(|b| b.gm_km3_s2)
                .ok_or(DataError::MissingBody { naif_id })?;
            let phys_id = if naif_id < 10 { naif_id * 100 + 99 } else { naif_id };
            let (eq_r, j2, j4) = almanac
                .pck()
                .body(phys_id)
                .map(|b| (b.equatorial_radius_m(), b.effective_j2(), b.j4.unwrap_or(0.0)))
                .unwrap_or((0.0, 0.0, 0.0));
            let pole_unit_icrs = almanac
                .icrf_to_body_fixed_matrix(phys_id, epoch)
                .map(|m| m[2])
                .unwrap_or([0.0, 0.0, 1.0]);

            out.push(NBodyBody {
                naif_id,
                name: name.to_string(),
                mu_m3_s2: gm_km3 * 1e9,
                pos_m: st.pos_m,
                vel_m_s: st.vel_m_s,
                eq_radius_m: eq_r,
                j2,
                j4,
                pole_unit_icrs,
            });
        }
        Ok(out)
    }

    pub fn almanac(&self) -> &EphemerisAlmanac {
        &self.almanac
    }

    pub fn moons(&self) -> &PlanetaryMoonCatalog {
        &self.moons
    }

    pub fn ava_mut(&mut self) -> &mut BrahmandAvaCompanion {
        &mut self.ava
    }

    pub fn mode(&self) -> SimulationMode {
        self.mode
    }

    pub fn current_epoch(&self) -> Epoch {
        self.current_epoch
    }

    /// Lock the authoritative ephemeris clock directly to an exact wall-clock UTC `Epoch`
    /// (zero accumulated `dt` drift in `1× Live` mode). If in live N-body mode, steps forward/back.
    pub fn set_epoch(&mut self, epoch: Epoch) -> Result<(), KernelError> {
        match self.mode {
            SimulationMode::AuthoritativeEphemeris { .. } => {
                self.current_epoch = epoch;
                Ok(())
            }
            _ => {
                let dt = (epoch - self.current_epoch).to_seconds();
                if dt.abs() > 1e-6 {
                    self.step_seconds(dt)?;
                }
                Ok(())
            }
        }
    }

    pub fn live_bodies(&self) -> &[NBodyBody] {
        &self.live_bodies
    }

    /// Fork cleanly from authoritative `DE440` ephemeris into live `IAS15 + EIH 1PN` N-body physics at `epoch`.
    pub fn switch_to_live_ias15(
        &mut self,
        epoch: Epoch,
        force_config: ForceConfig,
    ) -> Result<(), KernelError> {
        self.current_epoch = epoch;
        self.live_bodies = Self::seed_nbody_from_almanac(&self.almanac, epoch)?;
        self.ias15 = Ias15Integrator::new(
            self.live_bodies.len(),
            43_200.0,
            Ias15Config {
                force_config,
                ..Ias15Config::default()
            },
        );
        self.mode = SimulationMode::LiveNBodyIas15 { force_config };
        Ok(())
    }

    /// Advance the active simulation by `dt_seconds` (positive or negative).
    pub fn step_seconds(&mut self, dt_seconds: f64) -> Result<(), KernelError> {
        match self.mode {
            SimulationMode::AuthoritativeEphemeris { .. } => {
                self.current_epoch += Duration::from_seconds(dt_seconds);
            }
            SimulationMode::LiveNBodyIas15 { .. } => {
                self.ias15.integrate(&mut self.live_bodies, dt_seconds)?;
                self.current_epoch += Duration::from_seconds(dt_seconds);
            }
            SimulationMode::LiveNBodyWhFast { force_config } => {
                self.whfast.force_config = force_config;
                let sub_dt = 86_400.0_f64.min(dt_seconds.abs()).copysign(dt_seconds);
                let steps = (dt_seconds / sub_dt).round().max(1.0) as usize;
                self.whfast
                    .step_n(&mut self.live_bodies, dt_seconds / (steps as f64), steps)?;
                self.current_epoch += Duration::from_seconds(dt_seconds);
            }
        }
        Ok(())
    }

    /// Produce an immutable `RenderFrameSnapshot` for Bevy / `wgpu` / visionOS / OpenXR consumers.
    pub fn snapshot(&self) -> Result<RenderFrameSnapshot, KernelError> {
        let mut bodies = Vec::with_capacity(MAJOR_SOLAR_SYSTEM_BODIES.len() + self.moons.moons.len());
        type ParentBodyState = ([f64; 3], [f64; 3], [f64; 3]);
        let mut major_states: std::collections::HashMap<i32, ParentBodyState> =
            std::collections::HashMap::with_capacity(MAJOR_SOLAR_SYSTEM_BODIES.len());
        let jd_tdb = self.current_epoch.to_jde_tdb_days();

        let invariants = match self.mode {
            SimulationMode::AuthoritativeEphemeris { aberration } => {
                for &(naif_id, name) in MAJOR_SOLAR_SYSTEM_BODIES {
                    let st = self
                        .almanac
                        .state_icrs_m(naif_id, NAIF_SSB, self.current_epoch, aberration)?;
                    let phys_id = if naif_id < 10 { naif_id * 100 + 99 } else { naif_id };
                    let radii_m = self
                        .almanac
                        .pck()
                        .body(phys_id)
                        .map(|b| [b.radii_km[0] * 1e3, b.radii_km[1] * 1e3, b.radii_km[2] * 1e3])
                        .unwrap_or([0.0; 3]);
                    let rot = self
                        .almanac
                        .icrf_to_body_fixed_matrix(phys_id, self.current_epoch)
                        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                    major_states.insert(naif_id, (st.pos_m, st.vel_m_s, rot[2]));
                    bodies.push(BodyRenderSnapshot {
                        naif_id,
                        name: name.to_string(),
                        ssb_grid_position: GridPosition::ssb_meters(st.pos_m),
                        velocity_m_s: st.vel_m_s,
                        radii_m,
                        icrf_to_body_fixed: rot,
                    });
                }
                None
            }
            SimulationMode::LiveNBodyIas15 { force_config }
            | SimulationMode::LiveNBodyWhFast { force_config } => {
                for b in &self.live_bodies {
                    let phys_id = if b.naif_id < 10 {
                        b.naif_id * 100 + 99
                    } else {
                        b.naif_id
                    };
                    let radii_m = self
                        .almanac
                        .pck()
                        .body(phys_id)
                        .map(|p| [p.radii_km[0] * 1e3, p.radii_km[1] * 1e3, p.radii_km[2] * 1e3])
                        .unwrap_or([0.0; 3]);
                    let rot = self
                        .almanac
                        .icrf_to_body_fixed_matrix(phys_id, self.current_epoch)
                        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                    major_states.insert(b.naif_id, (b.pos_m, b.vel_m_s, rot[2]));
                    bodies.push(BodyRenderSnapshot {
                        naif_id: b.naif_id,
                        name: b.name.clone(),
                        ssb_grid_position: GridPosition::ssb_meters(b.pos_m),
                        velocity_m_s: b.vel_m_s,
                        radii_m,
                        icrf_to_body_fixed: rot,
                    });
                }
                Some(compute_invariants(&self.live_bodies, force_config))
            }
        };

        // Evaluate all 35 real JPL Horizons planetary moons + Pluto–Charon binary barycenter split!
        if !self.moons.moons.is_empty() {
            // Apply real binary barycenter offset to Pluto (`9`) when Charon (`901`) is present
            if let Some(charon) = self.moons.by_naif_id(NAIF_CHARON)
                && let Some(&(bary_pos, bary_vel, pluto_pole)) =
                    major_states.get(&NAIF_PLUTO_BARYCENTER)
            {
                let (c_rel_pos, c_rel_vel) =
                    evaluate_moon_relative_icrs_m(charon, jd_tdb, Some(pluto_pole));
                let pluto_pos = [
                    bary_pos[0] - PLUTO_CHARON_MASS_RATIO * c_rel_pos[0],
                    bary_pos[1] - PLUTO_CHARON_MASS_RATIO * c_rel_pos[1],
                    bary_pos[2] - PLUTO_CHARON_MASS_RATIO * c_rel_pos[2],
                ];
                let pluto_vel = [
                    bary_vel[0] - PLUTO_CHARON_MASS_RATIO * c_rel_vel[0],
                    bary_vel[1] - PLUTO_CHARON_MASS_RATIO * c_rel_vel[1],
                    bary_vel[2] - PLUTO_CHARON_MASS_RATIO * c_rel_vel[2],
                ];
                if let Some(pluto_body) = bodies.iter_mut().find(|b| b.naif_id == NAIF_PLUTO_BARYCENTER) {
                    pluto_body.ssb_grid_position = GridPosition::ssb_meters(pluto_pos);
                    pluto_body.velocity_m_s = pluto_vel;
                }
            }

            for moon in &self.moons.moons {
                let Some(&(parent_pos, parent_vel, parent_pole)) =
                    major_states.get(&moon.parent_barycenter_id)
                else {
                    continue;
                };
                let (rel_pos, rel_vel) =
                    evaluate_moon_relative_icrs_m(moon, jd_tdb, Some(parent_pole));
                let scale = if moon.naif_id == NAIF_CHARON {
                    1.0 - PLUTO_CHARON_MASS_RATIO
                } else {
                    1.0
                };
                let abs_pos = [
                    parent_pos[0] + scale * rel_pos[0],
                    parent_pos[1] + scale * rel_pos[1],
                    parent_pos[2] + scale * rel_pos[2],
                ];
                let abs_vel = [
                    parent_vel[0] + scale * rel_vel[0],
                    parent_vel[1] + scale * rel_vel[1],
                    parent_vel[2] + scale * rel_vel[2],
                ];
                let radii_m = self
                    .almanac
                    .pck()
                    .body(moon.naif_id)
                    .map(|b| [b.radii_km[0] * 1e3, b.radii_km[1] * 1e3, b.radii_km[2] * 1e3])
                    .or_else(|_| {
                        moon.radii_fallback_km
                            .map(|r| [r[0] * 1e3, r[1] * 1e3, r[2] * 1e3])
                            .ok_or(())
                    })
                    .unwrap_or_else(|_| {
                        let r = moon.mean_radius_km.unwrap_or(10.0) * 1e3;
                        [r, r, r]
                    });
                let rot = self
                    .almanac
                    .icrf_to_body_fixed_matrix(moon.naif_id, self.current_epoch)
                    .unwrap_or_else(|_| synchronous_moon_icrf_to_body_fixed(rel_pos, rel_vel));

                bodies.push(BodyRenderSnapshot {
                    naif_id: moon.naif_id,
                    name: moon.name.clone(),
                    ssb_grid_position: GridPosition::ssb_meters(abs_pos),
                    velocity_m_s: abs_vel,
                    radii_m,
                    icrf_to_body_fixed: rot,
                });
            }
        }

        Ok(RenderFrameSnapshot {
            epoch_utc: self.current_epoch.to_string(),
            julian_date_tdb: jd_tdb,
            mode: self.mode,
            bodies,
            invariants,
        })
    }
}
