#![forbid(unsafe_code)]

//! Real-Physics N-Body + General Relativity Engine for Brahmand (ZERO MOCKS).
//!
//! Implements:
//! - **Full Newtonian Mutual N-Body Gravity** (`f64` SI meters & seconds).
//! - **Einstein–Infeld–Hoffmann (EIH) 1st Post-Newtonian (`1PN`) General Relativity** with iterative
//!   acceleration refinement matching JPL DE440 & `REBOUNDx` (reproduces Mercury's anomalous
//!   `42.98"/century` perihelion precession!).
//! - **Oblate Gravitational Harmonics (`J2`, `J4`)** around arbitrary body spin-pole axes with
//!   momentum-conserving back-reaction.
//! - **`IAS15` (15th-Order Adaptive Gauss-Radau Quadrature with Compensated Summation)** per
//!   Everhart (1985) and Rein & Spiegel (2015).
//! - **`WHFast` (Wisdom-Holman Symplectic Integrator in Jacobi Coordinates)** with exact Stumpff
//!   universal-variable Kepler drift.

pub mod cosmology;
pub mod earth_world;
pub mod exoplanet_lab;
pub mod forces;
pub mod ias15;
pub mod milky_way;
pub mod predictions;
pub mod sgp4;
pub mod whfast;

pub use cosmology::{
    CosmologicalDistances, EXTRAGALACTIC_LANDMARKS, ExtragalacticLandmark, PLANCK2018_H0_KM_S_MPC,
    PLANCK2018_OMEGA_L, PLANCK2018_OMEGA_M, planck2018_distances, planck2018_universe_age_gyr,
};
pub use earth_world::{
    CantileverFemConfig, CantileverFemSolution, DANDI_1930_MARCH_ROUTE, EngineeringMaterial,
    HistoricalWaypoint, NIST_MATERIALS, Ogc3dTileNode, PolicyImpactReport, PolicyImpactScenario,
    dandi_route_geodesic_km, geodesic_distance_km, ogc_tile_needs_refinement,
    s2_cell_id_from_lat_lon, simulate_policy_impact, solve_cantilever_beam_fem,
};
pub use exoplanet_lab::{
    BlsConfig, BlsDetectionResult, HabitableZoneAu, SOLAR_TO_EARTH_RADIUS,
    compute_habitable_zone_au, keplerian_radial_velocity_m_s, run_bls_periodogram,
    run_lomb_scargle_peak, rv_minimum_mass_earth,
};
pub use forces::{
    C_M_S, ForceConfig, NBodyBody, SystemInvariants, compute_accelerations, compute_invariants,
    vec3_add, vec3_cross, vec3_dot, vec3_norm, vec3_scale, vec3_sub,
};
pub use ias15::{Ias15Config, Ias15Integrator, Ias15StepStats};
pub use milky_way::{
    KILOPARSEC_METERS, MILKY_WAY_SPIRAL_ARMS, SUN_GALACTIC_Z0_KPC, SUN_GALACTOCENTRIC_R0_KPC,
    SpiralArmSpec, evaluate_milky_way_density, galactic_vec_to_icrs,
    heliocentric_to_galactocentric_kpc, icrs_deg_to_galactic_deg,
    known_galactic_landmark_distance_kpc, milky_way_circular_velocity_km_s,
};
pub use predictions::{
    CloseApproachPrediction, ExoplanetTransitModel, IAU2006_OBLIQUITY_J2000_RAD, LUNAR_DISTANCE_M,
    OsculatingElements, StellarOccultationGeometry, compute_exoplanet_transit,
    elements_to_icrs_state, evaluate_stellar_occultation, predict_neo_close_approach,
};
pub use sgp4::{
    Sgp4Elements, Sgp4Propagation, Sgp4Propagator, WGS72_MU_KM3_S2, WGS72_RADIUS_KM,
    gregorian_to_jd, gstime_iau82, parse_omm_epoch_to_jd,
};
pub use whfast::WhFastIntegrator;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PhysicsError {
    #[error("simulation requires at least 2 gravitational bodies, got {count}")]
    InsufficientBodies { count: usize },

    #[error("non-finite numerical state encountered during integration ({detail})")]
    NonFiniteState { detail: String },

    #[error("Kepler universal-variable solver failed to converge after {iters} iterations")]
    KeplerNonConvergence { iters: usize },

    #[error("IAS15 adaptive step size fell below minimum physical threshold `{dt_s} s`")]
    StepSizeUnderflow { dt_s: f64 },
}
