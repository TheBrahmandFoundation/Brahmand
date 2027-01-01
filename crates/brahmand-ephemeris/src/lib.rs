#![forbid(unsafe_code)]

//! Authoritative Ephemeris & Astronomical Geometry Crate (`anise 0.10.6` + `hifitime 4.3.2`).
//!
//! Evaluates NASA/JPL `DE440s` / `DE440` / `DE441` + planetary satellite SPKs (`mar097`, `jup365`,
//! `sat441`, `ura111`, `nep097`, `plu060`) + `pck00011.tpc` + `gm_de440.tpc` with exact `TDB`/`UTC`
//! epochs, toggleable finite-speed-of-light aberration, and analytic 3D solar eclipse geometry.
//! Zero mock ephemeris values or lookup tables permitted.

pub mod almanac;
pub mod deep_time;
pub mod earth_orientation;
pub mod eclipse;
pub mod moons;
pub mod sky;

pub use almanac::{
    AberrationMode, BodyStateMeters, EphemerisAlmanac, NAIF_EARTH, NAIF_EARTH_BARYCENTER,
    NAIF_JUPITER_BARYCENTER, NAIF_MARS_BARYCENTER, NAIF_MERCURY_BARYCENTER, NAIF_MOON,
    NAIF_NEPTUNE_BARYCENTER, NAIF_PLUTO_BARYCENTER, NAIF_SATURN_BARYCENTER, NAIF_SSB, NAIF_SUN,
    NAIF_URANUS_BARYCENTER, NAIF_VENUS_BARYCENTER,
};
pub use deep_time::{
    J2000_JD, JULIAN_YEAR_DAYS, PrecessionNutationState, compute_precession_nutation,
    deep_time_secular_planet_icrs_m, delta_t_seconds, propagate_gaia_star_icrs_at_year,
};
pub use earth_orientation::{
    EARTH_SIDEREAL_OMEGA_RAD_S, MODERN_DELTA_UT1_S, SubSolarPoint, earth_icrf_to_itrf_matrix,
    earth_icrf_to_itrf_matrix_with_delta_t, earth_rotation_angle_rad, epoch_to_jd_ut1,
    gmst_iau2006_rad, sub_solar_point_deg,
};
pub use eclipse::{
    SolarEclipseKind, SolarEclipseSnapshot, WGS84_A_M, WGS84_B_M, WGS84_F,
    compute_solar_eclipse_geometry, ecef_to_geodetic_deg,
};
pub use moons::{
    NAIF_CHARON, NAIF_TITAN, NAIF_TRITON, PLUTO_CHARON_MASS_RATIO, evaluate_moon_relative_icrs_m,
    is_planetary_moon, moon_parent_barycenter_id, moon_parent_name,
    sample_moon_orbit_points_icrs_m, synchronous_moon_icrf_to_body_fixed,
};
pub use sky::{
    LiveSkySnapshot, ObserverLocation, TopocentricSkyObject, TwilightPhase,
    apparent_visual_magnitude, bennett_refraction_deg, compute_live_sky, icrs_to_topocentric_enu_m,
    local_sidereal_time_hours,
};
pub use hifitime::{Duration, Epoch, TimeScale};

use brahmand_data::DataError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EphemerisError {
    #[error("dataset provenance/loading error: {0}")]
    Data(#[from] DataError),

    #[error("ANISE ephemeris engine error: {0}")]
    Anise(String),
}
