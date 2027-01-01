//! Verified NASA/JPL NAIF SPK + PCK + GM Almanac powered by `anise 0.10.6` & `hifitime 4.3.2`.

use anise::almanac::Almanac;
use anise::prelude::{Aberration, Frame};
use brahmand_data::{BodyPhysicalConstants, OfficialDatasetManifest, PckDatabase};
use hifitime::Epoch;
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::EphemerisError;
use crate::earth_orientation::{earth_icrf_to_itrf_matrix, earth_icrf_to_itrf_matrix_with_delta_t};
use crate::eclipse::{SolarEclipseSnapshot, compute_solar_eclipse_geometry};

// Standard NASA/JPL NAIF SPICE Body IDs
pub const NAIF_SSB: i32 = 0;
pub const NAIF_MERCURY_BARYCENTER: i32 = 1;
pub const NAIF_VENUS_BARYCENTER: i32 = 2;
pub const NAIF_EARTH_BARYCENTER: i32 = 3;
pub const NAIF_MARS_BARYCENTER: i32 = 4;
pub const NAIF_JUPITER_BARYCENTER: i32 = 5;
pub const NAIF_SATURN_BARYCENTER: i32 = 6;
pub const NAIF_URANUS_BARYCENTER: i32 = 7;
pub const NAIF_NEPTUNE_BARYCENTER: i32 = 8;
pub const NAIF_PLUTO_BARYCENTER: i32 = 9;
pub const NAIF_SUN: i32 = 10;
pub const NAIF_MOON: i32 = 301;
pub const NAIF_EARTH: i32 = 399;

/// Finite-speed-of-light aberration mode matching NAIF SPICE conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AberrationMode {
    /// Instantaneous geometric positions (`NONE`).
    Geometric,
    /// One-way light-time correction (`LT`).
    LightTime,
    /// Converged Newtonian light-time (`CN`).
    ConvergedLightTime,
    /// Converged light-time + stellar aberration (`CN+S`).
    ConvergedLightTimeStellar,
}

impl AberrationMode {
    fn to_anise(self) -> Option<Aberration> {
        match self {
            Self::Geometric => Aberration::NONE,
            Self::LightTime => Aberration::LT,
            Self::ConvergedLightTime => Aberration::CN,
            Self::ConvergedLightTimeStellar => Aberration::CN_S,
        }
    }
}

/// Exact SI Cartesian state vector `(m, m/s)` evaluated from JPL DE440/DE441 in `ICRS / J2000`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyStateMeters {
    pub target_naif_id: i32,
    pub observer_naif_id: i32,
    pub julian_date_tdb: f64,
    pub pos_m: [f64; 3],
    pub vel_m_s: [f64; 3],
}

impl BodyStateMeters {
    pub fn distance_m(&self) -> f64 {
        (self.pos_m[0].powi(2) + self.pos_m[1].powi(2) + self.pos_m[2].powi(2)).sqrt()
    }

    pub fn speed_m_s(&self) -> f64 {
        (self.vel_m_s[0].powi(2) + self.vel_m_s[1].powi(2) + self.vel_m_s[2].powi(2)).sqrt()
    }
}

/// Authoritative Solar System Almanac combining `anise` SPK ephemerides with `pck00011.tpc` + `gm_de440.tpc`.
pub struct EphemerisAlmanac {
    almanac: Almanac,
    pck: PckDatabase,
    loaded_spks: Vec<String>,
}

impl EphemerisAlmanac {
    /// Load and SHA-256-verify all required Milestone 1 NAIF kernels (`de440s.bsp`, `pck00011.tpc`,
    /// `gm_de440.tpc`, plus any present satellite SPK kernels) from `data_root`.
    /// Fail-closed: returns `Err(EphemerisError::Data(MissingVerifiedDataset))` if files are missing.
    pub fn load_verified(
        data_root: &Path,
        manifest: &OfficialDatasetManifest,
    ) -> Result<Self, EphemerisError> {
        let de440_path = manifest.resolve_verified(data_root, "naif-de440s")?;
        let pck_path = manifest.resolve_verified(data_root, "naif-pck00011")?;
        let gm_path = manifest.resolve_verified(data_root, "naif-gm-de440")?;

        let mut almanac = Almanac::new(
            de440_path
                .to_str()
                .ok_or_else(|| EphemerisError::Anise("non-UTF8 SPK path".into()))?,
        )
        .map_err(|e| EphemerisError::Anise(e.to_string()))?;

        let mut loaded_spks = vec![de440_path.display().to_string()];

        // Automatically attach any verified optional planetary satellite SPKs if staged on disk
        for opt_id in ["naif-mar099s", "naif-jup365", "naif-sat441"] {
            if let Ok(sat_path) = manifest.resolve_verified(data_root, opt_id)
                && let Some(sat_str) = sat_path.to_str()
            {
                almanac = almanac
                    .load(sat_str)
                    .map_err(|e| EphemerisError::Anise(e.to_string()))?;
                loaded_spks.push(sat_str.to_string());
            }
        }

        let pck = PckDatabase::load_from_files(&pck_path, &gm_path)?;
        Ok(Self {
            almanac,
            pck,
            loaded_spks,
        })
    }

    pub fn pck(&self) -> &PckDatabase {
        &self.pck
    }

    pub fn loaded_spk_paths(&self) -> &[String] {
        &self.loaded_spks
    }

    /// Physical triaxial shape, GM, and IAU WGCCRE rotation parameters for `naif_id`.
    pub fn body_constants(&self, naif_id: i32) -> Result<&BodyPhysicalConstants, EphemerisError> {
        Ok(self.pck.body(naif_id)?)
    }

    /// Evaluate exact ICRS `(position_m, velocity_m_s)` of `target_naif_id` relative to
    /// `observer_naif_id` at `epoch` with selectable light-time/stellar aberration.
    pub fn state_icrs_m(
        &self,
        target_naif_id: i32,
        observer_naif_id: i32,
        epoch: Epoch,
        aberration: AberrationMode,
    ) -> Result<BodyStateMeters, EphemerisError> {
        let target = Frame::from_ephem_j2000(target_naif_id);
        let observer = Frame::from_ephem_j2000(observer_naif_id);
        let st = self
            .almanac
            .translate(target, observer, epoch, aberration.to_anise())
            .map_err(|e| EphemerisError::Anise(e.to_string()))?;

        Ok(BodyStateMeters {
            target_naif_id,
            observer_naif_id,
            julian_date_tdb: epoch.to_jde_tdb_days(),
            pos_m: [
                st.radius_km.x * 1_000.0,
                st.radius_km.y * 1_000.0,
                st.radius_km.z * 1_000.0,
            ],
            vel_m_s: [
                st.velocity_km_s.x * 1_000.0,
                st.velocity_km_s.y * 1_000.0,
                st.velocity_km_s.z * 1_000.0,
            ],
        })
    }

    /// Compute body-fixed rotation matrix `R_{ICRF -> BodyFixed}`:
    /// - For Earth (`NAIF_EARTH = 399`), evaluates the exact **IAU 2006 / 2000A CIO-based `ICRF -> ITRF`**
    ///   matrix (`R_z(ERA(UT1)) · Q_{GCRS -> CIRS}(T_TDB)`) with exact `UT1` & lunisolar nutation.
    /// - For the Sun, Moon, planets, and Pluto, evaluates official NAIF `pck00011.tpc` WGCCRE 2015
    ///   rotational elements (including N0067 quadratic Mars phase angles) at exact `TDB`.
    pub fn icrf_to_body_fixed_matrix(
        &self,
        naif_id: i32,
        epoch: Epoch,
    ) -> Result<[[f64; 3]; 3], EphemerisError> {
        let phys_id = if (1..=9).contains(&naif_id) {
            naif_id * 100 + 99
        } else {
            naif_id
        };
        if phys_id == NAIF_EARTH {
            return Ok(earth_icrf_to_itrf_matrix(epoch));
        }
        let body = self.pck.body(phys_id)?;
        let rot = body.rotation.as_ref().ok_or_else(|| {
            EphemerisError::Anise(format!("no IAU rotation model for NAIF body {phys_id}"))
        })?;
        // Exact ephemeris seconds past J2000.0 TDB (`JD 2451545.0`) — avoids hifitime's J1900 `to_tdb_seconds()` epoch!
        let et_tdb_s = (epoch.to_jde_tdb_days() - 2_451_545.0) * 86_400.0;
        let nut_prec = self.pck.nut_prec_angles_for(phys_id);
        Ok(rot.icrf_to_body_fixed_matrix(et_tdb_s, nut_prec))
    }

    /// Compute real-time 3D solar eclipse shadow cone geometry on Earth's `WGS84` ellipsoid
    /// strictly from `DE440` Sun/Moon vectors + `pck00011.tpc` radii & exact IAU 2006/2000A Earth orientation.
    pub fn evaluate_solar_eclipse(
        &self,
        epoch: Epoch,
        delta_t_seconds_override: Option<f64>,
    ) -> Result<SolarEclipseSnapshot, EphemerisError> {
        let sun = self.state_icrs_m(NAIF_SUN, NAIF_EARTH, epoch, AberrationMode::ConvergedLightTime)?;
        let moon = self.state_icrs_m(
            NAIF_MOON,
            NAIF_EARTH,
            epoch,
            AberrationMode::ConvergedLightTime,
        )?;
        let sun_const = self.pck.body(NAIF_SUN)?;
        let moon_const = self.pck.body(NAIF_MOON)?;
        let r_sun_m = sun_const.equatorial_radius_m();
        let r_moon_m = moon_const.equatorial_radius_m();

        let icrf_to_earth = if let Some(dt_s) = delta_t_seconds_override {
            earth_icrf_to_itrf_matrix_with_delta_t(epoch, dt_s)
        } else {
            earth_icrf_to_itrf_matrix(epoch)
        };

        Ok(compute_solar_eclipse_geometry(
            sun.pos_m,
            moon.pos_m,
            r_sun_m,
            r_moon_m,
            icrf_to_earth,
        ))
    }
}
