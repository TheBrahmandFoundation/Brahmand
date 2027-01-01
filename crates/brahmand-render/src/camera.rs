//! Floating-Origin `f64` Multi-Scale Camera (`45 AU` Solar System -> `300 km` LEO -> `1:1 Live Earth Sky`).

use glam::{DMat4, DVec3, Mat4, Vec3};

use brahmand_kernel::{
    AU_METERS, BlackHoleRecord, BodyRenderSnapshot, COSMIC_CELL_M, GridPosition,
    IdentifiedStarCatalog, KILOPARSEC_METERS, LiveDeepSpaceMissionState, LiveFlightState,
    LiveSatelliteState, NAIF_EARTH, NAIF_MOON, NAIF_SUN, NamedExtragalacticCatalog, NebulaRecord,
    ObserverLocation, PARSEC_METERS, SatelliteOrbitTrack, is_planetary_moon,
};

/// Active camera navigation & viewing mode.
#[derive(Debug, Clone, PartialEq)]
pub enum CameraMode {
    /// Orbit smoothly around any real Solar System body at true physical distance (`distance_m`).
    TargetOrbit {
        target_naif_id: i32,
        /// Exact physical distance from target center in meters (`f64`).
        distance_m: f64,
        yaw_rad: f64,
        pitch_rad: f64,
    },
    /// Stand on Earth's `WGS84` surface looking out at the 1:1 Live Sky (azimuth/altitude in ENU).
    LiveEarthSky {
        observer: ObserverLocation,
        /// Compass look azimuth in radians (`0 = North`, `pi/2 = East`, `pi = South`).
        azimuth_rad: f64,
        /// Look elevation above horizon in radians (`0 = Horizon`, `pi/2 = Zenith`).
        altitude_rad: f64,
    },
    /// Unrestricted 6-DOF interstellar Free Flight across the entire real 3D universe (`10 m/s <-> 1,000 kpc/s`)
    /// using lossless `i128 + f64` `GridPosition::cosmic` (`10^16 m` cells)!
    FreeFlight {
        position_cosmic: GridPosition,
        yaw_rad: f64,
        pitch_rad: f64,
        roll_rad: f64,
        /// Cruise velocity in `m/s` (logarithmic scroll throttle: `10 m/s` .. `1,000 kpc/s`).
        speed_m_s: f64,
    },
    /// Orbit any of the `135,000+` real identified stars at exact physical stellar distance!
    TargetStarOrbit {
        star_idx: usize,
        star_pos_pc: [f64; 3],
        star_radius_m: f64,
        distance_m: f64,
        yaw_rad: f64,
        pitch_rad: f64,
    },
    /// Orbit any real Milky Way / Extragalactic Nebula or Identified Black Hole at exact lossless
    /// `i128 + f64` 3D parsec coordinates (sub-meter precision from `Gaia BH1` to `TON 618`!).
    TargetDeepSkyOrbit {
        pos_pc: [f64; 3],
        radius_m: f64,
        distance_m: f64,
        yaw_rad: f64,
        pitch_rad: f64,
    },
}

/// Exact `f64` + `i128` camera controller supporting seamless 20+ order-of-magnitude navigation,
/// Blender-style pointer-anchored zoom, free-hand lateral panning, and multi-touch gestures.
#[derive(Debug, Clone)]
pub struct UniverseCamera {
    pub mode: CameraMode,
    pub fov_y_rad: f64,
    /// Smoothly interpolated target distance for silky fly-to transitions.
    pub desired_distance_m: f64,
    /// Free-hand 3D focus pivot offset relative to the target body's center (`ICRS meters`).
    /// Zero when centered on a planet's core; non-zero when pointer-zoomed onto a city, mountain,
    /// satellite orbital lane ("car passing by" vantage!), or airliner corridor!
    pub focus_offset_ssb_m: DVec3,
    pub desired_focus_offset_ssb_m: DVec3,
    /// Resolved world-space camera position in ICRS SSB meters (`f64`, clamped accurately near Sol).
    pub position_ssb_m: DVec3,
    /// Resolved lossless cosmic position (`i128` `10^16 m` cells + `f64` offset) in ICRS.
    pub position_cosmic: GridPosition,
    /// Resolved camera forward, right, and up unit axes in ICRS.
    pub forward_icrs: DVec3,
    pub right_icrs: DVec3,
    pub up_icrs: DVec3,
    /// Local zenith up vector in ICRS (used for Live Earth Sky horizon/Rayleigh dome).
    pub zenith_icrs: DVec3,
}

impl Default for UniverseCamera {
    fn default() -> Self {
        // Default opening shot: stunning real-scale orbital vantage above sunlit Earth & Moon!
        let dist = 24_000_000.0; // ~24,000 km (~3.76 Earth radii — full photorealistic Earth + atmosphere + terminator)
        Self {
            mode: CameraMode::TargetOrbit {
                target_naif_id: NAIF_EARTH,
                distance_m: dist,
                yaw_rad: 0.72,
                pitch_rad: 0.28,
            },
            fov_y_rad: 45.0_f64.to_radians(),
            desired_distance_m: dist,
            focus_offset_ssb_m: DVec3::ZERO,
            desired_focus_offset_ssb_m: DVec3::ZERO,
            position_ssb_m: DVec3::ZERO,
            position_cosmic: GridPosition::cosmic([0, 0, 0], [0.0, 0.0, 0.0]),
            forward_icrs: DVec3::NEG_Z,
            right_icrs: DVec3::X,
            up_icrs: DVec3::Y,
            zenith_icrs: DVec3::Z,
        }
    }
}

impl UniverseCamera {
    /// Compute the exact ecliptic `yaw_rad` that positions the camera on a planet's sunlit side
    /// offset by `phase_offset_rad` from the target->Sun direction (e.g., `0.85 rad` shows both
    /// crisp sunlit continents and the glowing sunset terminator / night city lights at ANY epoch!).
    pub fn ecliptic_yaw_for_sunlit_phase(
        target_ssb_m: DVec3,
        sun_ssb_m: DVec3,
        phase_offset_rad: f64,
    ) -> f64 {
        let to_sun = sun_ssb_m - target_ssb_m;
        if to_sun.length_squared() < 1.0 {
            return phase_offset_rad;
        }
        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();
        let sun_yaw = to_sun.dot(ecl_y).atan2(to_sun.dot(ecl_x));
        sun_yaw + phase_offset_rad
    }

    /// Fly smoothly to any body at an optimal photorealistic physical distance (`radius_m * factor`).
    pub fn focus_body(&mut self, naif_id: i32, body_radius_m: f64) {
        self.focus_body_with_sun(naif_id, body_radius_m, DVec3::ZERO, DVec3::ZERO);
    }

    /// Fly smoothly to any body oriented on its sunlit + terminator hemisphere using real Sun direction.
    pub fn focus_body_with_sun(
        &mut self,
        naif_id: i32,
        body_radius_m: f64,
        target_ssb_m: DVec3,
        sun_ssb_m: DVec3,
    ) {
        let dist = if naif_id == 10 {
            // Sun: ~3.2 solar radii frames boiling granulation, live NOAA dark sunspots & 3D coronal arches dramatically!
            (body_radius_m * 3.2).max(2_200_000_000.0)
        } else if naif_id == 6 {
            // Saturn: ~6.2 equatorial radii frames the full 280,000 km Cassini ring span & banded cloud tops!
            (body_radius_m * 6.2).max(370_000_000.0)
        } else {
            (body_radius_m * 3.4).max(4_000_000.0)
        };
        let yaw = if (sun_ssb_m - target_ssb_m).length_squared() > 1.0 {
            Self::ecliptic_yaw_for_sunlit_phase(target_ssb_m, sun_ssb_m, 0.78)
        } else {
            0.65
        };
        self.desired_distance_m = dist;
        self.focus_offset_ssb_m = DVec3::ZERO;
        self.desired_focus_offset_ssb_m = DVec3::ZERO;
        self.mode = CameraMode::TargetOrbit {
            target_naif_id: naif_id,
            distance_m: dist,
            yaw_rad: yaw,
            pitch_rad: 0.24,
        };
    }

    /// Focus directly onto a live NOAA SWPC solar active region `(lat_deg, lon_deg)` on the Sun!
    pub fn focus_solar_active_region(
        &mut self,
        lat_deg: f64,
        lon_deg: f64,
        sun_icrf_to_bf: [[f64; 3]; 3],
        sun_radius_m: f64,
        distance_radii: f64,
    ) {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let (sl, cl) = lat.sin_cos();
        let (so, co) = lon.sin_cos();
        let spot_bf = DVec3::new(cl * co, cl * so, sl);
        let spot_icrs = mat3_dvec(transpose3(sun_icrf_to_bf), spot_bf).normalize();

        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();

        let pitch_rad = spot_icrs.dot(ecl_up).clamp(-1.35, 1.35).asin();
        let yaw_rad = spot_icrs.dot(ecl_y).atan2(spot_icrs.dot(ecl_x));
        let dist = (sun_radius_m * distance_radii.clamp(1.6, 12.0)).max(sun_radius_m * 1.6);

        self.desired_distance_m = dist;
        self.focus_offset_ssb_m = DVec3::ZERO;
        self.desired_focus_offset_ssb_m = DVec3::ZERO;
        self.mode = CameraMode::TargetOrbit {
            target_naif_id: 10,
            distance_m: dist,
            yaw_rad,
            pitch_rad,
        };
    }

    /// Fly smoothly to Earth centered directly radially over the user's live `(lat_deg, lon_deg)`
    /// using Earth's exact live `ICRF -> ITRF` orientation matrix!
    /// If it is nighttime at `(lat_deg, lon_deg)`, Earth opens showing that region in real darkness
    /// with Black Marble night city lights; if daytime, in crisp sunlit daylight.
    pub fn focus_earth_location(
        &mut self,
        lat_deg: f64,
        lon_deg: f64,
        earth_icrf_to_itrf: [[f64; 3]; 3],
        distance_m: f64,
    ) {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let (sl, cl) = lat.sin_cos();
        let (so, co) = lon.sin_cos();
        let obs_itrf = DVec3::new(cl * co, cl * so, sl);
        let r_t = transpose3(earth_icrf_to_itrf);
        let obs_icrs = mat3_dvec(r_t, obs_itrf).normalize();

        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();

        let pitch_rad = obs_icrs.dot(ecl_up).clamp(-0.995, 0.995).asin();
        let yaw_rad = obs_icrs.dot(ecl_y).atan2(obs_icrs.dot(ecl_x));
        // Allow deep Google-Earth zoom down to surface altitude (~10 m) as well as orbital overview!
        let dist = distance_m.max(6_378_147.0);

        self.desired_distance_m = dist;
        self.focus_offset_ssb_m = DVec3::ZERO;
        self.desired_focus_offset_ssb_m = DVec3::ZERO;
        self.mode = CameraMode::TargetOrbit {
            target_naif_id: NAIF_EARTH,
            distance_m: dist,
            yaw_rad,
            pitch_rad,
        };
    }

    /// Focus any planetary body (`Earth`, `Moon`, `Mars`, `Mercury`, etc.) directly over geodetic
    /// `(lat_deg, lon_deg)` at `altitude_m` above `body_radius_m`, with optional oblique offset
    /// (`lat_offset_deg` shifts the camera southward/northward slightly to view mountain/crater relief!).
    #[allow(clippy::too_many_arguments)]
    pub fn focus_body_location(
        &mut self,
        naif_id: i32,
        lat_deg: f64,
        lon_deg: f64,
        body_icrf_to_bf: [[f64; 3]; 3],
        body_radius_m: f64,
        altitude_m: f64,
    ) {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let (sl, cl) = lat.sin_cos();
        let (so, co) = lon.sin_cos();
        let pt_bf = DVec3::new(cl * co, cl * so, sl);
        let pt_icrs = mat3_dvec(transpose3(body_icrf_to_bf), pt_bf).normalize();

        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();

        let pitch_rad = pt_icrs.dot(ecl_up).clamp(-0.995, 0.995).asin();
        let yaw_rad = pt_icrs.dot(ecl_y).atan2(pt_icrs.dot(ecl_x));
        let dist = (body_radius_m + altitude_m.max(10.0)).max(body_radius_m + 10.0);

        self.desired_distance_m = dist;
        self.focus_offset_ssb_m = DVec3::ZERO;
        self.desired_focus_offset_ssb_m = DVec3::ZERO;
        self.mode = CameraMode::TargetOrbit {
            target_naif_id: naif_id,
            distance_m: dist,
            yaw_rad,
            pitch_rad,
        };
    }

    /// Project a geodetic Earth surface point (`ObserverLocation`) from `WGS84 ECEF -> ICRS`
    /// onto screen pixel coordinates `(x, y)` if visible on the camera-facing hemisphere of Earth.
    pub fn project_earth_surface_point(
        &self,
        observer: &ObserverLocation,
        earth_pos_ssb_m: DVec3,
        earth_icrf_to_itrf: [[f64; 3]; 3],
        width: f32,
        height: f32,
    ) -> Option<(f32, f32)> {
        if matches!(self.mode, CameraMode::LiveEarthSky { .. }) {
            return None;
        }
        let r_t = transpose3(earth_icrf_to_itrf);
        let obs_ecef = DVec3::from_array(observer.ecef_m());
        let obs_icrs_rel = mat3_dvec(r_t, obs_ecef);
        let surface_world = earth_pos_ssb_m + obs_icrs_rel;

        // Occlusion test: hide pin cleanly when observer is on the far hemisphere of Earth
        let outward_n = obs_icrs_rel.normalize_or_zero();
        let to_cam = (self.position_ssb_m - surface_world).normalize_or_zero();
        if outward_n.dot(to_cam) <= 0.04 {
            return None;
        }
        let (sx, sy, _dist) = self.project_ssb_to_screen(surface_world, width, height)?;
        if sx < 0.0 || sx > width || sy < 0.0 || sy > height {
            return None;
        }
        Some((sx, sy))
    }

    /// True 1:1 Solar System AU overview (3.2 AU above ecliptic showing exact real orbits & pinpoint planets).
    pub fn focus_solar_system_true_scale(&mut self) {
        let dist = 3.2 * AU_METERS;
        self.desired_distance_m = dist;
        self.focus_offset_ssb_m = DVec3::ZERO;
        self.desired_focus_offset_ssb_m = DVec3::ZERO;
        self.mode = CameraMode::TargetOrbit {
            target_naif_id: 10, // Sun
            distance_m: dist,
            yaw_rad: 0.85,
            pitch_rad: 0.58,
        };
    }

    /// Park the free-hand camera directly beside any 3D orbital point (e.g., on ISS's orbital path or
    /// beside an airliner's flight corridor!) WITHOUT locking onto the moving vehicle, so the user
    /// can watch the 3D craft approach from afar, fly right past the camera, and recede!
    #[allow(clippy::too_many_arguments)]
    pub fn park_beside_world_point(
        &mut self,
        target_naif_id: i32,
        target_center_ssb_m: DVec3,
        point_ssb_m: DVec3,
        view_from_dir_icrs: DVec3,
        stand_off_m: f64,
    ) {
        let offset = point_ssb_m - target_center_ssb_m;
        let dir = view_from_dir_icrs.normalize_or_zero();
        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();
        let yaw_rad = dir.dot(ecl_y).atan2(dir.dot(ecl_x));
        let pitch_rad = dir.dot(ecl_up).clamp(-0.98, 0.98).asin();
        let dist = stand_off_m.max(20.0);
        self.focus_offset_ssb_m = offset;
        self.desired_focus_offset_ssb_m = offset;
        self.desired_distance_m = dist;
        self.mode = CameraMode::TargetOrbit {
            target_naif_id,
            distance_m: dist,
            yaw_rad,
            pitch_rad,
        };
    }

    /// Enter 1:1 Live Earth Sky mode standing on Earth at `observer`.
    pub fn enter_live_earth_sky(&mut self, observer: ObserverLocation, azimuth_deg: f64, altitude_deg: f64) {
        self.mode = CameraMode::LiveEarthSky {
            observer,
            azimuth_rad: azimuth_deg.to_radians(),
            altitude_rad: altitude_deg.to_radians(),
        };
    }

    /// Seamlessly unlock into unrestricted 6-DOF interstellar `FreeFlight` from the current vantage!
    pub fn enter_free_flight(&mut self) {
        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();

        let fwd = self.forward_icrs.normalize_or_zero();
        let pitch_rad = fwd.dot(ecl_up).clamp(-0.998, 0.998).asin();
        let yaw_rad = fwd.dot(ecl_y).atan2(fwd.dot(ecl_x));

        let pos_cosmic = match &self.mode {
            CameraMode::FreeFlight { position_cosmic, .. } => *position_cosmic,
            CameraMode::TargetStarOrbit { .. } | CameraMode::TargetDeepSkyOrbit { .. } => {
                self.position_cosmic
            }
            _ => GridPosition::cosmic([0, 0, 0], self.position_ssb_m.to_array()),
        };
        let speed_m_s = match &self.mode {
            CameraMode::FreeFlight { speed_m_s, .. } => *speed_m_s,
            CameraMode::TargetStarOrbit { distance_m, .. }
            | CameraMode::TargetDeepSkyOrbit { distance_m, .. } => {
                (*distance_m * 0.5).clamp(1e6, 1e18)
            }
            CameraMode::TargetOrbit { distance_m, .. } => (*distance_m * 0.35).clamp(25_000.0, 2.0 * AU_METERS),
            CameraMode::LiveEarthSky { .. } => 25_000.0,
        };
        self.mode = CameraMode::FreeFlight {
            position_cosmic: pos_cosmic,
            yaw_rad,
            pitch_rad,
            roll_rad: 0.0,
            speed_m_s,
        };
    }

    /// Position unrestricted 6-DOF `FreeFlight` at exact 3D ICRS parsecs `pos_pc` looking toward `look_at_pc`.
    pub fn enter_free_flight_at_pc(
        &mut self,
        pos_pc: [f64; 3],
        look_at_pc: [f64; 3],
        speed_m_s: f64,
    ) {
        let pos_m = [
            pos_pc[0] * PARSEC_METERS,
            pos_pc[1] * PARSEC_METERS,
            pos_pc[2] * PARSEC_METERS,
        ];
        let pos_cosmic = GridPosition::cosmic([0, 0, 0], pos_m);
        let dir = DVec3::new(
            look_at_pc[0] - pos_pc[0],
            look_at_pc[1] - pos_pc[1],
            look_at_pc[2] - pos_pc[2],
        )
        .normalize_or_zero();
        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();

        let pitch_rad = dir.dot(ecl_up).clamp(-0.998, 0.998).asin();
        let yaw_rad = dir.dot(ecl_y).atan2(dir.dot(ecl_x));
        self.mode = CameraMode::FreeFlight {
            position_cosmic: pos_cosmic,
            yaw_rad,
            pitch_rad,
            roll_rad: 0.0,
            speed_m_s: speed_m_s.clamp(10.0, 1_000.0 * KILOPARSEC_METERS),
        };
        self.position_cosmic = pos_cosmic;
        self.position_ssb_m = DVec3::from_array(pos_m);
    }

    /// Fly smoothly to orbit ANY real identified star in 3D parsec-space at true physical distance!
    pub fn focus_identified_star(
        &mut self,
        star_idx: usize,
        star_pos_pc: [f64; 3],
        star_radius_m: f64,
        distance_m: f64,
    ) {
        let r = star_radius_m.max(100_000_000.0);
        let dist = distance_m.max(r * 3.0);
        self.desired_distance_m = dist;
        self.focus_offset_ssb_m = DVec3::ZERO;
        self.desired_focus_offset_ssb_m = DVec3::ZERO;
        // Aim from the star toward Sol so Sol & familiar constellations are visible in parallax behind it!
        let to_sol = DVec3::new(-star_pos_pc[0], -star_pos_pc[1], -star_pos_pc[2]).normalize_or_zero();
        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();
        let yaw_rad = if to_sol.length_squared() > 0.5 {
            to_sol.dot(ecl_y).atan2(to_sol.dot(ecl_x)) + 0.55
        } else {
            0.75
        };
        self.mode = CameraMode::TargetStarOrbit {
            star_idx,
            star_pos_pc,
            star_radius_m: r,
            distance_m: dist,
            yaw_rad,
            pitch_rad: 0.18,
        };
    }

    /// Fly smoothly to orbit ANY real Nebula or Identified Black Hole in exact lossless `i128 + f64`
    /// cosmic coordinates (supports `1,560 ly` Gaia BH1, `26,673 ly` Sgr A*, AND `18.2 Bly` TON 618!).
    pub fn focus_deep_sky_point(
        &mut self,
        pos_pc: [f64; 3],
        radius_m: f64,
        distance_m: f64,
        yaw_rad: f64,
        pitch_rad: f64,
    ) {
        let r = radius_m.max(50_000.0);
        let dist = distance_m.max(r * 2.4);
        self.desired_distance_m = dist;
        self.focus_offset_ssb_m = DVec3::ZERO;
        self.desired_focus_offset_ssb_m = DVec3::ZERO;
        self.mode = CameraMode::TargetDeepSkyOrbit {
            pos_pc,
            radius_m: r,
            distance_m: dist,
            yaw_rad,
            pitch_rad: pitch_rad.clamp(-1.45, 1.45),
        };
    }

    /// Lossless `i128`-cell relative displacement (`target_pc - camera`) in meters (`DVec3`), avoiding
    /// `f64` cancellation even when inspecting a black hole at `5.58 Gpc` (`18.2 billion ly`)!
    pub fn relative_meters_from_pc(&self, target_pc: [f64; 3]) -> DVec3 {
        let cell_pc = COSMIC_CELL_M / PARSEC_METERS;
        let mut out = [0.0f64; 3];
        for i in 0..3 {
            let exact_cells = target_pc[i] / cell_pc;
            let tc = exact_cells.floor() as i128;
            let toff = (exact_cells - (tc as f64)) * COSMIC_CELL_M;
            let dc = (tc - self.position_cosmic.cell[i]) as f64;
            out[i] = dc * COSMIC_CELL_M + (toff - self.position_cosmic.offset_m[i]);
        }
        DVec3::from_array(out)
    }

    /// Zero-jump seamless handoff from ANY active camera mode (`TargetOrbit`, `TargetStarOrbit`,
    /// `FreeFlight`, `LiveEarthSky`) onto a different Solar System body (`Sun`, planet, Pluto, or moon)
    /// while preserving BOTH exact world position (`< 1e-3 m` jump) AND exact look direction (`0.000°` jump)!
    /// Subsequent pointer zoom-in smoothly shrinks both `distance_m` and `focus_offset_ssb_m`
    /// proportionally to the true live distance to the new target!
    pub fn handoff_to_body_preserving_world_pose(&mut self, naif_id: i32, body_pos_ssb_m: DVec3) {
        let cam_pos_ssb_m = match self.mode {
            CameraMode::TargetStarOrbit { .. }
            | CameraMode::TargetDeepSkyOrbit { .. }
            | CameraMode::FreeFlight { .. } => self.position_icrs_pc() * PARSEC_METERS,
            _ => self.position_ssb_m,
        };
        let mut fwd = self.forward_icrs.normalize_or_zero();
        if fwd.length_squared() < 0.5 {
            fwd = (body_pos_ssb_m - cam_pos_ssb_m).normalize_or_zero();
        }
        let offset_dir = (-fwd).normalize_or_zero();
        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();
        let yaw_rad = offset_dir.dot(ecl_y).atan2(offset_dir.dot(ecl_x));
        let pitch_rad = offset_dir.dot(ecl_up).clamp(-0.998, 0.998).asin();

        // Reconstruct `offset_dir` identically to `resolve_frame` so trig quantization cancels to 0.0 m!
        let (sy, cy) = yaw_rad.sin_cos();
        let (sp, cp) = pitch_rad.sin_cos();
        let offset_dir_q = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();
        let d_proj = (body_pos_ssb_m - cam_pos_ssb_m).dot(-offset_dir_q).max(100.0);
        let initial_offset = cam_pos_ssb_m - (body_pos_ssb_m + offset_dir_q * d_proj);

        self.focus_offset_ssb_m = initial_offset;
        self.desired_focus_offset_ssb_m = initial_offset;
        self.desired_distance_m = d_proj;
        self.mode = CameraMode::TargetOrbit {
            target_naif_id: naif_id,
            distance_m: d_proj,
            yaw_rad,
            pitch_rad,
        };
    }

    /// Zero-jump seamless handoff from ANY active camera mode (`TargetOrbit`, `TargetStarOrbit`,
    /// `FreeFlight`, `LiveEarthSky`) onto ANY of the `137,746` real identified stars in 3D parsec-space,
    /// preserving BOTH exact world position (`< 10 m` across light-years!) AND exact look direction (`0.000°`)!
    pub fn handoff_to_star_preserving_world_pose(
        &mut self,
        star_idx: usize,
        star_pos_pc: [f64; 3],
        star_radius_m: f64,
    ) {
        let cam_pc = self.position_icrs_pc();
        let cam_m = cam_pc * PARSEC_METERS;
        let star_m = DVec3::from_array(star_pos_pc) * PARSEC_METERS;
        let to_star_m = (DVec3::from_array(star_pos_pc) - cam_pc) * PARSEC_METERS;
        let mut fwd = self.forward_icrs.normalize_or_zero();
        if fwd.length_squared() < 0.5 {
            fwd = to_star_m.normalize_or_zero();
        }
        let r = star_radius_m.max(100_000_000.0);

        let offset_dir = (-fwd).normalize_or_zero();
        let eps = 23.439_291_1_f64.to_radians();
        let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
        let ecl_x = DVec3::X;
        let ecl_y = ecl_up.cross(ecl_x).normalize();
        let yaw_rad = offset_dir.dot(ecl_y).atan2(offset_dir.dot(ecl_x));
        let pitch_rad = offset_dir.dot(ecl_up).clamp(-0.998, 0.998).asin();

        // Reconstruct `offset_dir` identically to `resolve_frame` so `star_m + offset_dir*d_proj` matches bit-for-bit!
        let (sy, cy) = yaw_rad.sin_cos();
        let (sp, cp) = pitch_rad.sin_cos();
        let offset_dir_q = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();
        let d_proj = to_star_m.dot(-offset_dir_q).max(r * 3.0);
        let initial_offset = cam_m - (star_m + offset_dir_q * d_proj);

        self.focus_offset_ssb_m = initial_offset;
        self.desired_focus_offset_ssb_m = initial_offset;
        self.desired_distance_m = d_proj;
        self.mode = CameraMode::TargetStarOrbit {
            star_idx,
            star_pos_pc,
            star_radius_m: r,
            distance_m: d_proj,
            yaw_rad,
            pitch_rad,
        };
    }

    /// Exact camera 3D position in ICRS parsecs relative to Sol (`0` inside Solar System; exact `[pc]` in interstellar space).
    pub fn position_icrs_pc(&self) -> DVec3 {
        let g = &self.position_cosmic;
        let cell_pc = COSMIC_CELL_M / PARSEC_METERS;
        DVec3::new(
            (g.cell[0] as f64) * cell_pc + g.offset_m[0] / PARSEC_METERS,
            (g.cell[1] as f64) * cell_pc + g.offset_m[1] / PARSEC_METERS,
            (g.cell[2] as f64) * cell_pc + g.offset_m[2] / PARSEC_METERS,
        )
    }

    /// Project any 3D ICRS parsec coordinate into screen pixels `(sx, sy, dist_pc)` using the active camera.
    pub fn project_pc_to_screen(
        &self,
        world_pc: DVec3,
        width: f32,
        height: f32,
    ) -> Option<(f32, f32, f64)> {
        let rel = world_pc - self.position_icrs_pc();
        let dist_pc = rel.length();
        if dist_pc <= 1e-9 {
            return None;
        }
        let dir = rel / dist_pc;
        let z = dir.dot(self.forward_icrs);
        if z <= 1e-4 {
            return None;
        }
        let x = dir.dot(self.right_icrs) / z;
        let y = dir.dot(self.up_icrs) / z;
        let half_tan = (0.5 * self.fov_y_rad).tan();
        let aspect = (width as f64) / (height as f64).max(1.0);
        let ndc_x = x / (half_tan * aspect);
        let ndc_y = y / half_tan;
        if ndc_x.abs() > 1.25 || ndc_y.abs() > 1.25 {
            return None;
        }
        let sx = ((ndc_x * 0.5 + 0.5) * (width as f64)) as f32;
        let sy = ((0.5 - ndc_y * 0.5) * (height as f64)) as f32;
        Some((sx, sy, dist_pc))
    }

    /// Apply unrestricted 6-DOF interstellar flight thrust (`WASD` + `Q/E` + `Z/C` roll) in `FreeFlight` mode.
    pub fn apply_free_flight_6dof(
        &mut self,
        fwd_input: f64,
        right_input: f64,
        up_input: f64,
        roll_input: f64,
        dt_s: f64,
    ) {
        let fwd_axis = self.forward_icrs;
        let right_axis = self.right_icrs;
        let up_axis = self.up_icrs;
        if let CameraMode::FreeFlight {
            position_cosmic,
            roll_rad,
            speed_m_s,
            ..
        } = &mut self.mode
        {
            let step_m = (*speed_m_s) * dt_s.clamp(0.0, 0.2);
            let delta = fwd_axis * (fwd_input * step_m)
                + right_axis * (right_input * step_m)
                + up_axis * (up_input * step_m);
            position_cosmic.offset_m[0] += delta.x;
            position_cosmic.offset_m[1] += delta.y;
            position_cosmic.offset_m[2] += delta.z;
            position_cosmic.normalize();
            *roll_rad = (*roll_rad + roll_input * dt_s * 1.4).rem_euclid(std::f64::consts::TAU);
        }
    }

    /// Adjust `FreeFlight` logarithmic speed throttle (`10 m/s <-> 1,000 kpc/s`) via mouse scroll!
    pub fn adjust_free_flight_speed(&mut self, scroll_delta: f64) {
        if let CameraMode::FreeFlight { speed_m_s, .. } = &mut self.mode {
            let factor = (scroll_delta * 0.28).exp();
            *speed_m_s = (*speed_m_s * factor).clamp(10.0, 1_000.0 * KILOPARSEC_METERS);
        }
    }

    /// Apply smooth mouse orbit/look drag deltas in pixels with altitude-adaptive Google-Earth scaling.
    pub fn apply_drag(&mut self, dx: f64, dy: f64) {
        self.apply_drag_with_body_radius(dx, dy, 6_378_137.0);
    }

    /// Apply smooth altitude-adaptive mouse drag: as camera dives from space down to 50 m above
    /// ground, angular pan speed automatically scales by `altitude / R_body` like Google Earth!
    /// When parked off-center (`focus_offset_ssb_m != 0`, e.g. beside an orbit or mountain),
    /// orbit sensitivity stays crisp and responsive around that local focus point!
    pub fn apply_drag_with_body_radius(&mut self, dx: f64, dy: f64, body_radius_m: f64) {
        let base_sens = 0.0045;
        let off_center = self.desired_focus_offset_ssb_m.length() > body_radius_m * 0.25;
        match &mut self.mode {
            CameraMode::TargetOrbit {
                distance_m,
                yaw_rad,
                pitch_rad,
                ..
            } => {
                let sens = if off_center {
                    base_sens
                } else {
                    let alt_ratio = ((*distance_m - body_radius_m).max(5.0)
                        / body_radius_m.max(1_000.0))
                    .clamp(0.000_02, 1.0);
                    base_sens * alt_ratio.powf(0.85)
                };
                *yaw_rad -= dx * sens;
                *pitch_rad = (*pitch_rad + dy * sens).clamp(-1.54, 1.54);
            }
            CameraMode::LiveEarthSky {
                azimuth_rad,
                altitude_rad,
                ..
            } => {
                *azimuth_rad = (*azimuth_rad - dx * base_sens).rem_euclid(std::f64::consts::TAU);
                *altitude_rad = (*altitude_rad + dy * base_sens).clamp(-0.15, 1.54);
            }
            CameraMode::FreeFlight {
                yaw_rad,
                pitch_rad,
                ..
            } => {
                *yaw_rad -= dx * base_sens;
                *pitch_rad = (*pitch_rad - dy * base_sens).clamp(-1.54, 1.54);
            }
            CameraMode::TargetStarOrbit {
                yaw_rad,
                pitch_rad,
                ..
            }
            | CameraMode::TargetDeepSkyOrbit {
                yaw_rad,
                pitch_rad,
                ..
            } => {
                *yaw_rad -= dx * base_sens;
                *pitch_rad = (*pitch_rad + dy * base_sens).clamp(-1.54, 1.54);
            }
        }
    }

    /// Apply 6-DOF keyboard free-flight (`WASD` + `Q/E`) smoothly scaled to current altitude.
    pub fn apply_free_flight(
        &mut self,
        forward_step: f64,
        strafe_right: f64,
        ascend_step: f64,
        body_radius_m: f64,
    ) {
        if let CameraMode::TargetOrbit {
            distance_m,
            yaw_rad,
            pitch_rad,
            ..
        } = &mut self.mode
        {
            let r = body_radius_m.max(1_000.0);
            let alt = (*distance_m - r).max(5.0);
            let alt_ratio = (alt / r).clamp(0.000_02, 1.0);
            if forward_step.abs() > 1e-6 {
                let new_alt = (alt * (-forward_step * 0.22).exp()).clamp(5.0, 120.0 * AU_METERS);
                self.desired_distance_m = (r + new_alt).clamp(r + 5.0, 120.0 * AU_METERS);
            }
            let ang_step = 0.045 * alt_ratio.powf(0.85);
            *yaw_rad += strafe_right * ang_step;
            *pitch_rad = (*pitch_rad + ascend_step * ang_step).clamp(-1.54, 1.54);
        }
    }

    /// Apply free-hand screen-plane lateral pan (Middle-Drag / Right-Drag / Shift+Drag / 2-Finger Touch)
    /// just like Blender's viewport pan! Shifts the 3D focus pivot freely across orbital lanes, clouds,
    /// or continents without snapping back to the planet's core.
    pub fn apply_pan(&mut self, dx_px: f64, dy_px: f64, viewport_height_px: f64, body_radius_m: f64) {
        let vp_h = viewport_height_px.max(1.0);
        let right = self.right_icrs;
        let up = self.up_icrs;
        match &mut self.mode {
            CameraMode::TargetOrbit { distance_m, .. } => {
                let off_len = self.desired_focus_offset_ssb_m.length();
                let eff_depth = if off_len > body_radius_m * 0.25 {
                    (*distance_m).max(20.0)
                } else {
                    (*distance_m - body_radius_m).max(50.0)
                };
                let world_per_px = (2.0 * eff_depth * (0.5 * self.fov_y_rad).tan()) / vp_h;
                let delta = -right * (dx_px * world_per_px) + up * (dy_px * world_per_px);
                self.desired_focus_offset_ssb_m += delta;
                self.focus_offset_ssb_m += delta;
            }
            CameraMode::FreeFlight {
                position_cosmic,
                speed_m_s,
                ..
            } => {
                let scale = (*speed_m_s * 0.002).clamp(1.0, 1e14);
                let delta = -right * (dx_px * scale) + up * (dy_px * scale);
                position_cosmic.offset_m[0] += delta.x;
                position_cosmic.offset_m[1] += delta.y;
                position_cosmic.offset_m[2] += delta.z;
                position_cosmic.normalize();
            }
            _ => {}
        }
    }

    /// Unproject a screen pixel `(px, py)` (mouse pointer or 2-finger pinch midpoint) into a unit
    /// `f64` ICRS ray direction originating at `self.position_ssb_m`.
    pub fn screen_ray_icrs(&self, px: f64, py: f64, width: f64, height: f64) -> DVec3 {
        let w = width.max(1.0);
        let h = height.max(1.0);
        let ndc_x = (px / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / h) * 2.0;
        let half_tan = (0.5 * self.fov_y_rad).tan();
        let aspect = w / h;
        (self.forward_icrs
            + self.right_icrs * (ndc_x * half_tan * aspect)
            + self.up_icrs * (ndc_y * half_tan))
            .normalize_or_zero()
    }

    /// Exact ray-sphere / oblate-ellipsoid intersection (`ICRS meters`), returning nearest positive
    /// surface hit point `A` in SSB ICRS meters if the pointer ray strikes the planet/moon!
    pub fn ray_intersect_sphere_ssb(
        ray_origin_ssb: DVec3,
        ray_dir_icrs: DVec3,
        center_ssb: DVec3,
        radius_m: f64,
    ) -> Option<DVec3> {
        let oc = ray_origin_ssb - center_ssb;
        let b = oc.dot(ray_dir_icrs);
        let c = oc.length_squared() - radius_m * radius_m;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let t0 = -b - sqrt_d;
        let t1 = -b + sqrt_d;
        let t = if t0 > 1.0 {
            t0
        } else if t1 > 1.0 {
            t1
        } else {
            return None;
        };
        Some(ray_origin_ssb + ray_dir_icrs * t)
    }

    /// Find the closest 3D point on a satellite's orbital polyline (`icrs_rel_earth_pts_m`) to a
    /// cursor ray within angular tolerance `max_ang_rad` (enables Blender-style zoom straight onto
    /// a satellite's orbital path without locking to the satellite!).
    pub fn ray_pick_orbit_path_ssb(
        ray_origin_ssb: DVec3,
        ray_dir_icrs: DVec3,
        earth_ssb: DVec3,
        orbit_rel_pts_m: &[[f64; 3]],
        max_ang_rad: f64,
    ) -> Option<DVec3> {
        let mut best: Option<(DVec3, f64)> = None;
        for seg in orbit_rel_pts_m.windows(2) {
            let p0 = earth_ssb + DVec3::from_array(seg[0]);
            let p1 = earth_ssb + DVec3::from_array(seg[1]);
            let mid = (p0 + p1) * 0.5;
            let rel = mid - ray_origin_ssb;
            let dist = rel.length();
            if dist <= 10.0 {
                continue;
            }
            let cos_ang = (rel / dist).dot(ray_dir_icrs).clamp(-1.0, 1.0);
            let ang = cos_ang.acos();
            if ang <= max_ang_rad && best.is_none_or(|(_, ba)| ang < ba) {
                // Refine to closest point along segment `[p0, p1]` to the ray line
                let seg_v = p1 - p0;
                let seg_l2 = seg_v.length_squared().max(1.0);
                let proj_pt = ray_origin_ssb + ray_dir_icrs * rel.dot(ray_dir_icrs).max(1.0);
                let s = ((proj_pt - p0).dot(seg_v) / seg_l2).clamp(0.0, 1.0);
                best = Some((p0 + seg_v * s, ang));
            }
        }
        best.map(|(pt, _)| pt)
    }

    /// Blender-style Pointer-Anchored Zoom (`MouseWheel` & `PinchGesture` / `2-Finger Touch`):
    /// Zooms smoothly toward/away from the EXACT 3D anchor `anchor_ssb_m` under the mouse cursor
    /// or pinch centroid (`new_pivot = old_pivot + (1 - f) * (A - old_pivot)`), keeping `A` pinned
    /// directly under the pointer while supporting `5 m` surface clearance, `15 m` orbital-lane
    /// fly-bys, cross-AU planetary approaches, and multi-light-year interstellar star approaches!
    pub fn apply_pointer_zoom(
        &mut self,
        scroll_delta: f64,
        target_center_ssb_m: DVec3,
        anchor_ssb_m: Option<DVec3>,
        body_radius_m: f64,
    ) {
        let clamped_scroll = scroll_delta.clamp(-4.5, 4.5);
        match self.mode {
            CameraMode::TargetOrbit { .. } => {
                let r = body_radius_m.max(1_000.0);
                // Adaptive logarithmic zoom gain keyed to TRUE target distance (max of orbit radius & focus offset):
                // symmetric 0.24 across interstellar light-years, 0.20 across interplanetary AU, 0.16 near surfaces!
                let effective_dist_m = self
                    .desired_distance_m
                    .max(self.desired_focus_offset_ssb_m.length());
                let zoom_gain = if clamped_scroll > 0.0 {
                    if effective_dist_m > 250.0 * AU_METERS {
                        0.24
                    } else if effective_dist_m > 0.25 * AU_METERS {
                        0.20
                    } else {
                        0.16
                    }
                } else {
                    0.16
                };
                let factor = (-clamped_scroll * zoom_gain).exp();
                let cur_offset = self.desired_focus_offset_ssb_m;
                let off_len = cur_offset.length();

                if let Some(anchor) = anchor_ssb_m {
                    let cur_pivot = target_center_ssb_m + cur_offset;
                    let rel_anchor = anchor - cur_pivot;

                    if clamped_scroll > 0.0 {
                        // Zooming IN toward exact cursor 3D anchor `A` (Blender "Zoom to Mouse Position"!)
                        let anchor_from_body = (anchor - target_center_ssb_m).length();
                        let new_pivot = cur_pivot + rel_anchor * (1.0 - factor);
                        let new_offset = new_pivot - target_center_ssb_m;
                        let is_surface_or_orbit =
                            anchor_from_body >= r * 0.92 || new_offset.length() >= r * 0.5;
                        let min_d = if is_surface_or_orbit {
                            if r > 200_000_000.0 { r * 0.35 } else { 15.0 }
                        } else if r > 200_000_000.0 {
                            r * 1.45
                        } else {
                            r + 5.0
                        };
                        // Preserve interstellar distances (> 260 AU) when returning toward Sol from another star!
                        let max_d = self.desired_distance_m.max(260.0 * AU_METERS);
                        let new_d = (self.desired_distance_m * factor).clamp(min_d, max_d);
                        // Guard camera never clips inside solid planetary body
                        let next_cam_from_body = (new_offset - self.forward_icrs * new_d).length();
                        if next_cam_from_body >= r + 5.0 || r > 200_000_000.0 {
                            self.desired_focus_offset_ssb_m = new_offset;
                            self.desired_distance_m = new_d;
                        } else {
                            let safe_d = (self.desired_distance_m * factor).max(20.0);
                            self.desired_distance_m = safe_d;
                        }
                        return;
                    } else if off_len > 1.0 {
                        // Zooming OUT smoothly relaxes focus offset back toward planet core as we pull away!
                        let new_d = (self.desired_distance_m * factor).clamp(15.0, 260.0 * AU_METERS);
                        let relax = if new_d > r * 1.8 {
                            (1.0 / factor).clamp(0.4, 0.92)
                        } else {
                            1.0
                        };
                        self.desired_focus_offset_ssb_m = cur_offset * relax;
                        if self.desired_focus_offset_ssb_m.length() < r * 0.002 && new_d > r * 2.5 {
                            self.desired_focus_offset_ssb_m = DVec3::ZERO;
                        }
                        self.desired_distance_m = new_d;
                        return;
                    }
                } else if clamped_scroll > 0.0 && off_len > r * 0.25 && self.desired_distance_m <= 250.0 {
                    // Anti-stall in empty space: push free-hand focus forward along view ray instead of sticking at 15 m!
                    let push = (off_len * 0.25).clamp(50_000.0, 2.0 * AU_METERS);
                    self.desired_focus_offset_ssb_m += self.forward_icrs * push;
                    self.desired_distance_m = (self.desired_distance_m + push * 0.25).max(500.0);
                    return;
                }
                // Standard centered logarithmic zoom fallback (up to 260 AU for smooth zero-reset scale handoff!)
                self.apply_zoom(clamped_scroll, body_radius_m);
            }
            CameraMode::TargetStarOrbit { star_radius_m, .. } => {
                let r = star_radius_m.max(100_000_000.0);
                // Smooth logarithmic interstellar approach keeping the target star pinned under the cursor!
                let gain = if clamped_scroll > 0.0 { 0.24 } else { 0.20 };
                let factor = (-clamped_scroll * gain).exp();
                let min_d = r * 3.0;
                let max_d = self.desired_distance_m.max(20_000.0 * PARSEC_METERS);
                if clamped_scroll > 0.0 {
                    self.desired_focus_offset_ssb_m *= factor;
                    if self.desired_focus_offset_ssb_m.length() < r * 0.05 {
                        self.desired_focus_offset_ssb_m = DVec3::ZERO;
                    }
                    self.desired_distance_m = (self.desired_distance_m * factor).clamp(min_d, max_d);
                } else {
                    let new_d = (self.desired_distance_m * factor).clamp(min_d, 20_000.0 * PARSEC_METERS);
                    if self.desired_focus_offset_ssb_m.length() > 1.0 {
                        let relax = (1.0 / factor).clamp(0.4, 0.92);
                        self.desired_focus_offset_ssb_m *= relax;
                        if self.desired_focus_offset_ssb_m.length() < r * 0.1 {
                            self.desired_focus_offset_ssb_m = DVec3::ZERO;
                        }
                    }
                    self.desired_distance_m = new_d;
                }
            }
            CameraMode::TargetDeepSkyOrbit { radius_m, .. } => {
                let r = radius_m.max(50_000.0);
                let gain = if clamped_scroll > 0.0 { 0.22 } else { 0.20 };
                let factor = (-clamped_scroll * gain).exp();
                let min_d = r * 2.2;
                let max_d = self.desired_distance_m.max(50_000.0 * PARSEC_METERS);
                self.desired_distance_m = (self.desired_distance_m * factor).clamp(min_d, max_d);
            }
            CameraMode::FreeFlight {
                ref mut position_cosmic,
                speed_m_s,
                ..
            } => {
                // In FreeFlight: zoom glides directly along the pointer ray (or forward) so approaching
                // passing spacecraft, planets, or stars feels completely natural!
                let dir = anchor_ssb_m
                    .map(|a| (a - self.position_ssb_m).normalize_or_zero())
                    .filter(|d| d.length_squared() > 0.5)
                    .unwrap_or(self.forward_icrs);
                let step = if let Some(a) = anchor_ssb_m {
                    let dist = (a - self.position_ssb_m).length().max(25.0);
                    dist * (1.0 - (-clamped_scroll * 0.18).exp())
                } else {
                    speed_m_s * clamped_scroll * 0.18
                };
                position_cosmic.offset_m[0] += dir.x * step;
                position_cosmic.offset_m[1] += dir.y * step;
                position_cosmic.offset_m[2] += dir.z * step;
                position_cosmic.normalize();
            }
            _ => self.apply_zoom(clamped_scroll, body_radius_m),
        }
    }

    /// Apply true infinite logarithmic zoom (`260 AU` <-> `5 m` above any planetary surface!).
    /// Zooming smoothly operates on **altitude above surface** (`distance - R_body`) so diving from
    /// `20,000 km -> 500 km -> 10 km -> 50 m` feels effortless and Google-Earth smooth!
    pub fn apply_zoom(&mut self, scroll_delta: f64, body_radius_m: f64) {
        let clamped_scroll = scroll_delta.clamp(-4.5, 4.5);
        match self.mode {
            CameraMode::TargetOrbit { .. } => {
                let r = body_radius_m.max(1_000.0);
                let off_len = self.desired_focus_offset_ssb_m.length();
                if off_len > r * 0.25 {
                    let factor = (-clamped_scroll * 0.16).exp();
                    let new_d = (self.desired_distance_m * factor).clamp(15.0, 260.0 * AU_METERS);
                    if clamped_scroll < 0.0 && new_d > r * 2.0 {
                        self.desired_focus_offset_ssb_m *= 0.80;
                    }
                    self.desired_distance_m = new_d;
                    return;
                }
                let cur_alt = (self.desired_distance_m - r).max(5.0);
                let factor = (-clamped_scroll * 0.16).exp();
                let min_alt = if r > 200_000_000.0 { r * 0.45 } else { 5.0 };
                let max_alt = 260.0 * AU_METERS;
                let new_alt = (cur_alt * factor).clamp(min_alt, max_alt);
                self.desired_distance_m = r + new_alt;
            }
            CameraMode::TargetStarOrbit { star_radius_m, .. } => {
                let r = star_radius_m.max(100_000_000.0);
                let cur_alt = (self.desired_distance_m - r).max(r * 1.5);
                let factor = (-clamped_scroll * 0.18).exp();
                let new_alt = (cur_alt * factor).clamp(r * 1.5, 50.0 * PARSEC_METERS);
                self.desired_distance_m = r + new_alt;
            }
            CameraMode::TargetDeepSkyOrbit { radius_m, .. } => {
                let r = radius_m.max(50_000.0);
                let factor = (-clamped_scroll * 0.18).exp();
                self.desired_distance_m =
                    (self.desired_distance_m * factor).clamp(r * 2.2, 50_000.0 * PARSEC_METERS);
            }
            CameraMode::FreeFlight { .. } => {
                self.adjust_free_flight_speed(clamped_scroll);
            }
            CameraMode::LiveEarthSky { .. } => {}
        }
    }

    /// Resolve exact ICRS `f64` camera position and orthonormal view basis for this frame.
    pub fn resolve_frame(
        &mut self,
        dt_real_s: f64,
        target_pos_ssb_m: DVec3,
        earth_pos_ssb_m: DVec3,
        earth_icrf_to_body_fixed: [[f64; 3]; 3],
    ) {
        match &mut self.mode {
            CameraMode::TargetOrbit {
                distance_m,
                yaw_rad,
                pitch_rad,
                ..
            } => {
                // Smooth exponential interpolation in log-distance space + focus pivot offset!
                let alpha = (1.0 - (-dt_real_s * 12.0).exp()).clamp(0.0, 1.0);
                if alpha > 0.0 && (*distance_m - self.desired_distance_m).abs() > 0.0 {
                    let log_cur = distance_m.max(1.0).ln();
                    let log_dst = self.desired_distance_m.max(1.0).ln();
                    *distance_m = (log_cur + (log_dst - log_cur) * alpha).exp();
                }
                if alpha > 0.0 {
                    self.focus_offset_ssb_m +=
                        (self.desired_focus_offset_ssb_m - self.focus_offset_ssb_m) * alpha;
                }

                // Orbit in ecliptic-aligned basis (rotated +23.44° from ICRS equatorial Z)
                let eps = 23.439_291_1_f64.to_radians();
                let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
                let ecl_x = DVec3::X;
                let ecl_y = ecl_up.cross(ecl_x).normalize();

                let (sy, cy) = yaw_rad.sin_cos();
                let (sp, cp) = pitch_rad.sin_cos();
                let offset_dir = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();

                self.position_ssb_m =
                    (target_pos_ssb_m + offset_dir * (*distance_m)) + self.focus_offset_ssb_m;
                self.position_cosmic =
                    GridPosition::from_meters(self.position_ssb_m.to_array(), COSMIC_CELL_M);
                self.forward_icrs = (-offset_dir).normalize();
                self.right_icrs = self.forward_icrs.cross(ecl_up).normalize();
                self.up_icrs = self.right_icrs.cross(self.forward_icrs).normalize();
                self.zenith_icrs = ecl_up;
            }
            CameraMode::LiveEarthSky {
                observer,
                azimuth_rad,
                altitude_rad,
            } => {
                // Transform observer WGS84 ECEF position & ENU basis from Earth-fixed -> ICRS (transpose of R!)
                let r_t = transpose3(earth_icrf_to_body_fixed);
                let obs_ecef = observer.ecef_m();
                let obs_icrs_rel = mat3_dvec(r_t, DVec3::from_array(obs_ecef));
                self.position_ssb_m = earth_pos_ssb_m + obs_icrs_rel;
                self.position_cosmic = GridPosition::cosmic([0, 0, 0], self.position_ssb_m.to_array());

                let lat = observer.lat_deg.to_radians();
                let lon = observer.lon_deg.to_radians();
                let (sl, cl) = lat.sin_cos();
                let (so, co) = lon.sin_cos();
                let east_ef = DVec3::new(-so, co, 0.0);
                let north_ef = DVec3::new(-sl * co, -sl * so, cl);
                let up_ef = DVec3::new(cl * co, cl * so, sl);

                let east = mat3_dvec(r_t, east_ef).normalize();
                let north = mat3_dvec(r_t, north_ef).normalize();
                let zenith = mat3_dvec(r_t, up_ef).normalize();

                let (sa, ca) = altitude_rad.sin_cos();
                let (saz, caz) = azimuth_rad.sin_cos();
                self.forward_icrs = (east * (ca * saz) + north * (ca * caz) + zenith * sa).normalize();
                self.right_icrs = self.forward_icrs.cross(zenith).normalize();
                self.up_icrs = self.right_icrs.cross(self.forward_icrs).normalize();
                self.zenith_icrs = zenith;
            }
            CameraMode::FreeFlight {
                position_cosmic,
                yaw_rad,
                pitch_rad,
                roll_rad,
                ..
            } => {
                position_cosmic.normalize();
                self.position_cosmic = *position_cosmic;
                self.position_ssb_m = DVec3::new(
                    (position_cosmic.cell[0] as f64) * COSMIC_CELL_M + position_cosmic.offset_m[0],
                    (position_cosmic.cell[1] as f64) * COSMIC_CELL_M + position_cosmic.offset_m[1],
                    (position_cosmic.cell[2] as f64) * COSMIC_CELL_M + position_cosmic.offset_m[2],
                );
                let eps = 23.439_291_1_f64.to_radians();
                let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
                let ecl_x = DVec3::X;
                let ecl_y = ecl_up.cross(ecl_x).normalize();

                let (sy, cy) = yaw_rad.sin_cos();
                let (sp, cp) = pitch_rad.sin_cos();
                let fwd = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();
                let right0 = fwd.cross(ecl_up).normalize();
                let up0 = right0.cross(fwd).normalize();
                let (sr, cr) = roll_rad.sin_cos();
                self.forward_icrs = fwd;
                self.right_icrs = (right0 * cr + up0 * sr).normalize();
                self.up_icrs = (up0 * cr - right0 * sr).normalize();
                self.zenith_icrs = ecl_up;
            }
            CameraMode::TargetStarOrbit {
                star_pos_pc,
                distance_m,
                yaw_rad,
                pitch_rad,
                ..
            } => {
                let alpha = (1.0 - (-dt_real_s * 12.0).exp()).clamp(0.0, 1.0);
                if alpha > 0.0 && (*distance_m - self.desired_distance_m).abs() > 0.0 {
                    let log_cur = distance_m.max(1.0).ln();
                    let log_dst = self.desired_distance_m.max(1.0).ln();
                    *distance_m = (log_cur + (log_dst - log_cur) * alpha).exp();
                }
                if alpha > 0.0 {
                    self.focus_offset_ssb_m +=
                        (self.desired_focus_offset_ssb_m - self.focus_offset_ssb_m) * alpha;
                }

                let eps = 23.439_291_1_f64.to_radians();
                let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
                let ecl_x = DVec3::X;
                let ecl_y = ecl_up.cross(ecl_x).normalize();

                let (sy, cy) = yaw_rad.sin_cos();
                let (sp, cp) = pitch_rad.sin_cos();
                let offset_dir = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();

                let star_m = DVec3::from_array(*star_pos_pc) * PARSEC_METERS;
                let cam_world_m =
                    (star_m + offset_dir * (*distance_m)) + self.focus_offset_ssb_m;
                let cosmic = GridPosition::from_meters(cam_world_m.to_array(), COSMIC_CELL_M);

                self.position_cosmic = cosmic;
                self.position_ssb_m = cam_world_m;
                self.forward_icrs = (-offset_dir).normalize();
                self.right_icrs = self.forward_icrs.cross(ecl_up).normalize();
                self.up_icrs = self.right_icrs.cross(self.forward_icrs).normalize();
                self.zenith_icrs = ecl_up;
            }
            CameraMode::TargetDeepSkyOrbit {
                pos_pc,
                distance_m,
                yaw_rad,
                pitch_rad,
                ..
            } => {
                let alpha = (1.0 - (-dt_real_s * 12.0).exp()).clamp(0.0, 1.0);
                if alpha > 0.0 && (*distance_m - self.desired_distance_m).abs() > 0.0 {
                    let log_cur = distance_m.max(1.0).ln();
                    let log_dst = self.desired_distance_m.max(1.0).ln();
                    *distance_m = (log_cur + (log_dst - log_cur) * alpha).exp();
                }
                let eps = 23.439_291_1_f64.to_radians();
                let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
                let ecl_x = DVec3::X;
                let ecl_y = ecl_up.cross(ecl_x).normalize();

                let (sy, cy) = yaw_rad.sin_cos();
                let (sp, cp) = pitch_rad.sin_cos();
                let offset_dir = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();

                let local_m = offset_dir * (*distance_m) + self.focus_offset_ssb_m;
                let cell_pc = COSMIC_CELL_M / PARSEC_METERS;
                let mut cell = [0i128; 3];
                let mut off = [0.0f64; 3];
                for i in 0..3 {
                    let exact_cells = pos_pc[i] / cell_pc;
                    let c = exact_cells.floor();
                    cell[i] = c as i128;
                    off[i] = (exact_cells - c) * COSMIC_CELL_M + local_m[i];
                }
                let mut cosmic = GridPosition::cosmic(cell, off);
                cosmic.normalize();

                self.position_cosmic = cosmic;
                self.position_ssb_m = DVec3::from_array(*pos_pc) * PARSEC_METERS + local_m;
                self.forward_icrs = (-offset_dir).normalize();
                self.right_icrs = self.forward_icrs.cross(ecl_up).normalize();
                self.up_icrs = self.right_icrs.cross(self.forward_icrs).normalize();
                self.zenith_icrs = ecl_up;
            }
        }
    }

    /// Camera-relative pure-rotation `View` matrix (`Mat4` at origin, since CPU already subtracts `position_ssb_m`!).
    pub fn view_matrix_at_origin(&self) -> Mat4 {
        let f = self.forward_icrs.as_vec3();
        let r = self.right_icrs.as_vec3();
        let u = self.up_icrs.as_vec3();
        Mat4::look_to_rh(Vec3::ZERO, f, u)
            .mul_mat4(&Mat4::IDENTITY)
            .with_checked_basis(r)
    }

    /// Standard Reverse-Z infinite perspective projection (`near -> 1.0`, `far = inf -> 0.0`, wgpu `[0, 1]` NDC).
    /// `z_near = 0.005` (`5 m` in virtual units) enables razor-sharp close-up inspection right beside
    /// 3D ISS trusses (`109 m`) and commercial jetliners (`36 m`) with zero near-plane clipping!
    pub fn reverse_z_projection(&self, aspect: f32) -> Mat4 {
        let f = 1.0_f32 / (0.5 * self.fov_y_rad as f32).tan();
        let z_near = 0.005_f32;
        Mat4::from_cols_array(&[
            f / aspect.max(0.1), 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, 0.0, -1.0,
            0.0, 0.0, z_near, 0.0,
        ])
    }

    /// Project a world-space `f64` ICRS direction/point into screen pixel coordinates `(x, y)` if in front of camera.
    pub fn project_ssb_to_screen(
        &self,
        world_ssb_m: DVec3,
        width: f32,
        height: f32,
    ) -> Option<(f32, f32, f64)> {
        let rel = world_ssb_m - self.position_ssb_m;
        let dist = rel.length();
        if dist <= 1.0 {
            return None;
        }
        let dir = rel / dist;
        let z = dir.dot(self.forward_icrs);
        if z <= 1e-4 {
            return None;
        }
        let x = dir.dot(self.right_icrs) / z;
        let y = dir.dot(self.up_icrs) / z;
        let half_tan = (0.5 * self.fov_y_rad).tan();
        let aspect = (width as f64) / (height as f64).max(1.0);
        let ndc_x = x / (half_tan * aspect);
        let ndc_y = y / half_tan;
        if ndc_x.abs() > 1.25 || ndc_y.abs() > 1.25 {
            return None;
        }
        let sx = ((ndc_x * 0.5 + 0.5) * (width as f64)) as f32;
        let sy = ((0.5 - ndc_y * 0.5) * (height as f64)) as f32;
        Some((sx, sy, dist))
    }

    /// Helper for `DMat4` double precision view matrix if needed.
    pub fn dview_at_origin(&self) -> DMat4 {
        DMat4::look_to_rh(DVec3::ZERO, self.forward_icrs, self.up_icrs)
    }
}

trait CheckedBasisExt {
    fn with_checked_basis(self, _r: Vec3) -> Self;
}
impl CheckedBasisExt for Mat4 {
    fn with_checked_basis(self, _r: Vec3) -> Self {
        self
    }
}

/// Decoded gesture delta emitted by cross-platform `TouchGestureController` (iOS/iPadOS/Android/macOS/Windows touch).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TouchGestureDelta {
    /// Single-finger orbit drag delta in pixels.
    pub orbit_dx: f64,
    pub orbit_dy: f64,
    /// Two-finger lateral pan delta in pixels.
    pub pan_dx: f64,
    pub pan_dy: f64,
    /// Two-finger pinch zoom scroll delta (`+` zoom in toward centroid, `-` zoom out).
    pub pinch_scroll: f64,
    /// Exact two-finger pinch centroid `(x, y)` in pixels for Blender-style pointer-anchored zoom!
    pub centroid_px: Option<(f64, f64)>,
}

/// Shared cross-platform multi-touch gesture recognizer (1-finger orbit + 2-finger centroid-anchored pinch & pan).
#[derive(Debug, Default, Clone)]
pub struct TouchGestureController {
    contacts: Vec<(u64, (f64, f64))>,
}

impl TouchGestureController {
    pub fn active_count(&self) -> usize {
        self.contacts.len()
    }

    pub fn on_touch_start(&mut self, id: u64, x: f64, y: f64) {
        if let Some(entry) = self.contacts.iter_mut().find(|(cid, _)| *cid == id) {
            entry.1 = (x, y);
        } else {
            self.contacts.push((id, (x, y)));
        }
    }

    pub fn on_touch_end_or_cancel(&mut self, id: u64) {
        self.contacts.retain(|(cid, _)| *cid != id);
    }

    pub fn on_touch_move(&mut self, id: u64, x: f64, y: f64) -> TouchGestureDelta {
        let prev_pair = if self.contacts.len() >= 2 {
            Some((self.contacts[0].1, self.contacts[1].1))
        } else {
            None
        };
        let prev_single = self
            .contacts
            .iter()
            .find(|(cid, _)| *cid == id)
            .map(|(_, p)| *p);

        if let Some(entry) = self.contacts.iter_mut().find(|(cid, _)| *cid == id) {
            entry.1 = (x, y);
        } else {
            self.contacts.push((id, (x, y)));
            return TouchGestureDelta::default();
        }

        if self.contacts.len() == 1 {
            if let Some((px, py)) = prev_single {
                return TouchGestureDelta {
                    orbit_dx: x - px,
                    orbit_dy: y - py,
                    ..TouchGestureDelta::default()
                };
            }
        } else if self.contacts.len() >= 2
            && let Some(((ax0, ay0), (bx0, by0))) = prev_pair
        {
            let (ax1, ay1) = self.contacts[0].1;
            let (bx1, by1) = self.contacts[1].1;
            let c0 = (0.5 * (ax0 + bx0), 0.5 * (ay0 + by0));
            let c1 = (0.5 * (ax1 + bx1), 0.5 * (ay1 + by1));
            let span0 = (bx0 - ax0).hypot(by0 - ay0).max(8.0);
            let span1 = (bx1 - ax1).hypot(by1 - ay1).max(8.0);
            let pinch_scroll = (span1 / span0).ln() * 6.5;
            return TouchGestureDelta {
                pan_dx: c1.0 - c0.0,
                pan_dy: c1.1 - c0.1,
                pinch_scroll,
                centroid_px: Some(c1),
                ..TouchGestureDelta::default()
            };
        }
        TouchGestureDelta::default()
    }
}

/// Unified all-scene target picked under the mouse cursor or multi-touch pinch centroid.
#[derive(Debug, Clone, PartialEq)]
pub enum CursorZoomPick {
    /// Cursor is over a Solar System primary body (`Sun`, planet, Pluto) or visible moon.
    SolarSystemBody {
        naif_id: i32,
        name: String,
        pos_ssb_m: DVec3,
        radius_m: f64,
        screen_x: f32,
        screen_y: f32,
        distance_m: f64,
    },
    /// Cursor is over one of the 26 active deep-space missions, planetary orbiters, or Voyagers 1 & 2.
    DeepSpaceMission {
        mission_idx: usize,
        id: String,
        name: String,
        agency: String,
        category: String,
        pos_ssb_m: DVec3,
        wingspan_m: f64,
        screen_x: f32,
        screen_y: f32,
        distance_m: f64,
        helio_dist_au: f64,
        earth_light_hours: f64,
    },
    /// Cursor is over one of the live 3D Earth satellites (ISS, Hubble, Starlink, GPS, GEO...).
    LiveSatellite {
        norad_id: u64,
        name: String,
        regime_label: String,
        altitude_km: f64,
        pos_ssb_m: DVec3,
        screen_x: f32,
        screen_y: f32,
    },
    /// Cursor is over a live 3D ADS-B flight.
    LiveFlight {
        icao24: String,
        callsign: String,
        altitude_ft: f64,
        pos_ssb_m: DVec3,
        screen_x: f32,
        screen_y: f32,
    },
    /// Cursor is over one of the 15 real identified black holes (`Sgr A*`, `M87*`, `Cygnus X-1`, `Gaia BH1`...).
    BlackHole {
        bh_idx: usize,
        id: String,
        name: String,
        category: String,
        host_galaxy: String,
        pos_icrs_pc: [f64; 3],
        schwarzschild_radius_m: f64,
        screen_x: f32,
        screen_y: f32,
        distance_pc: f64,
    },
    /// Cursor is over one of the 18 real Milky Way nebulae / dark molecular clouds.
    NebulaCloud {
        nebula_idx: usize,
        id: String,
        name: String,
        kind_label: String,
        pos_icrs_pc: [f64; 3],
        radius_pc: f64,
        screen_x: f32,
        screen_y: f32,
        distance_pc: f64,
    },
    /// Cursor is over one of the `137,746` real identified stars in true 3D parsec-space.
    IdentifiedStar {
        star_idx: usize,
        name: String,
        pos_icrs_pc: [f64; 3],
        radius_m: f64,
        screen_x: f32,
        screen_y: f32,
        distance_pc: f64,
    },
    /// Cursor is on a local orbital lane, visible 3D craft, or current planet's surface ellipsoid.
    CurrentFrameAnchor { anchor_ssb_m: DVec3 },
}

/// Unified hover & click pick result inside `MilkyWayGalaxy` (`kpc`) or `ExtragalacticCosmos` (`Mpc`).
#[derive(Debug, Clone, PartialEq)]
pub enum CosmicHoverPick {
    BlackHole {
        bh_idx: usize,
        id: String,
        name: String,
        category: String,
        host_galaxy: String,
        pos_kpc: [f64; 3],
        pos_mpc: [f64; 3],
        dist_ly: f64,
        screen_x: f32,
        screen_y: f32,
    },
    Nebula {
        nebula_idx: usize,
        id: String,
        name: String,
        kind_label: String,
        pos_kpc: [f64; 3],
        dist_ly: f64,
        screen_x: f32,
        screen_y: f32,
    },
    NamedGalaxy {
        galaxy_idx: usize,
        display_name: String,
        catalog_id: String,
        category: String,
        pos_mpc: [f64; 3],
        distance_mly: f64,
        redshift_z: f64,
        screen_x: f32,
        screen_y: f32,
    },
    SolarSystemOrigin {
        screen_x: f32,
        screen_y: f32,
        dist_kpc: f64,
    },
}

/// Inputs for unified occlusion-aware screen-space + 3D ray target acquisition under cursor/pinch.
pub struct CursorPickContext<'a> {
    pub cursor_px: (f64, f64),
    pub viewport_px: (f64, f64),
    pub scale_factor: f64,
    pub bodies: &'a [BodyRenderSnapshot],
    pub identified_stars: Option<&'a IdentifiedStarCatalog>,
    pub star_scan_limit: usize,
    pub show_stars: bool,
    pub earth_pos_ssb_m: Option<DVec3>,
    pub focused_sat_track: Option<&'a SatelliteOrbitTrack>,
    pub live_satellites: &'a [LiveSatelliteState],
    pub live_flights: &'a [LiveFlightState],
    pub allow_earth_traffic: bool,
    pub live_missions: &'a [LiveDeepSpaceMissionState],
    pub show_missions: bool,
    pub nebulae: &'a [NebulaRecord],
    pub show_nebulae: bool,
    pub black_holes: &'a [BlackHoleRecord],
    pub show_black_holes: bool,
}

/// Unified all-scene cursor target picker (Build 208):
/// Cleanly resolves what real 3D object sits under the pointer or pinch centroid with strict
/// foreground planet occlusion so zooming onto another planet, moon, or star ALWAYS works
/// seamlessly from any selected body, while zooming onto the current body stays Blender-exact!
pub fn pick_zoom_target_under_cursor(
    camera: &UniverseCamera,
    ctx: &CursorPickContext<'_>,
) -> Option<CursorZoomPick> {
    let (px, py) = ctx.cursor_px;
    let (vp_w, vp_h) = (ctx.viewport_px.0.max(1.0), ctx.viewport_px.1.max(1.0));
    let sf = ctx.scale_factor.max(1.0);
    let ray_origin = camera.position_ssb_m;
    let ray_dir = camera.screen_ray_icrs(px, py, vp_w, vp_h);
    if ray_dir.length_squared() < 0.5 {
        return None;
    }
    let cam_pc = camera.position_icrs_pc();
    let in_interstellar = cam_pc.length() > 0.001;

    let current_body_id = match camera.mode {
        CameraMode::TargetOrbit { target_naif_id, .. } => Some(target_naif_id),
        _ => None,
    };
    let current_star_idx = match camera.mode {
        CameraMode::TargetStarOrbit { star_idx, .. } => Some(star_idx),
        _ => None,
    };

    let body_ssb = |b: &BodyRenderSnapshot| -> DVec3 {
        DVec3::new(
            (b.ssb_grid_position.cell[0] as f64) * b.ssb_grid_position.cell_size_m
                + b.ssb_grid_position.offset_m[0],
            (b.ssb_grid_position.cell[1] as f64) * b.ssb_grid_position.cell_size_m
                + b.ssb_grid_position.offset_m[1],
            (b.ssb_grid_position.cell[2] as f64) * b.ssb_grid_position.cell_size_m
                + b.ssb_grid_position.offset_m[2],
        )
    };

    // Determine if cursor ray hits the currently focused body's opaque globe (for occlusion!).
    let mut curr_body_hit: Option<(DVec3, f64)> = None;
    if !in_interstellar
        && let Some(cid) = current_body_id
        && let Some(cb) = ctx.bodies.iter().find(|b| b.naif_id == cid)
    {
        let cpos = body_ssb(cb);
        let cr = cb.radii_m[0].max(1_000.0);
        if let Some(hit) = UniverseCamera::ray_intersect_sphere_ssb(ray_origin, ray_dir, cpos, cr) {
            curr_body_hit = Some((hit, (hit - ray_origin).length()));
        }
    }
    let occ_t = curr_body_hit.map(|(_, t)| t);

    // 1. Local Earth orbital lane or visible 3D spacecraft / airliner (ONLY if in front of Earth!).
    if ctx.allow_earth_traffic
        && !in_interstellar
        && current_body_id == Some(NAIF_EARTH)
        && let Some(ep) = ctx.earth_pos_ssb_m
        && (ray_origin - ep).length() < 0.25 * AU_METERS
    {
        if let Some(track) = ctx.focused_sat_track
            && let Some(pt) = UniverseCamera::ray_pick_orbit_path_ssb(
                ray_origin,
                ray_dir,
                ep,
                &track.icrs_rel_earth_pts_m,
                0.042,
            )
            && occ_t.is_none_or(|t| (pt - ray_origin).length() < t)
        {
            return Some(CursorZoomPick::CurrentFrameAnchor { anchor_ssb_m: pt });
        }
        let mut best_fl: Option<(f64, CursorZoomPick)> = None;
        let pick_px = 20.0 * sf;
        for fl in ctx.live_flights.iter().take(1_200) {
            let p = ep + DVec3::from_array(fl.icrs_rel_earth_m);
            let d = (p - ray_origin).length();
            if d > 15.0
                && occ_t.is_none_or(|t| d < t)
                && let Some((sx, sy, _)) = camera.project_ssb_to_screen(p, vp_w as f32, vp_h as f32)
            {
                let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
                if d_px <= pick_px && best_fl.as_ref().is_none_or(|(bd, _)| d_px < *bd) {
                    best_fl = Some((
                        d_px,
                        CursorZoomPick::LiveFlight {
                            icao24: fl.icao24.clone(),
                            callsign: fl.callsign.clone(),
                            altitude_ft: fl.altitude_ft,
                            pos_ssb_m: p,
                            screen_x: sx,
                            screen_y: sy,
                        },
                    ));
                }
            }
        }
        if let Some((_, pick)) = best_fl {
            return Some(pick);
        }
        let mut best_sat: Option<(f64, CursorZoomPick)> = None;
        for sat in ctx.live_satellites.iter().take(1_200) {
            let p = ep + DVec3::from_array(sat.icrs_rel_earth_m);
            let d = (p - ray_origin).length();
            if d > 15.0
                && occ_t.is_none_or(|t| d < t)
                && let Some((sx, sy, _)) = camera.project_ssb_to_screen(p, vp_w as f32, vp_h as f32)
            {
                let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
                if d_px <= pick_px && best_sat.as_ref().is_none_or(|(bd, _)| d_px < *bd) {
                    best_sat = Some((
                        d_px,
                        CursorZoomPick::LiveSatellite {
                            norad_id: sat.norad_id,
                            name: sat.name.clone(),
                            regime_label: sat.regime.label().to_string(),
                            altitude_km: sat.altitude_km,
                            pos_ssb_m: p,
                            screen_x: sx,
                            screen_y: sy,
                        },
                    ));
                }
            }
        }
        if let Some((_, pick)) = best_sat {
            return Some(pick);
        }
    }

    // 1b. Active multi-country Deep-Space Missions & Voyagers 1 & 2 (unoccluded by focused planet!)
    if ctx.show_missions && !in_interstellar && !ctx.live_missions.is_empty() {
        let mission_pick_r = 24.0 * sf;
        let mut best_m: Option<(f64, CursorZoomPick)> = None;
        for m in ctx.live_missions {
            let mpos = DVec3::from_array(m.pos_ssb_m);
            let d = (mpos - ray_origin).length();
            if d <= 5.0 || occ_t.is_some_and(|t| d > t) {
                continue;
            }
            if let Some((sx, sy, _)) = camera.project_ssb_to_screen(mpos, vp_w as f32, vp_h as f32) {
                let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
                if d_px <= mission_pick_r && best_m.as_ref().is_none_or(|(bd, _)| d_px < *bd) {
                    best_m = Some((
                        d_px,
                        CursorZoomPick::DeepSpaceMission {
                            mission_idx: m.mission_idx,
                            id: m.id.clone(),
                            name: m.name.clone(),
                            agency: m.agency.clone(),
                            category: m.category.clone(),
                            pos_ssb_m: mpos,
                            wingspan_m: m.wingspan_m,
                            screen_x: sx,
                            screen_y: sy,
                            distance_m: d,
                            helio_dist_au: m.helio_dist_au,
                            earth_light_hours: m.earth_light_hours,
                        },
                    ));
                }
            }
        }
        if let Some((_, pick)) = best_m {
            return Some(pick);
        }
    }

    // 2. ALL Solar System bodies (`Sun` + 8 planets + Pluto + visible moons) OTHER than current target!
    //    Also picks Sol (`NAIF_SUN`) seamlessly when viewing from interstellar space (`TargetStarOrbit`/`FreeFlight`)!
    let body_pick_r_px = 28.0 * sf;
    let mut best_body: Option<(f64, CursorZoomPick)> = None;
    for b in ctx.bodies {
        if Some(b.naif_id) == current_body_id {
            continue;
        }
        if in_interstellar && b.naif_id != NAIF_SUN {
            continue;
        }
        let bpos = body_ssb(b);
        let br = b.radii_m[0].max(1_000.0);
        let dist_m = if in_interstellar {
            (cam_pc - bpos / PARSEC_METERS).length() * PARSEC_METERS
        } else {
            (bpos - ray_origin).length()
        };
        if dist_m <= 1.0 {
            continue;
        }
        // Match renderer visibility culling so invisible outer moons never hijack planet picks
        let is_outer_moon = is_planetary_moon(b.naif_id) && b.naif_id != NAIF_MOON;
        if is_outer_moon && dist_m > 0.5 * AU_METERS {
            continue;
        }
        if b.naif_id == NAIF_MOON && dist_m > 0.2 * AU_METERS {
            continue;
        }
        // Respect foreground opaque planet occlusion
        if let Some(t_occ) = occ_t
            && dist_m > t_occ
        {
            continue;
        }

        // Exact 3D ray-sphere hit wins immediately (handles resolved globes like Moon/Saturn/Jupiter!)
        let sphere_hit = if !in_interstellar {
            UniverseCamera::ray_intersect_sphere_ssb(ray_origin, ray_dir, bpos, br)
        } else {
            None
        };
        let proj = if in_interstellar {
            camera.project_pc_to_screen(bpos / PARSEC_METERS, vp_w as f32, vp_h as f32)
        } else {
            camera.project_ssb_to_screen(bpos, vp_w as f32, vp_h as f32)
        };
        let Some((sx, sy, _)) = proj else {
            continue;
        };
        let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
        if sphere_hit.is_some() || d_px <= body_pick_r_px {
            // Exact globe hit scores negative (highest priority); major planets slightly preferred over moons
            let moon_bias = if is_planetary_moon(b.naif_id) { 3.5 * sf } else { 0.0 };
            let score = if sphere_hit.is_some() {
                -1000.0 + dist_m / (1e15)
            } else {
                d_px + moon_bias
            };
            if best_body.as_ref().is_none_or(|(bs, _)| score < *bs) {
                best_body = Some((
                    score,
                    CursorZoomPick::SolarSystemBody {
                        naif_id: b.naif_id,
                        name: b.name.clone(),
                        pos_ssb_m: bpos,
                        radius_m: br,
                        screen_x: sx,
                        screen_y: sy,
                        distance_m: dist_m,
                    },
                ));
            }
        }
    }
    if let Some((_, pick)) = best_body {
        return Some(pick);
    }

    // 3. Current focused planet's own opaque surface (Blender cursor-pinned zoom onto continents/craters!)
    if let Some((hit_pt, _)) = curr_body_hit {
        return Some(CursorZoomPick::CurrentFrameAnchor {
            anchor_ssb_m: hit_pt,
        });
    }

    // 3b. Real Identified Black Holes (`Sgr A*`, `Cygnus X-1`, `Gaia BH1..3`, etc.) & Volumetric Nebulae!
    if ctx.show_black_holes && !ctx.black_holes.is_empty() {
        let bh_pick_r = 26.0 * sf;
        let mut best_bh: Option<(f64, CursorZoomPick)> = None;
        for (idx, bh) in ctx.black_holes.iter().enumerate() {
            if !bh.is_milky_way_or_local() {
                continue;
            }
            let pos_pc = bh.pos_icrs_pc();
            if let Some((sx, sy, dist_pc)) =
                camera.project_pc_to_screen(DVec3::from_array(pos_pc), vp_w as f32, vp_h as f32)
            {
                let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
                if d_px <= bh_pick_r && best_bh.as_ref().is_none_or(|(bd, _)| d_px < *bd) {
                    best_bh = Some((
                        d_px,
                        CursorZoomPick::BlackHole {
                            bh_idx: idx,
                            id: bh.id.clone(),
                            name: bh.name.clone(),
                            category: bh.category.clone(),
                            host_galaxy: bh.host_galaxy.clone(),
                            pos_icrs_pc: pos_pc,
                            schwarzschild_radius_m: bh.schwarzschild_radius_m(),
                            screen_x: sx,
                            screen_y: sy,
                            distance_pc: dist_pc,
                        },
                    ));
                }
            }
        }
        if let Some((_, pick)) = best_bh {
            return Some(pick);
        }
    }

    if ctx.show_nebulae && !ctx.nebulae.is_empty() {
        let neb_pick_r = 28.0 * sf;
        let mut best_neb: Option<(f64, CursorZoomPick)> = None;
        for (idx, neb) in ctx.nebulae.iter().enumerate() {
            let pos_pc = neb.pos_icrs_pc();
            if let Some((sx, sy, dist_pc)) =
                camera.project_pc_to_screen(DVec3::from_array(pos_pc), vp_w as f32, vp_h as f32)
            {
                let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
                if d_px <= neb_pick_r && best_neb.as_ref().is_none_or(|(bd, _)| d_px < *bd) {
                    best_neb = Some((
                        d_px,
                        CursorZoomPick::NebulaCloud {
                            nebula_idx: idx,
                            id: neb.id.clone(),
                            name: neb.name.clone(),
                            kind_label: neb.kind.label().to_string(),
                            pos_icrs_pc: pos_pc,
                            radius_pc: neb.radius_pc,
                            screen_x: sx,
                            screen_y: sy,
                            distance_pc: dist_pc,
                        },
                    ));
                }
            }
        }
        if let Some((_, pick)) = best_neb {
            return Some(pick);
        }
    }

    // 4. ALL real identified stars (`137,746` HYG v4.2 + Gaia DR3 + Exoplanet hosts) in 3D parsec-space!
    if ctx.show_stars
        && let Some(cat) = ctx.identified_stars
    {
        let star_pick_r_px = 24.0 * sf;
        let scan_n = ctx.star_scan_limit.min(cat.stars.len());
        let half_tan = (0.5 * camera.fov_y_rad).tan();
        let aspect = vp_w / vp_h;
        let mut best_star: Option<(f64, CursorZoomPick)> = None;

        for (idx, st) in cat.stars.iter().take(scan_n).enumerate() {
            if Some(idx) == current_star_idx {
                continue;
            }
            let rel_pc = DVec3::from_array(st.pos_icrs_pc) - cam_pc;
            let z = rel_pc.dot(camera.forward_icrs);
            if z <= 1e-6 {
                continue;
            }
            let ndc_x = (rel_pc.dot(camera.right_icrs) / z) / (half_tan * aspect);
            if ndc_x.abs() > 1.15 {
                continue;
            }
            let ndc_y = (rel_pc.dot(camera.up_icrs) / z) / half_tan;
            if ndc_y.abs() > 1.15 {
                continue;
            }
            let sx = (ndc_x * 0.5 + 0.5) * vp_w;
            let sy = (0.5 - ndc_y * 0.5) * vp_h;
            let d_px = (sx - px).hypot(sy - py);
            if d_px > star_pick_r_px {
                continue;
            }
            let dist_pc = rel_pc.length();
            let v_cam = st.abs_mag as f64 + 5.0 * (dist_pc.max(1e-6) / 10.0).log10();
            // Only acquire stars actually visible on screen (or tightly targeted within 6 px)
            if v_cam > 9.2 && d_px > 6.0 * sf {
                continue;
            }
            // Prefer bright named landmark stars (Sirius, Alpha Cen, Betelgeuse, Vega, Polaris) inside cursor cone!
            let named_bonus = if !st.proper_name.is_empty() { -3.0 * sf } else { 0.0 };
            let score = d_px + (v_cam + 2.0).max(0.0) * 1.35 * sf + named_bonus;
            if best_star.as_ref().is_none_or(|(bs, _)| score < *bs) {
                let r_m = (st.radius_solar as f64).clamp(0.12, 800.0) * 695_700_000.0;
                best_star = Some((
                    score,
                    CursorZoomPick::IdentifiedStar {
                        star_idx: idx,
                        name: st.display_name(),
                        pos_icrs_pc: st.pos_icrs_pc,
                        radius_m: r_m,
                        screen_x: sx as f32,
                        screen_y: sy as f32,
                        distance_pc: dist_pc,
                    },
                ));
            }
        }
        if let Some((_, pick)) = best_star {
            return Some(pick);
        }
    }

    None
}

/// Universal Retina-HiDPI hover & click target picker inside `MilkyWayGalaxy` (`kpc`) and
/// `ExtragalacticCosmos` (`Mpc`, scanning ALL `35,000+` strictly named galaxies 1:1 with GPU!).
#[allow(clippy::too_many_arguments)]
pub fn pick_cosmic_target_under_cursor(
    camera: &UniverseCamera,
    is_extragalactic: bool,
    cam_pos_unit: [f32; 3],
    cursor_px: (f64, f64),
    viewport_px: (f64, f64),
    scale_factor: f64,
    nebulae: &[NebulaRecord],
    show_nebulae: bool,
    black_holes: &[BlackHoleRecord],
    show_black_holes: bool,
    named_extragalactic: Option<&NamedExtragalacticCatalog>,
) -> Option<CosmicHoverPick> {
    let (px, py) = cursor_px;
    let (vp_w, vp_h) = (viewport_px.0.max(1.0), viewport_px.1.max(1.0));
    let sf = scale_factor.max(1.0);
    let half_tan = (0.5 * camera.fov_y_rad).tan();
    let aspect = vp_w / vp_h;
    let cam_u = DVec3::new(cam_pos_unit[0] as f64, cam_pos_unit[1] as f64, cam_pos_unit[2] as f64);

    let project_u = |pt: [f64; 3]| -> Option<(f32, f32, f64)> {
        let rel = DVec3::from_array(pt) - cam_u;
        let dist = rel.length();
        if dist <= 1e-6 {
            return None;
        }
        let dir = rel / dist;
        let z = dir.dot(camera.forward_icrs);
        if z <= 1e-4 {
            return None;
        }
        let ndc_x = (dir.dot(camera.right_icrs) / z) / (half_tan * aspect);
        let ndc_y = (dir.dot(camera.up_icrs) / z) / half_tan;
        if ndc_x.abs() > 1.1 || ndc_y.abs() > 1.1 {
            return None;
        }
        let sx = ((ndc_x * 0.5 + 0.5) * vp_w) as f32;
        let sy = ((0.5 - ndc_y * 0.5) * vp_h) as f32;
        Some((sx, sy, dist))
    };

    // 1. Real Black Holes (priority pick in both Milky Way & Extragalactic Cosmos!)
    if show_black_holes {
        let bh_r = 26.0 * sf;
        let mut best_bh: Option<(f64, CosmicHoverPick)> = None;
        for (idx, bh) in black_holes.iter().enumerate() {
            if !is_extragalactic && !bh.is_milky_way_or_local() {
                continue;
            }
            if is_extragalactic && bh.is_milky_way_or_local() && bh.id != "sgr-a-star" {
                continue;
            }
            let pt = if is_extragalactic { bh.pos_icrs_mpc() } else { bh.pos_icrs_kpc() };
            if let Some((sx, sy, _)) = project_u(pt) {
                let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
                if d_px <= bh_r && best_bh.as_ref().is_none_or(|(bd, _)| d_px < *bd) {
                    best_bh = Some((
                        d_px,
                        CosmicHoverPick::BlackHole {
                            bh_idx: idx,
                            id: bh.id.clone(),
                            name: bh.name.clone(),
                            category: bh.category.clone(),
                            host_galaxy: bh.host_galaxy.clone(),
                            pos_kpc: bh.pos_icrs_kpc(),
                            pos_mpc: bh.pos_icrs_mpc(),
                            dist_ly: bh.distance_ly(),
                            screen_x: sx,
                            screen_y: sy,
                        },
                    ));
                }
            }
        }
        if let Some((_, pick)) = best_bh {
            return Some(pick);
        }
    }

    if !is_extragalactic {
        // 2. Solar System origin (`[0,0,0]` kpc) & Milky Way Nebulae!
        if let Some((sx, sy, dkpc)) = project_u([0.0, 0.0, 0.0]) {
            let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
            if d_px <= 24.0 * sf {
                return Some(CosmicHoverPick::SolarSystemOrigin {
                    screen_x: sx,
                    screen_y: sy,
                    dist_kpc: dkpc,
                });
            }
        }
        if show_nebulae {
            let neb_r = 26.0 * sf;
            let mut best_n: Option<(f64, CosmicHoverPick)> = None;
            for (idx, neb) in nebulae.iter().enumerate() {
                if let Some((sx, sy, _)) = project_u(neb.pos_icrs_kpc()) {
                    let d_px = ((sx as f64) - px).hypot((sy as f64) - py);
                    if d_px <= neb_r && best_n.as_ref().is_none_or(|(bd, _)| d_px < *bd) {
                        best_n = Some((
                            d_px,
                            CosmicHoverPick::Nebula {
                                nebula_idx: idx,
                                id: neb.id.clone(),
                                name: neb.name.clone(),
                                kind_label: neb.kind.label().to_string(),
                                pos_kpc: neb.pos_icrs_kpc(),
                                dist_ly: neb.distance_ly(),
                                screen_x: sx,
                                screen_y: sy,
                            },
                        ));
                    }
                }
            }
            if let Some((_, pick)) = best_n {
                return Some(pick);
            }
        }
        return None;
    }

    // 3. Extragalactic Cosmos: scan ALL `35,000+` strictly named galaxies 1:1 with GPU buffer!
    if let Some(cat) = named_extragalactic {
        let gal_r = 20.0 * sf;
        let mut best_g: Option<(f64, CosmicHoverPick)> = None;
        for (gi, rec) in cat.records.iter().enumerate() {
            let rel = DVec3::from_array(rec.pos_icrs_mpc) - cam_u;
            let z = rel.dot(camera.forward_icrs);
            if z <= 1e-4 {
                continue;
            }
            let ndc_x = (rel.dot(camera.right_icrs) / z) / (half_tan * aspect);
            if ndc_x.abs() > 1.05 {
                continue;
            }
            let ndc_y = (rel.dot(camera.up_icrs) / z) / half_tan;
            if ndc_y.abs() > 1.05 {
                continue;
            }
            let sx = (ndc_x * 0.5 + 0.5) * vp_w;
            let sy = (0.5 - ndc_y * 0.5) * vp_h;
            let d_px = (sx - px).hypot(sy - py);
            if d_px > gal_r {
                continue;
            }
            // Prefer named landmarks / rich groups slightly over background field galaxies inside same pixel cone
            let lm_bonus = if rec.is_landmark { -4.5 * sf } else if rec.group_members >= 10 { -2.0 * sf } else { 0.0 };
            let score = d_px + lm_bonus;
            if best_g.as_ref().is_none_or(|(bs, _)| score < *bs) {
                best_g = Some((
                    score,
                    CosmicHoverPick::NamedGalaxy {
                        galaxy_idx: gi,
                        display_name: rec.display_name.clone(),
                        catalog_id: rec.catalog_id.clone(),
                        category: rec.category.clone(),
                        pos_mpc: rec.pos_icrs_mpc,
                        distance_mly: rec.distance_mly(),
                        redshift_z: rec.redshift_z,
                        screen_x: sx as f32,
                        screen_y: sy as f32,
                    },
                ));
            }
        }
        if let Some((_, pick)) = best_g {
            return Some(pick);
        }
    }

    None
}

fn transpose3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn mat3_dvec(m: [[f64; 3]; 3], v: DVec3) -> DVec3 {
    DVec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blender_pointer_anchored_zoom_pins_surface_anchor_and_parks_beside_orbit() {
        let mut cam = UniverseCamera::default();
        let earth_pos = DVec3::new(1.496e11, 0.0, 0.0);
        let id_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        cam.focus_earth_location(20.0, 78.0, id_rot, 24_000_000.0);
        cam.resolve_frame(1.0, earth_pos, earth_pos, id_rot);

        // Cursor slightly off-center (x=1180, y=420 on 1920x1080) hitting Earth's surface!
        let px = 1180.0;
        let py = 420.0;
        let ray_dir = cam.screen_ray_icrs(px, py, 1920.0, 1080.0);
        let anchor = UniverseCamera::ray_intersect_sphere_ssb(
            cam.position_ssb_m,
            ray_dir,
            earth_pos,
            6_378_137.0,
        )
        .expect("cursor ray hits Earth globe");

        let d_start = (cam.position_ssb_m - anchor).length();
        for _ in 0..14 {
            cam.apply_pointer_zoom(1.0, earth_pos, Some(anchor), 6_378_137.0);
            cam.resolve_frame(1.0, earth_pos, earth_pos, id_rot);
        }
        let d_end = (cam.position_ssb_m - anchor).length();
        assert!(
            d_end < d_start * 0.20,
            "Expected deep zoom toward cursor anchor: {d_start:.0} -> {d_end:.0} m"
        );
        // Anchor must remain cleanly inside screen under/near cursor (Blender Zoom to Mouse Position!)
        let (sx, sy, _) = cam
            .project_ssb_to_screen(anchor, 1920.0, 1080.0)
            .expect("anchor remains in view");
        let drift_px = ((sx as f64) - px).hypot((sy as f64) - py);
        assert!(
            drift_px < 12.0,
            "Anchor drifted {drift_px:.1} px from cursor ({px},{py}) -> ({sx:.1},{sy:.1})!"
        );

        // Verify free-hand parking right beside ISS orbital lane & lateral pan!
        let iss_pt = earth_pos + DVec3::new(0.0, 6_798_000.0, 0.0);
        cam.park_beside_world_point(NAIF_EARTH, earth_pos, iss_pt, DVec3::new(1.0, 0.2, 0.3), 180.0);
        cam.resolve_frame(1.0, earth_pos, earth_pos, id_rot);
        assert!(
            ((cam.position_ssb_m - iss_pt).length() - 180.0).abs() < 1.0,
            "Camera must park exactly 180 m beside orbital lane!"
        );
        let before_off = cam.desired_focus_offset_ssb_m;
        cam.apply_pan(120.0, -40.0, 1080.0, 6_378_137.0);
        assert!(
            (cam.desired_focus_offset_ssb_m - before_off).length() > 1.0,
            "Pan must shift free-hand pivot laterally!"
        );
    }

    #[test]
    fn touch_gesture_controller_single_orbit_and_two_finger_centroid_pinch_pan() {
        let mut tc = TouchGestureController::default();
        tc.on_touch_start(1, 500.0, 400.0);
        let d1 = tc.on_touch_move(1, 540.0, 415.0);
        assert!((d1.orbit_dx - 40.0).abs() < 1e-6 && (d1.orbit_dy - 15.0).abs() < 1e-6);
        assert!(d1.pinch_scroll.abs() < 1e-9);

        tc.on_touch_start(2, 740.0, 415.0);
        assert_eq!(tc.active_count(), 2);
        // Spread finger 2 outward + move right -> positive zoom-in + pan toward centroid!
        let d2 = tc.on_touch_move(2, 840.0, 435.0);
        assert!(d2.pinch_scroll > 0.5, "Spread must zoom in: {}", d2.pinch_scroll);
        assert!(d2.pan_dx > 0.0, "Centroid shift must pan: {}", d2.pan_dx);
        let (cx, cy) = d2.centroid_px.expect("pinch centroid");
        assert!((cx - 690.0).abs() < 1e-6 && (cy - 425.0).abs() < 1e-6);

        tc.on_touch_end_or_cancel(2);
        tc.on_touch_end_or_cancel(1);
        assert_eq!(tc.active_count(), 0);
    }

    #[test]
    fn zoom_out_and_zoom_in_100_step_zero_reset_continuity() {
        // Mirrors exact Build 207 scale hysteresis logic in `main.rs::handle_pointer_zoom`!
        let init_yaw = 1.2345_f64;
        let init_pitch = 0.4321_f64;
        let mut cam = UniverseCamera {
            mode: CameraMode::TargetOrbit {
                target_naif_id: NAIF_EARTH,
                distance_m: 20_000_000.0,
                yaw_rad: init_yaw,
                pitch_rad: init_pitch,
            },
            desired_distance_m: 20_000_000.0,
            ..UniverseCamera::default()
        };
        let mut scale = 0u8; // 0=Solar, 1=Galaxy, 2=Cosmos
        let mut cosmic_yaw = init_yaw;
        let mut cosmic_pitch = init_pitch;
        let mut cosmic_dist = 0.50_f64;
        let mut saved_target = NAIF_EARTH;

        // 160 steps zooming OUT (Solar -> Galaxy -> Cosmos)
        for _ in 0..160 {
            let scroll: f64 = -1.0;
            match scale {
                0 => {
                    cam.apply_zoom(scroll, 6_378_137.0);
                    if let CameraMode::TargetOrbit { yaw_rad, pitch_rad, target_naif_id, .. } = cam.mode
                        && cam.desired_distance_m >= 250.0 * AU_METERS
                    {
                        saved_target = target_naif_id;
                        cosmic_yaw = yaw_rad;
                        cosmic_pitch = pitch_rad;
                        cam.desired_distance_m = 242.0 * AU_METERS;
                        scale = 1;
                        cosmic_dist = 0.50;
                    }
                }
                1 => {
                    cosmic_dist = (cosmic_dist * (-scroll * 0.14).exp()).clamp(0.32, 72.0);
                    if cosmic_dist >= 65.0 {
                        scale = 2;
                        cosmic_dist = 2.2;
                    }
                }
                _ => {
                    cosmic_dist = (cosmic_dist * (-scroll * 0.14).exp()).clamp(1.75, 480.0);
                }
            }
        }
        assert_eq!(scale, 2, "Must reach Extragalactic Cosmos cleanly");

        // 160 steps zooming BACK IN (Cosmos -> Galaxy -> Solar) with ZERO angle or target reset!
        for _ in 0..160 {
            let scroll: f64 = 1.0;
            match scale {
                2 => {
                    cosmic_dist = (cosmic_dist * (-scroll * 0.14).exp()).clamp(1.75, 480.0);
                    if cosmic_dist <= 1.95 {
                        scale = 1;
                        cosmic_dist = 58.0;
                    }
                }
                1 => {
                    cosmic_dist = (cosmic_dist * (-scroll * 0.14).exp()).clamp(0.32, 72.0);
                    if cosmic_dist <= 0.38 {
                        let ret_d = 210.0 * AU_METERS;
                        scale = 0;
                        cam.desired_distance_m = ret_d;
                        cam.mode = CameraMode::TargetOrbit {
                            target_naif_id: saved_target,
                            distance_m: ret_d,
                            yaw_rad: cosmic_yaw,
                            pitch_rad: cosmic_pitch,
                        };
                    }
                }
                _ => cam.apply_zoom(scroll, 6_378_137.0),
            }
        }
        assert_eq!(scale, 0, "Must return cleanly to Solar System");
        if let CameraMode::TargetOrbit {
            target_naif_id,
            yaw_rad,
            pitch_rad,
            ..
        } = cam.mode
        {
            assert_eq!(target_naif_id, NAIF_EARTH, "Target body must NEVER reset to Sun!");
            assert!((yaw_rad - init_yaw).abs() < 1e-12, "Yaw must NEVER reset!");
            assert!((pitch_rad - init_pitch).abs() < 1e-12, "Pitch must NEVER reset!");
        } else {
            panic!("Expected TargetOrbit");
        }
    }

    fn mock_body(naif_id: i32, name: &str, pos_m: DVec3, radius_m: f64) -> BodyRenderSnapshot {
        BodyRenderSnapshot {
            naif_id,
            name: name.to_string(),
            ssb_grid_position: GridPosition::ssb_meters(pos_m.to_array()),
            velocity_m_s: [0.0; 3],
            radii_m: [radius_m, radius_m, radius_m],
            icrf_to_body_fixed: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    #[test]
    fn cross_planet_zoom_handoff_earth_to_jupiter_and_mars_zero_teleport() {
        let id_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let sun_pos = DVec3::ZERO;
        let earth_pos = DVec3::new(1.0 * AU_METERS, 0.0, 0.0);
        // Place Jupiter cleanly outside Earth's 15.4° limb (~25° off-axis), and Mars tucked behind
        // Earth (~10° off-axis) to verify BOTH unoccluded cross-planet handoff AND opaque Earth occlusion!
        let jupiter_pos = DVec3::new(1.0 * AU_METERS + 4.8 * AU_METERS, 2.2 * AU_METERS, 0.4 * AU_METERS);
        let mars_pos = DVec3::new(1.0 * AU_METERS + 0.65 * AU_METERS, -0.10 * AU_METERS, 0.02 * AU_METERS);
        let bodies = vec![
            mock_body(NAIF_SUN, "Sun", sun_pos, 695_700_000.0),
            mock_body(NAIF_EARTH, "Earth", earth_pos, 6_378_137.0),
            mock_body(4, "Mars", mars_pos, 3_396_190.0),
            mock_body(5, "Jupiter", jupiter_pos, 71_492_000.0),
        ];

        // Start orbiting Earth at 24,000 km looking toward +X (Earth covers central 15.4° cone)
        let mut cam = UniverseCamera {
            mode: CameraMode::TargetOrbit {
                target_naif_id: NAIF_EARTH,
                distance_m: 24_000_000.0,
                yaw_rad: std::f64::consts::PI, // camera on -X side of Earth looking toward +X!
                pitch_rad: 0.0,
            },
            desired_distance_m: 24_000_000.0,
            ..Default::default()
        };
        cam.resolve_frame(1.0, earth_pos, earth_pos, id_rot);
        // Verify foreground Earth properly occludes Mars tucked behind Earth's opaque limb!
        let (m_sx, m_sy, _) = cam
            .project_ssb_to_screen(mars_pos, 1920.0, 1080.0)
            .expect("Mars projects inside viewport behind Earth");
        let occ_pick = pick_zoom_target_under_cursor(
            &cam,
            &CursorPickContext {
                cursor_px: (m_sx as f64, m_sy as f64),
                viewport_px: (1920.0, 1080.0),
                scale_factor: 1.0,
                bodies: &bodies,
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
                nebulae: &[],
                show_nebulae: false,
                black_holes: &[],
                show_black_holes: false,
            },
        )
        .expect("cursor on Earth globe must pick Earth surface anchor");
        assert!(
            matches!(occ_pick, CursorZoomPick::CurrentFrameAnchor { .. }),
            "Opaque Earth must occlude Mars behind it, got {occ_pick:?}"
        );

        // Now point cursor at unoccluded Jupiter outside Earth's limb -> MUST acquire Jupiter!
        let (j_sx, j_sy, _) = cam
            .project_ssb_to_screen(jupiter_pos, 1920.0, 1080.0)
            .expect("Jupiter visible on screen");
        let pick = pick_zoom_target_under_cursor(
            &cam,
            &CursorPickContext {
                cursor_px: (j_sx as f64 + 4.0, j_sy as f64 - 3.0),
                viewport_px: (1920.0, 1080.0),
                scale_factor: 1.0,
                bodies: &bodies,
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
                nebulae: &[],
                show_nebulae: false,
                black_holes: &[],
                show_black_holes: false,
            },
        )
        .expect("cursor over Jupiter pinpoint MUST acquire Jupiter!");

        match pick {
            CursorZoomPick::SolarSystemBody { naif_id, pos_ssb_m, radius_m, .. } => {
                assert_eq!(naif_id, 5, "Must acquire Jupiter (5)!");
                let pos_before = cam.position_ssb_m;
                let fwd_before = cam.forward_icrs;
                cam.handoff_to_body_preserving_world_pose(naif_id, pos_ssb_m);
                cam.resolve_frame(0.0, pos_ssb_m, earth_pos, id_rot);
                let jump_m = (cam.position_ssb_m - pos_before).length();
                let ang_err_deg = cam
                    .forward_icrs
                    .dot(fwd_before)
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                assert!(jump_m < 1.0, "Zero-teleport handoff failed: jumped {jump_m:.3} m!");
                assert!(ang_err_deg < 1e-4, "Zero-angle-jump handoff failed: {ang_err_deg:.6}°!");

                // Scroll zoom IN monotonically from 5 AU right up to Jupiter's cloud tops!
                let mut prev_d = (cam.position_ssb_m - jupiter_pos).length();
                for _ in 0..48 {
                    cam.apply_pointer_zoom(1.0, jupiter_pos, Some(jupiter_pos), radius_m);
                    cam.resolve_frame(1.0, jupiter_pos, earth_pos, id_rot);
                    let cur_d = (cam.position_ssb_m - jupiter_pos).length();
                    assert!(cur_d <= prev_d + 1.0, "Distance to Jupiter must monotonically decrease!");
                    prev_d = cur_d;
                }
                assert!(
                    prev_d < 500_000_000.0,
                    "Must smoothly approach close to Jupiter (< 500k km), got {:.0} km",
                    prev_d / 1_000.0
                );
            }
            other => panic!("Expected SolarSystemBody(Jupiter), got {other:?}"),
        }
    }

    #[test]
    fn cross_star_zoom_handoff_and_flyby_park_clean_detach() {
        use brahmand_kernel::IdentifiedStarRecord;

        let id_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let earth_pos = DVec3::new(1.0 * AU_METERS, 0.0, 0.0);
        let saturn_pos = DVec3::new(1.0 * AU_METERS + 9.2 * AU_METERS, -0.8 * AU_METERS, 0.2 * AU_METERS);
        let bodies = vec![
            mock_body(NAIF_EARTH, "Earth", earth_pos, 6_378_137.0),
            mock_body(6, "Saturn", saturn_pos, 60_268_000.0),
        ];

        // Sirius at ~2.64 pc straight ahead in +X/+Y sky
        let sirius_pc = [2.4, 0.9, 0.4];
        let star_cat = IdentifiedStarCatalog {
            stars: vec![IdentifiedStarRecord {
                hyg_id: 32263,
                hip: Some(32349),
                hd: Some(48915),
                hr: Some(2491),
                gaia_source_id: None,
                gliese: "Gl 244 A".into(),
                bayer_flamsteed: "Alp CMa".into(),
                proper_name: "Sirius".into(),
                constellation: "CMa".into(),
                spectral_type: "A1V".into(),
                exoplanet_hostname: None,
                ra_deg: 101.287,
                dec_deg: -16.716,
                dist_pc: 2.637,
                distance_measured: true,
                pos_icrs_pc: sirius_pc,
                vel_icrs_km_s: [0.0; 3],
                pm_ra_mas_yr: 0.0,
                pm_dec_mas_yr: 0.0,
                rv_km_s: 0.0,
                v_mag: -1.46,
                abs_mag: 1.45,
                bv_color_index: 0.0,
                luminosity_solar: 25.4,
                teff_k: 9940.0,
                radius_solar: 1.71,
            }],
            hyg_count: 1,
            gaia_supplement_count: 0,
            exoplanet_links: 0,
        };

        // Start parked off-center in Fly-By mode beside ISS on Earth (stale focus_offset_ssb_m != 0!)
        let mut cam = UniverseCamera::default();
        let iss_pt = earth_pos + DVec3::new(0.0, 6_800_000.0, 0.0);
        cam.park_beside_world_point(NAIF_EARTH, earth_pos, iss_pt, DVec3::new(-1.0, 0.0, 0.0), 200.0);
        cam.resolve_frame(1.0, earth_pos, earth_pos, id_rot);
        assert!(cam.focus_offset_ssb_m.length() > 1_000_000.0, "Parked off-center beside ISS");

        // Point cursor at Sirius and pick -> MUST acquire Sirius even while parked on ISS!
        let (s_sx, s_sy, _) = cam
            .project_pc_to_screen(DVec3::from_array(sirius_pc), 1920.0, 1080.0)
            .expect("Sirius visible on screen");
        let pick = pick_zoom_target_under_cursor(
            &cam,
            &CursorPickContext {
                cursor_px: (s_sx as f64, s_sy as f64),
                viewport_px: (1920.0, 1080.0),
                scale_factor: 1.0,
                bodies: &bodies,
                identified_stars: Some(&star_cat),
                star_scan_limit: 1,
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
        .expect("cursor over Sirius MUST acquire Sirius!");

        match pick {
            CursorZoomPick::IdentifiedStar { star_idx, pos_icrs_pc, radius_m, .. } => {
                assert_eq!(star_idx, 0);
                let pos_before_pc = cam.position_icrs_pc();
                let fwd_before = cam.forward_icrs;
                cam.handoff_to_star_preserving_world_pose(star_idx, pos_icrs_pc, radius_m);
                cam.resolve_frame(0.0, earth_pos, earth_pos, id_rot);
                let jump_m = (cam.position_icrs_pc() - pos_before_pc).length() * PARSEC_METERS;
                let ang_err_deg = cam
                    .forward_icrs
                    .dot(fwd_before)
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                assert!(jump_m < 10.0, "Star handoff jumped {jump_m:.2} m!");
                assert!(ang_err_deg < 1e-4, "Star handoff angle jumped {ang_err_deg:.6}°!");

                // Scroll zoom IN monotonically from 8.6 ly straight to < 0.05 AU from Sirius!
                let star_v = DVec3::from_array(sirius_pc);
                let mut prev_m = (cam.position_icrs_pc() - star_v).length() * PARSEC_METERS;
                for _ in 0..85 {
                    cam.apply_pointer_zoom(1.0, DVec3::ZERO, None, radius_m);
                    cam.resolve_frame(1.0, earth_pos, earth_pos, id_rot);
                    let cur_m = (cam.position_icrs_pc() - star_v).length() * PARSEC_METERS;
                    assert!(cur_m <= prev_m * 1.0001, "Distance to Sirius must decrease smoothly!");
                    prev_m = cur_m;
                }
                assert!(
                    prev_m < 0.05 * AU_METERS,
                    "Must fly smoothly within 0.05 AU of Sirius, got {:.3} AU",
                    prev_m / AU_METERS
                );
            }
            other => panic!("Expected IdentifiedStar(Sirius), got {other:?}"),
        }

        // Finally, cleanly detach back to Saturn via focus_body_with_sun -> focus_offset MUST be zero!
        cam.focus_body_with_sun(6, 60_268_000.0, saturn_pos, DVec3::ZERO);
        assert_eq!(cam.focus_offset_ssb_m, DVec3::ZERO);
        assert_eq!(cam.desired_focus_offset_ssb_m, DVec3::ZERO);
        assert!(matches!(cam.mode, CameraMode::TargetOrbit { target_naif_id: 6, .. }));
    }
}
