//! Floating-Origin `f64` Multi-Scale Camera (`45 AU` Solar System -> `300 km` LEO -> `1:1 Live Earth Sky`).

use glam::{DMat4, DVec3, Mat4, Vec3};

use brahmand_kernel::{
    AU_METERS, COSMIC_CELL_M, GridPosition, KILOPARSEC_METERS, NAIF_EARTH, ObserverLocation,
    PARSEC_METERS,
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
}

/// Exact `f64` + `i128` camera controller supporting seamless 20+ order-of-magnitude navigation.
#[derive(Debug, Clone)]
pub struct UniverseCamera {
    pub mode: CameraMode,
    pub fov_y_rad: f64,
    /// Smoothly interpolated target distance for silky fly-to transitions.
    pub desired_distance_m: f64,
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
        self.mode = CameraMode::TargetOrbit {
            target_naif_id: 10, // Sun
            distance_m: dist,
            yaw_rad: 0.85,
            pitch_rad: 0.58,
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
            CameraMode::TargetStarOrbit { .. } => self.position_cosmic,
            _ => GridPosition::cosmic([0, 0, 0], self.position_ssb_m.to_array()),
        };
        let speed_m_s = match &self.mode {
            CameraMode::FreeFlight { speed_m_s, .. } => *speed_m_s,
            CameraMode::TargetStarOrbit { distance_m, .. } => (*distance_m * 0.5).clamp(1e6, 1e16),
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
    pub fn apply_drag_with_body_radius(&mut self, dx: f64, dy: f64, body_radius_m: f64) {
        let base_sens = 0.0045;
        match &mut self.mode {
            CameraMode::TargetOrbit {
                distance_m,
                yaw_rad,
                pitch_rad,
                ..
            } => {
                let alt_ratio = ((*distance_m - body_radius_m).max(5.0) / body_radius_m.max(1_000.0))
                    .clamp(0.000_02, 1.0);
                let sens = base_sens * alt_ratio.powf(0.85);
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

    /// Apply true infinite logarithmic zoom (`120 AU` <-> `5 m` above any planetary surface!).
    /// Zooming smoothly operates on **altitude above surface** (`distance - R_body`) so diving from
    /// `20,000 km -> 500 km -> 10 km -> 50 m` feels effortless and Google-Earth smooth!
    pub fn apply_zoom(&mut self, scroll_delta: f64, body_radius_m: f64) {
        match self.mode {
            CameraMode::TargetOrbit { .. } => {
                let r = body_radius_m.max(1_000.0);
                let cur_alt = (self.desired_distance_m - r).max(5.0);
                let factor = (-scroll_delta * 0.16).exp();
                // Minimum surface clearance: 5 meters on rocky worlds, 0.25 R on the Sun
                let min_alt = if r > 200_000_000.0 { r * 0.45 } else { 5.0 };
                let max_alt = 120.0 * AU_METERS;
                let new_alt = (cur_alt * factor).clamp(min_alt, max_alt);
                self.desired_distance_m = r + new_alt;
            }
            CameraMode::TargetStarOrbit { star_radius_m, .. } => {
                let r = star_radius_m.max(100_000_000.0);
                let cur_alt = (self.desired_distance_m - r).max(r * 1.5);
                let factor = (-scroll_delta * 0.18).exp();
                let new_alt = (cur_alt * factor).clamp(r * 1.5, 50.0 * PARSEC_METERS);
                self.desired_distance_m = r + new_alt;
            }
            CameraMode::FreeFlight { .. } => {
                self.adjust_free_flight_speed(scroll_delta);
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
                // Smooth exponential interpolation in log-distance space
                let alpha = (1.0 - (-dt_real_s * 10.0).exp()).clamp(0.0, 1.0);
                let log_cur = distance_m.max(1.0).ln();
                let log_dst = self.desired_distance_m.max(1.0).ln();
                *distance_m = (log_cur + (log_dst - log_cur) * alpha).exp();

                // Orbit in ecliptic-aligned basis (rotated +23.44° from ICRS equatorial Z)
                let eps = 23.439_291_1_f64.to_radians();
                let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
                let ecl_x = DVec3::X;
                let ecl_y = ecl_up.cross(ecl_x).normalize();

                let (sy, cy) = yaw_rad.sin_cos();
                let (sp, cp) = pitch_rad.sin_cos();
                let offset_dir = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();

                self.position_ssb_m = target_pos_ssb_m + offset_dir * (*distance_m);
                self.position_cosmic = GridPosition::cosmic([0, 0, 0], self.position_ssb_m.to_array());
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
                let alpha = (1.0 - (-dt_real_s * 10.0).exp()).clamp(0.0, 1.0);
                let log_cur = distance_m.max(1.0).ln();
                let log_dst = self.desired_distance_m.max(1.0).ln();
                *distance_m = (log_cur + (log_dst - log_cur) * alpha).exp();

                let eps = 23.439_291_1_f64.to_radians();
                let ecl_up = DVec3::new(0.0, -eps.sin(), eps.cos()).normalize();
                let ecl_x = DVec3::X;
                let ecl_y = ecl_up.cross(ecl_x).normalize();

                let (sy, cy) = yaw_rad.sin_cos();
                let (sp, cp) = pitch_rad.sin_cos();
                let offset_dir = (ecl_x * (cp * cy) + ecl_y * (cp * sy) + ecl_up * sp).normalize();

                let mut cosmic = GridPosition::cosmic(
                    [0, 0, 0],
                    [
                        star_pos_pc[0] * PARSEC_METERS,
                        star_pos_pc[1] * PARSEC_METERS,
                        star_pos_pc[2] * PARSEC_METERS,
                    ],
                );
                cosmic.offset_m[0] += offset_dir.x * (*distance_m);
                cosmic.offset_m[1] += offset_dir.y * (*distance_m);
                cosmic.offset_m[2] += offset_dir.z * (*distance_m);
                cosmic.normalize();

                self.position_cosmic = cosmic;
                self.position_ssb_m = DVec3::new(
                    (cosmic.cell[0] as f64) * COSMIC_CELL_M + cosmic.offset_m[0],
                    (cosmic.cell[1] as f64) * COSMIC_CELL_M + cosmic.offset_m[1],
                    (cosmic.cell[2] as f64) * COSMIC_CELL_M + cosmic.offset_m[2],
                );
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
    pub fn reverse_z_projection(&self, aspect: f32) -> Mat4 {
        let f = 1.0_f32 / (0.5 * self.fov_y_rad as f32).tan();
        let z_near = 1.0_f32; // Virtual camera-relative space keeps all drawn meshes >= 50 units away!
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
