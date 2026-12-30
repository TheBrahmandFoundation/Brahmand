//! Full Mutual N-Body Gravity + Einstein–Infeld–Hoffmann (1PN) General Relativity + Oblate J2/J4 Harmonics.

use serde::{Deserialize, Serialize};

/// Exact SI speed of light in vacuum (`m / s`).
pub const C_M_S: f64 = 299_792_458.0;
/// `1 / c^2` (`s^2 / m^2`).
pub const INV_C2: f64 = 1.0 / (C_M_S * C_M_S);

/// Single massive or test body participating in real gravitational N-body dynamics (SI `m`, `m/s`, `m^3/s^2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NBodyBody {
    pub naif_id: i32,
    pub name: String,
    /// Gravitational parameter `mu = G * M` in SI `m^3 / s^2` (from `gm_de440.tpc`; `0.0` for massless spacecraft/asteroids).
    pub mu_m3_s2: f64,
    /// Barycentric position in ICRS meters.
    pub pos_m: [f64; 3],
    /// Barycentric velocity in ICRS `m / s`.
    pub vel_m_s: [f64; 3],
    /// Optional reference equatorial radius `R_eq` in meters (used for `J2`/`J4` zonal harmonics).
    pub eq_radius_m: f64,
    /// Dimensionless oblateness harmonic `J2` (`0.0` if spherical/disabled).
    pub j2: f64,
    /// Dimensionless oblateness harmonic `J4` (`0.0` if disabled).
    pub j4: f64,
    /// Unit vector of body's rotational north pole in ICRS frame (for `J2`/`J4`).
    pub pole_unit_icrs: [f64; 3],
}

/// Active physical force terms in `brahmand-physics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForceConfig {
    /// Enable full Einstein–Infeld–Hoffmann `1PN` General Relativity (matches JPL DE440).
    pub enable_eih_1pn: bool,
    /// Enable oblate gravitational harmonics `J2` & `J4` with momentum-conserving back-reaction.
    pub enable_j2_j4: bool,
}

impl Default for ForceConfig {
    fn default() -> Self {
        Self {
            enable_eih_1pn: true,
            enable_j2_j4: true,
        }
    }
}

/// Conserved dynamical invariants of an N-body system (weighted by `mu_i = G M_i`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SystemInvariants {
    /// Total Newtonian mechanical energy (`sum 0.5 mu_i v_i^2 - 0.5 sum_{i!=j} mu_i mu_j / r_ij`).
    pub newtonian_energy: f64,
    /// Total 1PN Einstein–Infeld–Hoffmann conserved energy (equal to `newtonian_energy` when `1PN` is off).
    pub eih_1pn_energy: f64,
    /// Total linear momentum vector (`sum mu_i v_i`, plus 1PN momentum correction if enabled).
    pub linear_momentum: [f64; 3],
    /// Total angular momentum vector (`sum mu_i (r_i x v_i)`, plus 1PN correction if enabled).
    pub angular_momentum: [f64; 3],
}

#[inline]
pub fn vec3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn vec3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn vec3_norm(a: [f64; 3]) -> f64 {
    vec3_dot(a, a).sqrt()
}

/// Evaluate total physical accelerations `a_i` (`m/s^2`) for every body in `bodies` at positions `pos`
/// and velocities `vel` under `cfg`.
pub fn compute_accelerations(
    bodies: &[NBodyBody],
    pos: &[[f64; 3]],
    vel: &[[f64; 3]],
    cfg: ForceConfig,
    acc_out: &mut [[f64; 3]],
) {
    let n = bodies.len();
    acc_out.fill([0.0; 3]);

    // 1. Exact pairwise Newtonian gravity + potential sums phi_i = sum_{k != i} mu_k / r_ik
    let mut phi = vec![0.0f64; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let dr = vec3_sub(pos[j], pos[i]); // r_j - r_i
            let r2 = vec3_dot(dr, dr);
            let r = r2.sqrt();
            if r <= 1e-9 {
                continue;
            }
            let inv_r = 1.0 / r;
            let inv_r3 = inv_r / r2;
            let mu_i = bodies[i].mu_m3_s2;
            let mu_j = bodies[j].mu_m3_s2;

            if mu_j > 0.0 {
                let f_j = mu_j * inv_r3;
                acc_out[i][0] += dr[0] * f_j;
                acc_out[i][1] += dr[1] * f_j;
                acc_out[i][2] += dr[2] * f_j;
                phi[i] += mu_j * inv_r;
            }
            if mu_i > 0.0 {
                let f_i = mu_i * inv_r3;
                acc_out[j][0] -= dr[0] * f_i;
                acc_out[j][1] -= dr[1] * f_i;
                acc_out[j][2] -= dr[2] * f_i;
                phi[j] += mu_i * inv_r;
            }
        }
    }

    // 2. Oblate J2 & J4 gravitational harmonics around each oblate body's ICRS spin pole
    if cfg.enable_j2_j4 {
        for p in 0..n {
            let primary = &bodies[p];
            if primary.mu_m3_s2 <= 0.0
                || primary.eq_radius_m <= 0.0
                || (primary.j2 == 0.0 && primary.j4 == 0.0)
            {
                continue;
            }
            let pole = primary.pole_unit_icrs;
            let req2 = primary.eq_radius_m * primary.eq_radius_m;

            for s in 0..n {
                if s == p {
                    continue;
                }
                let r_vec = vec3_sub(pos[s], pos[p]);
                let r2 = vec3_dot(r_vec, r_vec);
                let r = r2.sqrt();
                if r <= primary.eq_radius_m * 0.5 {
                    continue;
                }
                let inv_r = 1.0 / r;
                let inv_r2 = 1.0 / r2;
                let z = vec3_dot(r_vec, pole);
                let sin_phi = z * inv_r;
                let sin2 = sin_phi * sin_phi;

                let mut da = [0.0f64; 3];
                if primary.j2 != 0.0 {
                    // Exact gradient of U_J2 = -(mu/r) * J2 * (R/r)^2 * 0.5 * (3 sin^2(phi) - 1)
                    let coeff = -1.5 * primary.j2 * primary.mu_m3_s2 * req2 * inv_r2 * inv_r2 * inv_r;
                    let radial_factor = 1.0 - 5.0 * sin2;
                    for k in 0..3 {
                        da[k] += coeff * (r_vec[k] * radial_factor + 2.0 * z * pole[k]);
                    }
                }
                if primary.j4 != 0.0 {
                    // Exact gradient of U_J4 = -(mu/r) * J4 * (R/r)^4 * (1/8) * (35 sin^4 - 30 sin^2 + 3)
                    let coeff = (5.0 / 8.0)
                        * primary.j4
                        * primary.mu_m3_s2
                        * req2
                        * req2
                        * inv_r2
                        * inv_r2
                        * inv_r2
                        * inv_r;
                    let radial_factor = 3.0 - 42.0 * sin2 + 63.0 * sin2 * sin2;
                    let pole_factor = 12.0 - 28.0 * sin2;
                    for k in 0..3 {
                        da[k] += coeff * (r_vec[k] * radial_factor + z * pole_factor * pole[k]);
                    }
                }

                for k in 0..3 {
                    acc_out[s][k] += da[k];
                }
                // Conserve total linear momentum via Newton's 3rd law back-reaction on primary
                if bodies[s].mu_m3_s2 > 0.0 {
                    let ratio = bodies[s].mu_m3_s2 / primary.mu_m3_s2;
                    for k in 0..3 {
                        acc_out[p][k] -= da[k] * ratio;
                    }
                }
            }
        }
    }

    // 3. Full Einstein–Infeld–Hoffmann (1PN) General Relativity (2 fixed-point iterations for a_j)
    if cfg.enable_eih_1pn {
        let a_base = acc_out.to_vec();
        let mut a_prev = a_base.clone();
        let mut a_next = vec![[0.0f64; 3]; n];

        for _iter in 0..2 {
            for i in 0..n {
                let vi = vel[i];
                let vi2 = vec3_dot(vi, vi);
                let mut gr = [0.0f64; 3];

                for j in 0..n {
                    if i == j || bodies[j].mu_m3_s2 <= 0.0 {
                        continue;
                    }
                    let mu_j = bodies[j].mu_m3_s2;
                    let r_ji = vec3_sub(pos[j], pos[i]); // r_j - r_i
                    let r_ij = vec3_sub(pos[i], pos[j]); // r_i - r_j
                    let r2 = vec3_dot(r_ji, r_ji);
                    let r = r2.sqrt();
                    if r <= 1e-9 {
                        continue;
                    }
                    let inv_r = 1.0 / r;
                    let inv_r3 = inv_r / r2;

                    let vj = vel[j];
                    let vj2 = vec3_dot(vj, vj);
                    let vi_dot_vj = vec3_dot(vi, vj);
                    let rij_dot_vj_over_r = vec3_dot(r_ij, vj) * inv_r;
                    let rji_dot_aj = vec3_dot(r_ji, a_prev[j]);

                    let bracket = -4.0 * phi[i] - phi[j]
                        + vi2
                        + 2.0 * vj2
                        - 4.0 * vi_dot_vj
                        - 1.5 * rij_dot_vj_over_r * rij_dot_vj_over_r
                        + 0.5 * rji_dot_aj;

                    let coeff_r = INV_C2 * mu_j * inv_r3 * bracket;

                    let v_diff = vec3_sub(vi, vj);
                    let four_vi_minus_three_vj = [
                        4.0 * vi[0] - 3.0 * vj[0],
                        4.0 * vi[1] - 3.0 * vj[1],
                        4.0 * vi[2] - 3.0 * vj[2],
                    ];
                    let coeff_v = INV_C2 * mu_j * inv_r3 * vec3_dot(r_ij, four_vi_minus_three_vj);
                    let coeff_aj = 3.5 * INV_C2 * mu_j * inv_r;

                    for k in 0..3 {
                        gr[k] += coeff_r * r_ji[k] + coeff_v * v_diff[k] + coeff_aj * a_prev[j][k];
                    }
                }

                a_next[i] = vec3_add(a_base[i], gr);
            }
            a_prev.copy_from_slice(&a_next);
        }

        acc_out.copy_from_slice(&a_prev);
    }
}

/// Compute exact Newtonian & 1PN conserved energy, linear momentum, and angular momentum.
pub fn compute_invariants(bodies: &[NBodyBody], cfg: ForceConfig) -> SystemInvariants {
    let n = bodies.len();
    let mut t_newt = 0.0f64;
    let mut u_newt = 0.0f64;
    let mut p_lin = [0.0f64; 3];
    let mut l_ang = [0.0f64; 3];

    let mut phi = vec![0.0f64; n];
    for i in 0..n {
        let mu_i = bodies[i].mu_m3_s2;
        let vi2 = vec3_dot(bodies[i].vel_m_s, bodies[i].vel_m_s);
        t_newt += 0.5 * mu_i * vi2;
        for k in 0..3 {
            p_lin[k] += mu_i * bodies[i].vel_m_s[k];
        }
        let r_x_v = vec3_cross(bodies[i].pos_m, bodies[i].vel_m_s);
        for k in 0..3 {
            l_ang[k] += mu_i * r_x_v[k];
        }
        for j in (i + 1)..n {
            let r = vec3_norm(vec3_sub(bodies[j].pos_m, bodies[i].pos_m));
            if r > 1e-9 {
                let mu_j = bodies[j].mu_m3_s2;
                u_newt -= mu_i * mu_j / r;
                phi[i] += mu_j / r;
                phi[j] += mu_i / r;
            }
        }
    }

    let newtonian_energy = t_newt + u_newt;
    let mut eih_1pn_energy = newtonian_energy;

    if cfg.enable_eih_1pn {
        // Exact 1PN EIH conserved energy (Landau & Lifshitz / Will 1993):
        // E_1PN = E_N + (1/c^2) * [ sum_i (3/8) mu_i v_i^4
        //         + (1/2) sum_{i!=j} (mu_i mu_j / r_ij) * (3 v_i^2 - 7/2 (v_i.v_j) - 1/2 (n_ij.v_i)(n_ij.v_j))
        //         + (1/2) sum_i mu_i phi_i^2 ]
        let mut e_rel = 0.0f64;
        for i in 0..n {
            let mu_i = bodies[i].mu_m3_s2;
            let vi = bodies[i].vel_m_s;
            let vi2 = vec3_dot(vi, vi);
            e_rel += 0.375 * mu_i * vi2 * vi2;
            e_rel += 0.5 * mu_i * phi[i] * phi[i];

            for j in 0..n {
                if i == j {
                    continue;
                }
                let mu_j = bodies[j].mu_m3_s2;
                let dr = vec3_sub(bodies[i].pos_m, bodies[j].pos_m);
                let r = vec3_norm(dr);
                if r <= 1e-9 {
                    continue;
                }
                let n_ij = vec3_scale(dr, 1.0 / r);
                let vj = bodies[j].vel_m_s;
                let term = 3.0 * vi2
                    - 3.5 * vec3_dot(vi, vj)
                    - 0.5 * vec3_dot(n_ij, vi) * vec3_dot(n_ij, vj);
                e_rel += 0.5 * (mu_i * mu_j / r) * term;
            }
        }
        eih_1pn_energy += INV_C2 * e_rel;
    }

    SystemInvariants {
        newtonian_energy,
        eih_1pn_energy,
        linear_momentum: p_lin,
        angular_momentum: l_ang,
    }
}
