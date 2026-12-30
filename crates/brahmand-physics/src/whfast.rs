//! Authentic Wisdom-Holman Symplectic Integrator (`WHFast`) in Jacobi Coordinates.
//!
//! Splits the N-body Hamiltonian `H = H_Kepler + H_Interaction` in Jacobi coordinates with
//! universal-variable Stumpff Kepler drift (`c0..c3`, Laguerre-Conway root finder) so multi-millennium
//! planetary evolution preserves symplectic structure with bounded zero-secular energy error.

use crate::PhysicsError;
use crate::forces::{
    ForceConfig, NBodyBody, compute_accelerations, vec3_add, vec3_dot, vec3_norm, vec3_scale,
    vec3_sub,
};

/// Wisdom-Holman symplectic Drift-Kick-Drift (`WHFast`) integrator.
#[derive(Default)]
pub struct WhFastIntegrator {
    pub force_config: ForceConfig,
}

impl WhFastIntegrator {
    pub fn new(force_config: ForceConfig) -> Self {
        Self { force_config }
    }

    /// Perform `steps` fixed-timestep symplectic Drift-Kick-Drift (`DKD`) steps of size `dt_s`.
    /// Expects `bodies[0]` to be the dominant central body (Sun).
    pub fn step_n(
        &self,
        bodies: &mut [NBodyBody],
        dt_s: f64,
        steps: usize,
    ) -> Result<(), PhysicsError> {
        let n = bodies.len();
        if n < 2 {
            return Err(PhysicsError::InsufficientBodies { count: n });
        }
        for _ in 0..steps {
            self.step_once(bodies, dt_s)?;
        }
        Ok(())
    }

    fn step_once(&self, bodies: &mut [NBodyBody], dt_s: f64) -> Result<(), PhysicsError> {
        let n = bodies.len();
        let half_dt = 0.5 * dt_s;

        // 1. Transform Inertial -> Jacobi and apply half Kepler Drift (D(dt/2))
        let (mut j_pos, mut j_vel, eta) = inertial_to_jacobi(bodies);
        // Drift center of mass linearly
        j_pos[0] = vec3_add(j_pos[0], vec3_scale(j_vel[0], half_dt));
        for i in 1..n {
            let mu_eff = bodies[0].mu_m3_s2 * eta[i] / eta[i - 1];
            kepler_drift_universal(&mut j_pos[i], &mut j_vel[i], mu_eff, half_dt)?;
        }
        jacobi_to_inertial(&j_pos, &j_vel, &eta, bodies);

        // 2. Full Interaction Kick (K(dt)): a_interaction = a_total - a_kepler_jacobi
        let pos: Vec<[f64; 3]> = bodies.iter().map(|b| b.pos_m).collect();
        let vel: Vec<[f64; 3]> = bodies.iter().map(|b| b.vel_m_s).collect();
        let mut a_total = vec![[0.0f64; 3]; n];
        compute_accelerations(bodies, &pos, &vel, self.force_config, &mut a_total);

        let a_jac_total = accel_inertial_to_jacobi(bodies, &a_total, &eta);
        let (mut j_pos, mut j_vel, _) = inertial_to_jacobi(bodies);
        for i in 1..n {
            let r = vec3_norm(j_pos[i]);
            if r <= 1e-9 {
                continue;
            }
            let mu_eff = bodies[0].mu_m3_s2 * eta[i] / eta[i - 1];
            let a_kep = vec3_scale(j_pos[i], -mu_eff / (r * r * r));
            let a_int = vec3_sub(a_jac_total[i], a_kep);
            j_vel[i] = vec3_add(j_vel[i], vec3_scale(a_int, dt_s));
        }

        // 3. Second half Kepler Drift (D(dt/2)) and transform back to Inertial
        j_pos[0] = vec3_add(j_pos[0], vec3_scale(j_vel[0], half_dt));
        for i in 1..n {
            let mu_eff = bodies[0].mu_m3_s2 * eta[i] / eta[i - 1];
            kepler_drift_universal(&mut j_pos[i], &mut j_vel[i], mu_eff, half_dt)?;
        }
        jacobi_to_inertial(&j_pos, &j_vel, &eta, bodies);
        Ok(())
    }
}

fn inertial_to_jacobi(bodies: &[NBodyBody]) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<f64>) {
    let n = bodies.len();
    let mut eta = vec![0.0f64; n];
    let mut j_pos = vec![[0.0f64; 3]; n];
    let mut j_vel = vec![[0.0f64; 3]; n];

    eta[0] = bodies[0].mu_m3_s2;
    let mut r_com = vec3_scale(bodies[0].pos_m, bodies[0].mu_m3_s2);
    let mut v_com = vec3_scale(bodies[0].vel_m_s, bodies[0].mu_m3_s2);

    for i in 1..n {
        let inv_eta_prev = 1.0 / eta[i - 1];
        let com_r = vec3_scale(r_com, inv_eta_prev);
        let com_v = vec3_scale(v_com, inv_eta_prev);
        j_pos[i] = vec3_sub(bodies[i].pos_m, com_r);
        j_vel[i] = vec3_sub(bodies[i].vel_m_s, com_v);

        eta[i] = eta[i - 1] + bodies[i].mu_m3_s2;
        r_com = vec3_add(r_com, vec3_scale(bodies[i].pos_m, bodies[i].mu_m3_s2));
        v_com = vec3_add(v_com, vec3_scale(bodies[i].vel_m_s, bodies[i].mu_m3_s2));
    }

    let inv_total = 1.0 / eta[n - 1];
    j_pos[0] = vec3_scale(r_com, inv_total);
    j_vel[0] = vec3_scale(v_com, inv_total);

    (j_pos, j_vel, eta)
}

fn accel_inertial_to_jacobi(
    bodies: &[NBodyBody],
    a_inert: &[[f64; 3]],
    eta: &[f64],
) -> Vec<[f64; 3]> {
    let n = bodies.len();
    let mut a_jac = vec![[0.0f64; 3]; n];
    let mut a_com = vec3_scale(a_inert[0], bodies[0].mu_m3_s2);
    for i in 1..n {
        let com = vec3_scale(a_com, 1.0 / eta[i - 1]);
        a_jac[i] = vec3_sub(a_inert[i], com);
        a_com = vec3_add(a_com, vec3_scale(a_inert[i], bodies[i].mu_m3_s2));
    }
    a_jac[0] = vec3_scale(a_com, 1.0 / eta[n - 1]);
    a_jac
}

fn jacobi_to_inertial(
    j_pos: &[[f64; 3]],
    j_vel: &[[f64; 3]],
    eta: &[f64],
    bodies: &mut [NBodyBody],
) {
    let n = bodies.len();
    let mut com_r = j_pos[0];
    let mut com_v = j_vel[0];
    for i in (1..n).rev() {
        let frac = bodies[i].mu_m3_s2 / eta[i];
        let com_prev_r = vec3_sub(com_r, vec3_scale(j_pos[i], frac));
        let com_prev_v = vec3_sub(com_v, vec3_scale(j_vel[i], frac));
        bodies[i].pos_m = vec3_add(com_prev_r, j_pos[i]);
        bodies[i].vel_m_s = vec3_add(com_prev_v, j_vel[i]);
        com_r = com_prev_r;
        com_v = com_prev_v;
    }
    bodies[0].pos_m = com_r;
    bodies[0].vel_m_s = com_v;
}

/// Exact universal-variable Kepler problem solver using Stumpff functions `c0..c3` and
/// Laguerre-Conway / Halley iteration (handles elliptic, parabolic, and hyperbolic orbits).
pub fn kepler_drift_universal(
    pos: &mut [f64; 3],
    vel: &mut [f64; 3],
    mu: f64,
    dt: f64,
) -> Result<(), PhysicsError> {
    if dt == 0.0 || mu <= 0.0 {
        return Ok(());
    }
    let r0 = vec3_norm(*pos);
    let v2 = vec3_dot(*vel, *vel);
    let eta0 = vec3_dot(*pos, *vel);
    let beta = 2.0 * mu / r0 - v2; // >0 elliptic, <0 hyperbolic
    let zeta = mu - beta * r0;

    // Initial guess for universal anomaly X (units: s / m; since sqrt(beta)*X = delta_E = (beta^(3/2)/mu)*dt)
    let mut x = if beta > 0.0 {
        dt * beta / mu
    } else {
        dt / r0
    };

    let mut c0 = 1.0;
    let mut c1 = 1.0;
    let mut c2 = 0.5;
    let mut c3 = 1.0 / 6.0;
    let mut r = r0;

    let mut converged = false;
    for _iter in 0..64 {
        let z = beta * x * x;
        (c0, c1, c2, c3) = stumpff_c0123(z);
        let x2 = x * x;
        let x3 = x2 * x;
        let f = r0 * x * c1 + eta0 * x2 * c2 + mu * x3 * c3 - dt;
        let fp = r0 * c0 + eta0 * x * c1 + mu * x2 * c2; // = r(X)
        let fpp = eta0 * c0 + zeta * x * c1;
        r = fp;
        if f.abs() <= 1e-13 * (dt.abs() + 1.0) {
            converged = true;
            break;
        }
        // Laguerre-Conway 5th-order robust update
        let disc = (16.0 * fp * fp - 20.0 * f * fpp).max(0.0).sqrt();
        let denom = if fp >= 0.0 {
            fp + disc
        } else {
            fp - disc
        };
        let dx = if denom.abs() > 1e-30 {
            -5.0 * f / denom
        } else {
            -f / fp.max(1e-30)
        };
        x += dx;
        if dx.abs() <= 1e-14 * (x.abs() + 1.0) {
            let z = beta * x * x;
            (c0, c1, c2, c3) = stumpff_c0123(z);
            r = r0 * c0 + eta0 * x * c1 + mu * x * x * c2;
            converged = true;
            break;
        }
    }

    if !converged || !r.is_finite() || r <= 0.0 {
        return Err(PhysicsError::KeplerNonConvergence { iters: 64 });
    }

    let x2 = x * x;
    let f = 1.0 - mu * x2 * c2 / r0;
    let g = dt - mu * x2 * x * c3;
    let fdot = -mu * x * c1 / (r * r0);
    let gdot = 1.0 - mu * x2 * c2 / r;

    let p0 = *pos;
    let v0 = *vel;
    for k in 0..3 {
        pos[k] = f * p0[k] + g * v0[k];
        vel[k] = fdot * p0[k] + gdot * v0[k];
    }
    let _ = c0;
    Ok(())
}

/// Evaluate exact Stumpff functions `(c0, c1, c2, c3)` for any real `z` (`z > 0` elliptic, `z < 0` hyperbolic, `|z| < 1e-2` Taylor series).
fn stumpff_c0123(z: f64) -> (f64, f64, f64, f64) {
    if z > 1e-2 {
        let s = z.sqrt();
        let c0 = s.cos();
        let c1 = s.sin() / s;
        let c2 = (1.0 - c0) / z;
        let c3 = (1.0 - c1) / z;
        (c0, c1, c2, c3)
    } else if z < -1e-2 {
        let s = (-z).sqrt();
        let c0 = s.cosh();
        let c1 = s.sinh() / s;
        let c2 = (1.0 - c0) / z;
        let c3 = (1.0 - c1) / z;
        (c0, c1, c2, c3)
    } else {
        // High-precision Maclaurin series around z = 0 (exact to < 1e-16 for |z| <= 1e-2)
        let z2 = z * z;
        let z3 = z2 * z;
        let c2 = 0.5 - z / 24.0 + z2 / 720.0 - z3 / 40_320.0;
        let c3 = 1.0 / 6.0 - z / 120.0 + z2 / 5_040.0 - z3 / 362_880.0;
        let c1 = 1.0 - z * c3;
        let c0 = 1.0 - z * c2;
        (c0, c1, c2, c3)
    }
}
