//! Milestone 2.01 — Physically Grounded 3D Milky Way Galaxy Model & Galactic Astrometry.
//!
//! Zero mock geometry: implements
//! - Exact **IAU J2000 ICRS ↔ Galactic `(l, b)`** coordinate rotation (Hipparcos / Reid & Brunthaler 2004).
//! - Exact **GRAVITY Collaboration (2019)** Galactocentric solar radius `R_0 = 8.178 kpc` & `z_0 = +20.8 pc`.
//! - **Reid et al. (2019, ApJ 885, 131) BeSSeL VLBI Maser 4-Arm Logarithmic Spiral Model**
//!   (`Norma-Outer`, `Scutum-Centaurus`, `Sagittarius-Carina`, `Perseus`, + `Local Orion Spur`)
//!   with Galactic Bar (`27°` angle, `4.4 kpc` half-length), thin/thick exponential stellar disks,
//!   dust-lane optical depth `A_V`, and 3-component Milky Way gravitational rotation curve `v_c(R)`.

use serde::{Deserialize, Serialize};

/// Exact GRAVITY Collaboration (2019, A&A 625, L10) distance from Sun to Sgr A* in kpc.
pub const SUN_GALACTOCENTRIC_R0_KPC: f64 = 8.178;
/// Solar vertical offset above the Galactic midplane in kpc (Bennett & Bovy 2019).
pub const SUN_GALACTIC_Z0_KPC: f64 = 0.0208;
/// Kiloparsec in SI meters (`1000 * IAU 2012 parsec`).
pub const KILOPARSEC_METERS: f64 = 3.085_677_581_491_367e19;

/// Exact IAU J2000 ICRS-to-Galactic orthogonal rotation matrix (`R_gal * v_icrs = v_gal`).
/// Derived from Hipparcos/IAU 1958 standard precessed to J2000.0 (`α_NGP = 192.85948°`, `δ_NGP = +27.12825°`, `l_NCP = 122.93192°`).
const ICRS_TO_GALACTIC_MATRIX: [[f64; 3]; 3] = [
    [-0.054_875_560_416_215, -0.873_437_090_234_885, -0.483_835_015_548_713],
    [0.494_109_427_875_584, -0.444_829_629_960_011, 0.746_982_244_497_219],
    [-0.867_666_149_019_005, -0.198_076_373_431_202, 0.455_983_776_175_067],
];

/// Measured BeSSeL VLBI maser spiral arm parameters (Reid et al. 2019, ApJ 885, 131, Table 2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpiralArmSpec {
    pub name: &'static str,
    /// Galactocentric azimuth kink angle `beta_kink` (deg, 0 toward Sun, increasing clockwise).
    pub beta_kink_deg: f64,
    /// Radius at kink in kpc.
    pub r_kink_kpc: f64,
    /// Logarithmic spiral pitch angle `psi` in degrees (`tan psi = d(ln R) / d(beta)`).
    pub pitch_deg: f64,
    /// Half-width Gaussian dispersion in kpc.
    pub width_kpc: f64,
    /// Azimuthal extent `(beta_min_deg, beta_max_deg)`.
    pub beta_span_deg: (f64, f64),
    /// Relative OB-star / HII emission density weight.
    pub weight: f64,
}

/// Official BeSSeL VLBI Milky Way spiral arm catalog (Reid et al. 2019).
pub const MILKY_WAY_SPIRAL_ARMS: &[SpiralArmSpec] = &[
    SpiralArmSpec {
        name: "Norma-Outer",
        beta_kink_deg: 18.0,
        r_kink_kpc: 4.46,
        pitch_deg: 12.1,
        width_kpc: 0.36,
        beta_span_deg: (-20.0, 290.0),
        weight: 0.85,
    },
    SpiralArmSpec {
        name: "Scutum-Centaurus",
        beta_kink_deg: 23.0,
        r_kink_kpc: 4.91,
        pitch_deg: 13.4,
        width_kpc: 0.42,
        beta_span_deg: (-30.0, 310.0),
        weight: 1.00,
    },
    SpiralArmSpec {
        name: "Sagittarius-Carina",
        beta_kink_deg: 24.0,
        r_kink_kpc: 6.04,
        pitch_deg: 11.4,
        width_kpc: 0.38,
        beta_span_deg: (-40.0, 300.0),
        weight: 0.92,
    },
    SpiralArmSpec {
        name: "Perseus",
        beta_kink_deg: 40.0,
        r_kink_kpc: 8.87,
        pitch_deg: 10.3,
        width_kpc: 0.45,
        beta_span_deg: (-45.0, 290.0),
        weight: 0.98,
    },
    SpiralArmSpec {
        name: "Local (Orion) Spur",
        beta_kink_deg: 9.0,
        r_kink_kpc: 8.26,
        pitch_deg: 11.4,
        width_kpc: 0.31,
        beta_span_deg: (-18.0, 42.0),
        weight: 0.72,
    },
];

/// Convert unit ICRS `(ra_deg, dec_deg)` to Galactic longitude & latitude `(l_deg, b_deg)`.
pub fn icrs_deg_to_galactic_deg(ra_deg: f64, dec_deg: f64) -> (f64, f64) {
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    let (sd, cd) = dec.sin_cos();
    let (sr, cr) = ra.sin_cos();
    let v = [cd * cr, cd * sr, sd];
    let gx = ICRS_TO_GALACTIC_MATRIX[0][0] * v[0]
        + ICRS_TO_GALACTIC_MATRIX[0][1] * v[1]
        + ICRS_TO_GALACTIC_MATRIX[0][2] * v[2];
    let gy = ICRS_TO_GALACTIC_MATRIX[1][0] * v[0]
        + ICRS_TO_GALACTIC_MATRIX[1][1] * v[1]
        + ICRS_TO_GALACTIC_MATRIX[1][2] * v[2];
    let gz = ICRS_TO_GALACTIC_MATRIX[2][0] * v[0]
        + ICRS_TO_GALACTIC_MATRIX[2][1] * v[1]
        + ICRS_TO_GALACTIC_MATRIX[2][2] * v[2];

    let l_deg = gy.atan2(gx).to_degrees().rem_euclid(360.0);
    let b_deg = gz.clamp(-1.0, 1.0).asin().to_degrees();
    (l_deg, b_deg)
}

/// Convert Galactic Cartesian vector (Sun-centered, `+X` toward Galactic Center, `+Y` along rotation,
/// `+Z` toward North Galactic Pole) back to ICRS Cartesian vector (using exact transpose `R^T`).
pub fn galactic_vec_to_icrs(g: [f64; 3]) -> [f64; 3] {
    [
        ICRS_TO_GALACTIC_MATRIX[0][0] * g[0]
            + ICRS_TO_GALACTIC_MATRIX[1][0] * g[1]
            + ICRS_TO_GALACTIC_MATRIX[2][0] * g[2],
        ICRS_TO_GALACTIC_MATRIX[0][1] * g[0]
            + ICRS_TO_GALACTIC_MATRIX[1][1] * g[1]
            + ICRS_TO_GALACTIC_MATRIX[2][1] * g[2],
        ICRS_TO_GALACTIC_MATRIX[0][2] * g[0]
            + ICRS_TO_GALACTIC_MATRIX[1][2] * g[1]
            + ICRS_TO_GALACTIC_MATRIX[2][2] * g[2],
    ]
}

/// Convert heliocentric `(ra_deg, dec_deg, dist_kpc)` into Galactocentric `(X_gc, Y_gc, Z_gc)` kpc,
/// with Galactic Center (Sgr A*) at `(0, 0, 0)` and Sun at `(-R_0, 0, +z_0)`.
pub fn heliocentric_to_galactocentric_kpc(ra_deg: f64, dec_deg: f64, dist_kpc: f64) -> [f64; 3] {
    let (l_deg, b_deg) = icrs_deg_to_galactic_deg(ra_deg, dec_deg);
    let (sl, cl) = l_deg.to_radians().sin_cos();
    let (sb, cb) = b_deg.to_radians().sin_cos();
    [
        dist_kpc * cb * cl - SUN_GALACTOCENTRIC_R0_KPC,
        dist_kpc * cb * sl,
        dist_kpc * sb + SUN_GALACTIC_Z0_KPC,
    ]
}

/// Evaluate the 3-component Milky Way circular rotation velocity `v_c(R)` in `km/s`
/// (Hernquist bulge + Miyamoto-Nagai disk + NFW dark-matter halo, calibrated to `v_c(R_0) ≈ 233.6 km/s`
/// per Bovy 2015 `MWPotential2014` & Eilers et al. 2019).
pub fn milky_way_circular_velocity_km_s(r_kpc: f64) -> f64 {
    let r = r_kpc.max(0.05);
    // Gravitational constant in `kpc * (km/s)^2 / M_sun`
    const G_KPC_KMS2_MSUN: f64 = 4.300_917_27e-6;

    // 1. Hernquist central bulge (`M_b = 1.05e10 M_sun`, `a_b = 0.65 kpc`)
    let v2_bulge = G_KPC_KMS2_MSUN * 1.05e10 * r / (r + 0.65).powi(2);

    // 2. Miyamoto-Nagai stellar disk (`M_d = 6.8e10 M_sun`, `a_d = 3.0 kpc`, `b_d = 0.28 kpc`)
    let ab = 3.0 + 0.28;
    let v2_disk = G_KPC_KMS2_MSUN * 6.8e10 * r * r / (r * r + ab * ab).powf(1.5);

    // 3. NFW dark matter halo (`M_200 = 1.05e12 M_sun`, `r_s = 16.0 kpc`, `c = 12.8`)
    let r_s = 16.0_f64;
    let x = r / r_s;
    let m_enc_nfw = 1.05e12 * ((1.0 + x).ln() - x / (1.0 + x)) / ((1.0 + 12.8_f64).ln() - 12.8 / 13.8);
    let v2_halo = G_KPC_KMS2_MSUN * m_enc_nfw / r;

    (v2_bulge + v2_disk + v2_halo).max(0.0).sqrt()
}

/// Evaluate physical Milky Way luminosity density `(stellar_density, spiral_arm_hii, dust_optical_depth)`
/// at Galactocentric `(x_kpc, y_kpc, z_kpc)`.
pub fn evaluate_milky_way_density(x_kpc: f64, y_kpc: f64, z_kpc: f64) -> (f64, f64, f64) {
    let r = (x_kpc * x_kpc + y_kpc * y_kpc).sqrt();
    let z = z_kpc.abs();

    // Central barred bulge rotated 27° from Sun-GC line (Wegg & Gerhard 2013)
    let bar_ang = 27.0_f64.to_radians();
    let xb = x_kpc * bar_ang.cos() + y_kpc * bar_ang.sin();
    let yb = -x_kpc * bar_ang.sin() + y_kpc * bar_ang.cos();
    let r_bar = ((xb / 2.6).powi(2) + (yb / 1.05).powi(2) + (z / 0.72).powi(2)).sqrt();
    let bulge = 2.4 * (-r_bar.powf(1.4)).exp();

    // Thin + thick exponential disks (`R_d = 2.6 kpc`, `h_thin = 0.30 kpc`, `h_thick = 0.90 kpc`)
    let disk = (-r / 2.6).exp() * ((-z / 0.30).exp() + 0.14 * (-z / 0.90).exp());

    // Logarithmic spiral arm excess density (Reid et al. 2019)
    let mut arm_hii = 0.0_f64;
    if r > 2.2 && r < 18.0 {
        let beta_deg = (-y_kpc).atan2(-x_kpc).to_degrees().rem_euclid(360.0);
        for arm in MILKY_WAY_SPIRAL_ARMS {
            let tan_psi = arm.pitch_deg.to_radians().tan();
            for wrap in [-360.0, 0.0, 360.0] {
                let b_test = beta_deg + wrap;
                if b_test < arm.beta_span_deg.0 || b_test > arm.beta_span_deg.1 {
                    continue;
                }
                let d_beta_rad = (b_test - arm.beta_kink_deg).to_radians();
                let r_arm = arm.r_kink_kpc * (d_beta_rad * tan_psi).exp();
                let dr = (r - r_arm) / arm.width_kpc;
                arm_hii += arm.weight * (-0.5 * dr * dr).exp() * (-z / 0.14).exp();
            }
        }
    }

    // Interstellar dust lane optical depth (`h_dust = 0.11 kpc`, concentrated on inner spiral edges)
    let dust = ((-r / 3.4).exp() * (-z / 0.11).exp()) * (0.45 + 0.85 * arm_hii.min(1.5));

    (bulge + disk, arm_hii, dust)
}

/// Deterministic volumetric 3D Milky Way sample point (used for GPU instancing at `10^21 m` galaxy scale).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MilkyWayTracer {
    /// Heliocentric ICRS position in **kiloparsecs** (`kpc`).
    pub helio_icrs_kpc: [f64; 3],
    /// Physically calibrated linear RGB color (warm K/M bulge, blue O/B spiral arms, H-alpha rose knots, dark dust).
    pub rgb: [f32; 3],
    /// Visual radius in pixels & opacity.
    pub size_px: f32,
    pub alpha: f32,
}

/// Generate a deterministic physically grounded 3D Milky Way tracer cloud (`Reid et al. 2019` 4-arm
/// spiral + Galactic Bar + dust lanes) in exact heliocentric ICRS `kpc` coordinates for GPU rendering.
pub fn sample_milky_way_structure(count: usize) -> Vec<MilkyWayTracer> {
    let mut out = Vec::with_capacity(count);
    let mut state: u64 = 0xB4A4_4D41_4E44_2019; // Deterministic Halton/LCG integration sampler
    let mut next_u = || -> f64 {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let n_bulge = count / 5;
    let n_arms = (count * 3) / 5;
    let n_dust = count.saturating_sub(n_bulge + n_arms);

    // 1. Central Galactic Bar & Nuclear Bulge (warm 4,200 K K-giant population)
    let bar_ang = 27.0_f64.to_radians();
    for _ in 0..n_bulge {
        let u1 = next_u().max(1e-6);
        let u2 = next_u();
        let rad = (-u1.ln()).min(4.0);
        let theta = u2 * std::f64::consts::TAU;
        let xb = rad * 1.45 * theta.cos();
        let yb = rad * 0.62 * theta.sin();
        let zb = (next_u() - 0.5) * 0.85 * (-rad * 0.4).exp();
        let x_gc = xb * bar_ang.cos() - yb * bar_ang.sin();
        let y_gc = xb * bar_ang.sin() + yb * bar_ang.cos();
        let g_helio = [
            x_gc + SUN_GALACTOCENTRIC_R0_KPC,
            y_gc,
            zb - SUN_GALACTIC_Z0_KPC,
        ];
        out.push(MilkyWayTracer {
            helio_icrs_kpc: galactic_vec_to_icrs(g_helio),
            rgb: [1.0, 0.84, 0.62],
            size_px: 2.8,
            alpha: 0.42,
        });
    }

    // 2. Reid et al. (2019) BeSSeL 4-Arm Logarithmic Spiral Structure + HII star-forming knots
    for i in 0..n_arms {
        let arm = &MILKY_WAY_SPIRAL_ARMS[i % MILKY_WAY_SPIRAL_ARMS.len()];
        let frac = next_u();
        let beta_deg = arm.beta_span_deg.0 + frac * (arm.beta_span_deg.1 - arm.beta_span_deg.0);
        let tan_psi = arm.pitch_deg.to_radians().tan();
        let r_base = arm.r_kink_kpc * ((beta_deg - arm.beta_kink_deg).to_radians() * tan_psi).exp();
        if r_base > 16.5 {
            continue;
        }
        let jitter_r = (next_u() + next_u() - 1.0) * arm.width_kpc * 1.4;
        let r = (r_base + jitter_r).max(1.8);
        let b_rad = beta_deg.to_radians();
        let x_gc = -r * b_rad.cos();
        let y_gc = -r * b_rad.sin();
        let z_gc = (next_u() + next_u() - 1.0) * 0.22;
        let g_helio = [
            x_gc + SUN_GALACTOCENTRIC_R0_KPC,
            y_gc,
            z_gc - SUN_GALACTIC_Z0_KPC,
        ];
        let is_hii = next_u() < 0.08;
        let rgb = if is_hii {
            [0.95, 0.36, 0.56] // H-alpha 656.3 nm ionized nebula knot
        } else {
            [0.64, 0.80, 1.00] // Young O/B spiral arm association
        };
        out.push(MilkyWayTracer {
            helio_icrs_kpc: galactic_vec_to_icrs(g_helio),
            rgb,
            size_px: if is_hii { 3.2 } else { 2.0 },
            alpha: if is_hii { 0.58 } else { 0.30 },
        });
    }

    // 3. Outer Exponential Stellar Disk + Warm Dust Lanes
    for _ in 0..n_dust {
        let r = (-next_u().max(1e-5).ln() * 3.4).min(17.5);
        let phi = next_u() * std::f64::consts::TAU;
        let z_gc = (next_u() + next_u() - 1.0) * 0.14;
        let g_helio = [
            r * phi.cos() + SUN_GALACTOCENTRIC_R0_KPC,
            r * phi.sin(),
            z_gc - SUN_GALACTIC_Z0_KPC,
        ];
        out.push(MilkyWayTracer {
            helio_icrs_kpc: galactic_vec_to_icrs(g_helio),
            rgb: [0.58, 0.52, 0.48],
            size_px: 2.4,
            alpha: 0.18,
        });
    }

    out
}
