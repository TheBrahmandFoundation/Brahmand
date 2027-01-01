#![forbid(unsafe_code)]

//! Clean-Room Pure-Rust **Vallado (2006) Revisiting Spacetrack Report #3** SGP4 + SDP4 Propagator.
//!
//! Zero external crates (`--offline --locked` preserved), `#![forbid(unsafe_code)]`:
//! - Full **WGS-72** NORAD/CelesTrak standard gravity constants (`mu = 398600.8 km^3/s^2`,
//!   `R_e = 6378.135 km`, `J2/J3/J4`).
//! - **Near-Earth SGP4** (`period < 225 min`): ISS, Tiangong/CSS, Hubble, Starlink, NOAA/MetOp.
//! - **Deep-Space SDP4** (`period >= 225 min`): GPS, Galileo, GLONASS, BeiDou, **NavIC/IRNSS**,
//!   GOES/INSAT/Meteosat GEO, and Molniya orbits with lunar-solar third-body perturbations
//!   (`dscom`/`dpper`) and 12-hour/24-hour Earth tesseral resonances (`dsinit`/`dspace`).
//! - Exact **TEME -> ITRF/ECEF** (`IAU-82 GMST` `gstime`) and **WGS84 Geodetic `(lat, lon, alt_km)`**.

use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// WGS-72 gravitational parameter (`km^3 / s^2`) — NORAD/CelesTrak GP standard.
pub const WGS72_MU_KM3_S2: f64 = 398_600.8;
/// WGS-72 equatorial Earth radius (`km`).
pub const WGS72_RADIUS_KM: f64 = 6_378.135;
/// WGS-72 `xke = 60 / sqrt(R_e^3 / mu)` (`min^-1`).
const XKE: f64 = 0.074_366_916_133_173_42;
const J2: f64 = 0.001_082_616;
const J3: f64 = -0.000_002_538_81;
const J4: f64 = -0.000_001_655_97;
const J3OJ2: f64 = J3 / J2;
const X2O3: f64 = 2.0 / 3.0;
const DEG2RAD: f64 = PI / 180.0;
const XP_DOTP: f64 = 1_440.0 / TAU; // 229.1831180523293 rev/day -> rad/min divisor
const VKM_PER_SEC: f64 = WGS72_RADIUS_KM * XKE / 60.0;

/// Exact WGS84 ellipsoid constants for geodetic `(lat, lon, alt_km)` readouts.
const WGS84_A_KM: f64 = 6_378.137;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);
/// Earth sidereal rotation rate (`rad/s`) for TEME -> ECEF velocity correction.
const OMEGA_EARTH_RAD_S: f64 = 7.292_115_146_7e-5;

/// Parsed NORAD / CelesTrak GP OMM orbital element input for SGP4/SDP4 initialization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sgp4Elements {
    /// Epoch Julian Date (UTC/UT1 whole + fraction days, e.g. `2461406.5`).
    pub epoch_jd: f64,
    /// Ballistic drag term `B*` (`1 / Earth-radii`).
    pub bstar: f64,
    /// Inclination (`deg`).
    pub inclination_deg: f64,
    /// Right ascension of ascending node (`deg`).
    pub raan_deg: f64,
    /// Eccentricity (`0 <= e < 1`).
    pub eccentricity: f64,
    /// Argument of perigee (`deg`).
    pub arg_perigee_deg: f64,
    /// Mean anomaly at epoch (`deg`).
    pub mean_anomaly_deg: f64,
    /// Kozai mean motion (`revolutions / day`).
    pub mean_motion_rev_day: f64,
}

/// Propagated satellite state in TEME (`km`, `km/s`) + ITRF/ECEF (`m`, `m/s`) + WGS84 geodetic.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sgp4Propagation {
    /// Position in TEME frame (`km`).
    pub teme_pos_km: [f64; 3],
    /// Velocity in TEME frame (`km/s`).
    pub teme_vel_km_s: [f64; 3],
    /// Position in Earth-fixed ITRF/ECEF frame (`m`).
    pub ecef_pos_m: [f64; 3],
    /// Velocity in Earth-fixed ITRF/ECEF frame (`m/s`).
    pub ecef_vel_m_s: [f64; 3],
    /// Inertial orbital speed magnitude (`m/s`).
    pub speed_m_s: f64,
    /// Geodetic latitude on WGS84 (`deg`, `-90..+90`).
    pub lat_deg: f64,
    /// Geodetic longitude on WGS84 (`deg`, `-180..+180`).
    pub lon_deg: f64,
    /// Height above WGS84 ellipsoid (`km`).
    pub altitude_km: f64,
    /// True if orbit uses deep-space SDP4 (`period >= 225 min`).
    pub is_deep_space: bool,
}

/// Parse an ISO-8601 CelesTrak OMM UTC epoch (`"2027-01-01T04:12:34.123456"`) into exact Julian Date.
pub fn parse_omm_epoch_to_jd(epoch_str: &str) -> Option<f64> {
    let s = epoch_str.trim().trim_end_matches('Z');
    let (date_part, time_part) = s.split_once('T').or_else(|| s.split_once(' '))?;
    let mut d_it = date_part.split('-');
    let year: i32 = d_it.next()?.parse().ok()?;
    let month: i32 = d_it.next()?.parse().ok()?;
    let day: i32 = d_it.next()?.parse().ok()?;
    let mut t_it = time_part.split(':');
    let hour: f64 = t_it.next()?.parse().ok()?;
    let min: f64 = t_it.next()?.parse().ok()?;
    let sec: f64 = t_it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    Some(gregorian_to_jd(year, month, day, hour, min, sec))
}

/// Exact Vallado / Meeus Gregorian calendar UTC -> Julian Date.
pub fn gregorian_to_jd(year: i32, month: i32, day: i32, hour: f64, min: f64, sec: f64) -> f64 {
    let (y, m) = if month <= 2 {
        (year - 1, month + 12)
    } else {
        (year, month)
    };
    let a = (y as f64 / 100.0).floor();
    let b = 2.0 - a + (a / 4.0).floor();
    let jd0 = (365.25 * (y as f64 + 4_716.0)).floor()
        + (30.6001 * (m as f64 + 1.0)).floor()
        + (day as f64)
        + b
        - 1_524.5;
    jd0 + (hour + min / 60.0 + sec / 3_600.0) / 24.0
}

/// Exact Vallado (2006) `gstime`: IAU-82 Greenwich Sidereal Time (`rad` in `[0, 2π)`) matching TEME.
pub fn gstime_iau82(jd_ut1: f64) -> f64 {
    let tut1 = (jd_ut1 - 2_451_545.0) / 36_525.0;
    let temp = -6.2e-6 * tut1 * tut1 * tut1
        + 0.093_104 * tut1 * tut1
        + (876_600.0 * 3_600.0 + 8_640_184.812_866) * tut1
        + 67_310.548_41;
    (temp * DEG2RAD / 240.0).rem_euclid(TAU)
}

/// Pre-initialized SGP4/SDP4 satellite propagator state (`O(1)` fast propagation per frame!).
#[derive(Debug, Clone)]
pub struct Sgp4Propagator {
    pub epoch_jd: f64,
    pub period_minutes: f64,
    pub apogee_km: f64,
    pub perigee_km: f64,
    pub inclination_deg: f64,
    pub is_deep_space: bool,
    isimp: bool,
    // Core orbital parameters at epoch (un-Kozai'd)
    no_unkozai: f64,
    ecco: f64,
    inclo: f64,
    nodeo: f64,
    argpo: f64,
    mo: f64,
    bstar: f64,
    // Secular & drag coefficients
    aycof: f64,
    con41: f64,
    cc1: f64,
    cc4: f64,
    cc5: f64,
    d2: f64,
    d3: f64,
    d4: f64,
    delmo: f64,
    eta: f64,
    argpdot: f64,
    omgcof: f64,
    sinmao: f64,
    t2cof: f64,
    t3cof: f64,
    t4cof: f64,
    t5cof: f64,
    x1mth2: f64,
    x7thm1: f64,
    mdot: f64,
    nodedot: f64,
    xlcof: f64,
    xmcof: f64,
    nodecf: f64,
    // Deep-space SDP4 state (lunar-solar + 12h/24h tesseral resonance)
    irez: u8,
    d2201: f64,
    d2211: f64,
    d3210: f64,
    d3222: f64,
    d4410: f64,
    d4422: f64,
    d5220: f64,
    d5232: f64,
    d5421: f64,
    d5433: f64,
    dedt: f64,
    del1: f64,
    del2: f64,
    del3: f64,
    didt: f64,
    dmdt: f64,
    dnodt: f64,
    domdt: f64,
    e3: f64,
    ee2: f64,
    peo: f64,
    pgho: f64,
    pho: f64,
    pinco: f64,
    plo: f64,
    se2: f64,
    se3: f64,
    sgh2: f64,
    sgh3: f64,
    sgh4: f64,
    sh2: f64,
    sh3: f64,
    si2: f64,
    si3: f64,
    sl2: f64,
    sl3: f64,
    sl4: f64,
    gsto: f64,
    xfact: f64,
    xgh2: f64,
    xgh3: f64,
    xgh4: f64,
    xh2: f64,
    xh3: f64,
    xi2: f64,
    xi3: f64,
    xl2: f64,
    xl3: f64,
    xl4: f64,
    xlamo: f64,
    zmol: f64,
    zmos: f64,
}

impl Sgp4Propagator {
    /// Initialize SGP4 (near-Earth) or SDP4 (deep-space `period >= 225 min`) from NORAD GP OMM elements.
    pub fn initialize(el: Sgp4Elements) -> Option<Self> {
        if !el.mean_motion_rev_day.is_finite()
            || el.mean_motion_rev_day <= 0.01
            || !el.eccentricity.is_finite()
            || !(0.0..0.999).contains(&el.eccentricity)
        {
            return None;
        }

        let ecco = el.eccentricity;
        let inclo = el.inclination_deg * DEG2RAD;
        let nodeo = el.raan_deg * DEG2RAD;
        let argpo = el.arg_perigee_deg * DEG2RAD;
        let mo = el.mean_anomaly_deg * DEG2RAD;
        let bstar = el.bstar;
        let no_kozai = el.mean_motion_rev_day / XP_DOTP;

        // 1. Recover original mean motion (no_unkozai) and semi-major axis (ao)
        let (sinio, cosio) = inclo.sin_cos();
        let cosio2 = cosio * cosio;
        let eccsq = ecco * ecco;
        let omeosq = 1.0 - eccsq;
        let rteosq = omeosq.sqrt();
        let a1 = (XKE / no_kozai).powf(X2O3);
        let d1 = 0.75 * J2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq);
        let del1 = d1 / (a1 * a1);
        let adel = a1 * (1.0 - del1 * del1 - del1 * (1.0 / 3.0 + 134.0 * del1 * del1 / 81.0));
        let delo = d1 / (adel * adel);
        let no_unkozai = no_kozai / (1.0 + delo);
        let ao = (XKE / no_unkozai).powf(X2O3);
        if ao <= 0.9 || !ao.is_finite() {
            return None;
        }

        let period_minutes = TAU / no_unkozai;
        let perigee_km = (ao * (1.0 - ecco) - 1.0) * WGS72_RADIUS_KM;
        let apogee_km = (ao * (1.0 + ecco) - 1.0) * WGS72_RADIUS_KM;
        let is_deep_space = period_minutes >= 225.0;
        let mut isimp = ao * (1.0 - ecco) < (220.0 / WGS72_RADIUS_KM + 1.0);

        // 2. Atmospheric drag reference parameters (s4, qzms24)
        let mut sfour = 78.0 / WGS72_RADIUS_KM + 1.0;
        let mut qzms24 = ((120.0 - 78.0) / WGS72_RADIUS_KM).powi(4);
        if perigee_km < 156.0 {
            let s_km = if perigee_km < 98.0 {
                20.0
            } else {
                perigee_km - 78.0
            };
            qzms24 = ((120.0 - s_km) / WGS72_RADIUS_KM).powi(4);
            sfour = s_km / WGS72_RADIUS_KM + 1.0;
        }

        let pinvsq = 1.0 / (ao * ao * omeosq * omeosq);
        let tsi = 1.0 / (ao - sfour);
        let eta = ao * ecco * tsi;
        let etasq = eta * eta;
        let eeta = ecco * eta;
        let psisq = (1.0 - etasq).abs();
        let coef = qzms24 * tsi.powi(4);
        let coef1 = coef / psisq.powf(3.5);
        let cc2 = coef1
            * no_unkozai
            * (ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq))
                + 0.375 * J2 * tsi / psisq * (3.0 * cosio2 - 1.0) * (8.0 + 3.0 * etasq * (8.0 + etasq)));
        let cc1 = bstar * cc2;
        let cc3 = if ecco > 1.0e-4 {
            -2.0 * coef * tsi * J3OJ2 * no_unkozai * sinio / ecco
        } else {
            0.0
        };
        let x1mth2 = 1.0 - cosio2;
        let cc4 = 2.0
            * no_unkozai
            * coef1
            * ao
            * omeosq
            * (eta * (2.0 + 0.5 * etasq) + ecco * (0.5 + 2.0 * etasq)
                - J2 * tsi / (ao * psisq)
                    * (-3.0 * (3.0 * cosio2 - 1.0) * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta))
                        + 0.75 * x1mth2 * (2.0 * etasq - eeta * (1.0 + etasq)) * (2.0 * argpo).cos()));
        let cc5 = 2.0 * coef1 * ao * omeosq * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq);

        let cosio4 = cosio2 * cosio2;
        let temp1 = 1.5 * J2 * pinvsq * no_unkozai;
        let temp2 = 0.5 * temp1 * J2 * pinvsq;
        let temp3 = -0.468_75 * J4 * pinvsq * pinvsq * no_unkozai;

        let mdot = no_unkozai
            + 0.5 * temp1 * rteosq * (3.0 * cosio2 - 1.0)
            + 0.0625 * temp2 * rteosq * (13.0 - 78.0 * cosio2 + 137.0 * cosio4);
        let xpidot_argp = -0.5 * temp1 * (1.0 - 5.0 * cosio2)
            + 0.0625 * temp2 * (7.0 - 114.0 * cosio2 + 395.0 * cosio4)
            + temp3 * (3.0 - 36.0 * cosio2 + 49.0 * cosio4);
        let xhdot1 = -temp1 * cosio;
        let nodedot = xhdot1
            + (0.5 * temp2 * (4.0 - 19.0 * cosio2) + 2.0 * temp3 * (3.0 - 7.0 * cosio2)) * cosio;
        let omgcof = bstar * cc3 * argpo.cos();
        let xmcof = if ecco > 1.0e-4 {
            -X2O3 * coef * bstar / eeta
        } else {
            0.0
        };
        let nodecf = 3.5 * omeosq * xhdot1 * cc1;
        let t2cof = 1.5 * cc1;
        let xlcof = if (cosio + 1.0).abs() > 1.5e-12 {
            -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / (1.0 + cosio)
        } else {
            -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / 1.5e-12
        };
        let aycof = -0.5 * J3OJ2 * sinio;
        let delmotemp = 1.0 + eta * mo.cos();
        let delmo = delmotemp * delmotemp * delmotemp;
        let sinmao = mo.sin();
        let x7thm1 = 7.0 * cosio2 - 1.0;
        let con41 = 3.0 * cosio2 - 1.0;

        let (mut d2, mut d3, mut d4, mut t3cof, mut t4cof, mut t5cof) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        if !is_deep_space && !isimp {
            let cc1sq = cc1 * cc1;
            d2 = 4.0 * ao * tsi * cc1sq;
            let temp = d2 * tsi * cc1 / 3.0;
            d3 = (17.0 * ao + sfour) * temp;
            d4 = 0.5 * temp * ao * tsi * (221.0 * ao + 31.0 * sfour) * cc1;
            t3cof = d2 + 2.0 * cc1sq;
            t4cof = 0.25 * (3.0 * d3 + cc1 * (12.0 * d2 + 10.0 * cc1sq));
            t5cof = 0.2 * (3.0 * d4 + 12.0 * cc1 * d3 + 6.0 * d2 * d2 + 15.0 * cc1sq * (2.0 * d2 + cc1sq));
        }

        let gsto = gstime_iau82(el.epoch_jd);

        let mut prop = Self {
            epoch_jd: el.epoch_jd,
            period_minutes,
            apogee_km,
            perigee_km,
            inclination_deg: el.inclination_deg,
            is_deep_space,
            isimp,
            no_unkozai,
            ecco,
            inclo,
            nodeo,
            argpo,
            mo,
            bstar,
            aycof,
            con41,
            cc1,
            cc4,
            cc5,
            d2,
            d3,
            d4,
            delmo,
            eta,
            argpdot: xpidot_argp,
            omgcof,
            sinmao,
            t2cof,
            t3cof,
            t4cof,
            t5cof,
            x1mth2,
            x7thm1,
            mdot,
            nodedot,
            xlcof,
            xmcof,
            nodecf,
            irez: 0,
            d2201: 0.0,
            d2211: 0.0,
            d3210: 0.0,
            d3222: 0.0,
            d4410: 0.0,
            d4422: 0.0,
            d5220: 0.0,
            d5232: 0.0,
            d5421: 0.0,
            d5433: 0.0,
            dedt: 0.0,
            del1: 0.0,
            del2: 0.0,
            del3: 0.0,
            didt: 0.0,
            dmdt: 0.0,
            dnodt: 0.0,
            domdt: 0.0,
            e3: 0.0,
            ee2: 0.0,
            peo: 0.0,
            pgho: 0.0,
            pho: 0.0,
            pinco: 0.0,
            plo: 0.0,
            se2: 0.0,
            se3: 0.0,
            sgh2: 0.0,
            sgh3: 0.0,
            sgh4: 0.0,
            sh2: 0.0,
            sh3: 0.0,
            si2: 0.0,
            si3: 0.0,
            sl2: 0.0,
            sl3: 0.0,
            sl4: 0.0,
            gsto,
            xfact: 0.0,
            xgh2: 0.0,
            xgh3: 0.0,
            xgh4: 0.0,
            xh2: 0.0,
            xh3: 0.0,
            xi2: 0.0,
            xi3: 0.0,
            xl2: 0.0,
            xl3: 0.0,
            xl4: 0.0,
            xlamo: 0.0,
            zmol: 0.0,
            zmos: 0.0,
        };

        if is_deep_space {
            isimp = true;
            prop.isimp = isimp;
            prop.init_deep_space(ao, rteosq, sinio, cosio, cosio2, eccsq, omeosq, xhdot1);
        }

        Some(prop)
    }

    #[allow(clippy::too_many_arguments)]
    fn init_deep_space(
        &mut self,
        ao: f64,
        rteosq: f64,
        sinio: f64,
        cosio: f64,
        cosio2: f64,
        eccsq: f64,
        omeosq: f64,
        xhdot1: f64,
    ) {
        let tc = 0.0;
        let ep = self.ecco;
        let inclp = self.inclo;
        let nodep = self.nodeo;
        let argpp = self.argpo;
        let np = self.no_unkozai;

        // Vallado `dscom`: solar & lunar gravitational third-body coefficients
        const ZES: f64 = 0.016_75;
        const ZEL: f64 = 0.054_90;
        const C1SS: f64 = 2.986_479_7e-6;
        const C1L: f64 = 4.796_806_5e-7;
        const ZSINIS: f64 = 0.397_854_16;
        const ZCOSIS: f64 = 0.917_448_67;
        const ZCOSGS: f64 = 0.194_590_5;
        const ZSINGS: f64 = -0.980_884_58;

        let snodm = nodep.sin();
        let cnodm = nodep.cos();
        let sinomm = argpp.sin();
        let cosomm = argpp.cos();
        let sinim = inclp.sin();
        let cosim = inclp.cos();
        let emsq = ep * ep;
        let betasq = 1.0 - emsq;
        let rtemsq = betasq.sqrt();

        let day = self.epoch_jd - 2_433_281.5 + 1_826.0 + tc / 1_440.0;
        let xnodce = (4.523_602_0 - 9.242_202_9e-4 * day).rem_euclid(TAU);
        let (stem, ctem) = xnodce.sin_cos();
        let zcosil = 0.913_751_64 - 0.035_680_96 * ctem;
        let zsinil = (1.0 - zcosil * zcosil).sqrt();
        let zsinhl = 0.089_683_511 * stem / zsinil;
        let zcoshl = (1.0 - zsinhl * zsinhl).sqrt();
        let gam = 5.835_151_4 + 0.001_944_368_0 * day;
        let mut zx = 0.397_854_16 * stem / zsinil;
        let zy = zcoshl * ctem + 0.917_448_67 * zsinhl * stem;
        zx = zx.atan2(zy);
        zx = gam + zx - xnodce;
        let (zsingl, zcosgl) = zx.sin_cos();

        let mut zcosg = ZCOSGS;
        let mut zsing = ZSINGS;
        let mut zcosi = ZCOSIS;
        let mut zsini = ZSINIS;
        let mut zcosh = cnodm;
        let mut zsinh = snodm;
        let mut cc = C1SS;
        let xnoi = 1.0 / np;

        let (mut ss1, mut ss2, mut ss3, mut ss4, mut ss5, mut ss6, mut ss7) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut sz1, mut sz2, mut sz3) = (0.0, 0.0, 0.0);
        let (mut sz11, mut sz12, mut sz13) = (0.0, 0.0, 0.0);
        let (mut sz21, mut sz22, mut sz23) = (0.0, 0.0, 0.0);
        let (mut sz31, mut sz32, mut sz33) = (0.0, 0.0, 0.0);
        let (mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut z1, mut z2, mut z3) = (0.0, 0.0, 0.0);
        let (mut z11, mut z12, mut z13) = (0.0, 0.0, 0.0);
        let (mut z21, mut z22, mut z23) = (0.0, 0.0, 0.0);
        let (mut z31, mut z32, mut z33) = (0.0, 0.0, 0.0);

        for lsflg in 1..=2 {
            let a1 = zcosg * zcosh + zsing * zcosi * zsinh;
            let a3 = -zsing * zcosh + zcosg * zcosi * zsinh;
            let a7 = -zcosg * zsinh + zsing * zcosi * zcosh;
            let a8 = zsing * zsini;
            let a9 = zsing * zsinh + zcosg * zcosi * zcosh;
            let a10 = zcosg * zsini;
            let a2 = cosim * a7 + sinim * a8;
            let a4 = cosim * a9 + sinim * a10;
            let a5 = -sinim * a7 + cosim * a8;
            let a6 = -sinim * a9 + cosim * a10;

            let x1 = a1 * cosomm + a2 * sinomm;
            let x2 = a3 * cosomm + a4 * sinomm;
            let x3 = -a1 * sinomm + a2 * cosomm;
            let x4 = -a3 * sinomm + a4 * cosomm;
            let x5 = a5 * sinomm;
            let x6 = a6 * sinomm;
            let x7 = a5 * cosomm;
            let x8 = a6 * cosomm;

            z31 = 12.0 * x1 * x1 - 3.0 * x3 * x3;
            z32 = 24.0 * x1 * x2 - 6.0 * x3 * x4;
            z33 = 12.0 * x2 * x2 - 3.0 * x4 * x4;
            z1 = 3.0 * (a1 * a1 + a2 * a2) + z31 * emsq;
            z2 = 6.0 * (a1 * a3 + a2 * a4) + z32 * emsq;
            z3 = 3.0 * (a3 * a3 + a4 * a4) + z33 * emsq;
            z11 = -6.0 * a1 * a5 + emsq * (-24.0 * x1 * x7 - 6.0 * x3 * x5);
            z12 = -6.0 * (a1 * a6 + a3 * a5)
                + emsq * (-24.0 * (x2 * x7 + x1 * x8) - 6.0 * (x3 * x6 + x4 * x5));
            z13 = -6.0 * a3 * a6 + emsq * (-24.0 * x2 * x8 - 6.0 * x4 * x6);
            z21 = 6.0 * a2 * a5 + emsq * (24.0 * x1 * x5 - 6.0 * x3 * x7);
            z22 = 6.0 * (a4 * a5 + a2 * a6)
                + emsq * (24.0 * (x2 * x5 + x1 * x6) - 6.0 * (x4 * x7 + x3 * x8));
            z23 = 6.0 * a4 * a6 + emsq * (24.0 * x2 * x6 - 6.0 * x4 * x8);
            z1 = z1 + z1 + betasq * z31;
            z2 = z2 + z2 + betasq * z32;
            z3 = z3 + z3 + betasq * z33;
            s3 = cc * xnoi;
            s2 = -0.5 * s3 / rtemsq;
            s4 = s3 * rtemsq;
            s1 = -15.0 * ep * s4;
            s5 = x1 * x3 + x2 * x4;
            s6 = x2 * x3 + x1 * x4;
            s7 = x2 * x4 - x1 * x3;

            if lsflg == 1 {
                ss1 = s1;
                ss2 = s2;
                ss3 = s3;
                ss4 = s4;
                ss5 = s5;
                ss6 = s6;
                ss7 = s7;
                sz1 = z1;
                sz2 = z2;
                sz3 = z3;
                sz11 = z11;
                sz12 = z12;
                sz13 = z13;
                sz21 = z21;
                sz22 = z22;
                sz23 = z23;
                sz31 = z31;
                sz32 = z32;
                sz33 = z33;
                zcosg = zcosgl;
                zsing = zsingl;
                zcosi = zcosil;
                zsini = zsinil;
                zcosh = zcoshl * cnodm + zsinhl * snodm;
                zsinh = snodm * zcoshl - cnodm * zsinhl;
                cc = C1L;
            }
        }

        self.zmol = (4.719_967_2 + 0.229_971_50 * day - gam).rem_euclid(TAU);
        self.zmos = (6.256_583_7 + 0.017_201_977 * day).rem_euclid(TAU);

        // Solar periodic terms
        self.se2 = 2.0 * ss1 * ss6;
        self.se3 = 2.0 * ss1 * ss7;
        self.si2 = 2.0 * ss2 * sz12;
        self.si3 = 2.0 * ss2 * (sz13 - sz11);
        self.sl2 = -2.0 * ss3 * sz2;
        self.sl3 = -2.0 * ss3 * (sz3 - sz1);
        self.sl4 = -2.0 * ss3 * (-21.0 - 9.0 * emsq) * ZES;
        self.sgh2 = 2.0 * ss4 * sz32;
        self.sgh3 = 2.0 * ss4 * (sz33 - sz31);
        self.sgh4 = -18.0 * ss4 * ZES;
        self.sh2 = -2.0 * ss2 * sz22;
        self.sh3 = -2.0 * ss2 * (sz23 - sz21);

        // Lunar periodic terms
        self.ee2 = 2.0 * s1 * s6;
        self.e3 = 2.0 * s1 * s7;
        self.xi2 = 2.0 * s2 * z12;
        self.xi3 = 2.0 * s2 * (z13 - z11);
        self.xl2 = -2.0 * s3 * z2;
        self.xl3 = -2.0 * s3 * (z3 - z1);
        self.xl4 = -2.0 * s3 * (-21.0 - 9.0 * emsq) * ZEL;
        self.xgh2 = 2.0 * s4 * z32;
        self.xgh3 = 2.0 * s4 * (z33 - z31);
        self.xgh4 = -18.0 * s4 * ZEL;
        self.xh2 = -2.0 * s2 * z22;
        self.xh3 = -2.0 * s2 * (z23 - z21);

        // Initialize epoch lunar-solar periodic offsets (`dpper(init=true)`)
        let (mut ep_d, mut inc_d, mut node_d, mut argp_d, mut m_d) =
            (self.ecco, self.inclo, self.nodeo, self.argpo, self.mo);
        self.dpper(0.0, true, &mut ep_d, &mut inc_d, &mut node_d, &mut argp_d, &mut m_d);

        // Vallado `dsinit`: secular solar-lunar drift + 12h/24h tesseral resonance
        const Q22: f64 = 1.789_167_9e-6;
        const Q31: f64 = 2.146_074_8e-6;
        const Q33: f64 = 2.212_301_5e-7;
        const ROOT22: f64 = 1.789_167_9e-6;
        const ROOT44: f64 = 7.363_695_3e-9;
        const ROOT54: f64 = 2.176_580_3e-9;
        const RPTIM: f64 = 4.375_269_088_011_3e-3;
        const ROOT32: f64 = 3.739_379_2e-7;
        const ROOT52: f64 = 1.142_863_9e-7;

        let ses = ss1 * ZNS * ss5;
        let sis = ss2 * ZNS * (sz11 + sz13);
        let sls = -ZNS * ss3 * (sz1 + sz3 - 14.0 - 6.0 * emsq);
        let sghs = ss4 * ZNS * (sz31 + sz33 - 6.0);
        let mut shs = -ZNS * ss2 * (sz21 + sz23);
        if inclp < 5.235_987_7e-2 || inclp > PI - 5.235_987_7e-2 {
            shs = 0.0;
        }
        if sinim != 0.0 {
            shs /= sinim;
        }
        let sgs = sghs - cosim * shs;

        self.dedt = ses + s1 * ZNL * s5;
        self.didt = sis + s2 * ZNL * (z11 + z13);
        self.dmdt = sls - ZNL * s3 * (z1 + z3 - 14.0 - 6.0 * emsq);
        let sghl = s4 * ZNL * (z31 + z33 - 6.0);
        let mut shll = -ZNL * s2 * (z21 + z23);
        if inclp < 5.235_987_7e-2 || inclp > PI - 5.235_987_7e-2 {
            shll = 0.0;
        }
        self.domdt = sgs + sghl - cosim * shll;
        self.dnodt = shs;
        if sinim != 0.0 {
            self.domdt -= cosim / sinim * shll;
            self.dnodt += shll / sinim;
        }

        let xpidot = self.argpdot + self.nodedot;
        let aonv = (np / XKE).powf(X2O3);

        // Classify resonance (`1 = 24h synchronous GEO`, `2 = 12h half-day GPS/Molniya`, `0 = none`)
        self.irez = if (0.003_490_658_5..0.005_235_987_7).contains(&np) {
            1
        } else if (8.26e-3..=9.24e-3).contains(&np) && ep >= 0.5 {
            2
        } else {
            0
        };

        if self.irez == 2 {
            let ainv2 = aonv * aonv;
            let cosisq = cosim * cosim;
            let emo = ep;
            let emsqo = emsq;
            let eoc = ep * emsqo;
            let g201 = -0.306 - (emo - 0.64) * 0.440;
            let (g211, g310, g322, g410, g422, g520) = if emo <= 0.65 {
                (
                    3.616 - 13.2470 * emo + 16.2900 * emsqo,
                    -19.302 + 117.3900 * emo - 228.4190 * emsqo + 156.5910 * eoc,
                    -18.9068 + 109.7927 * emo - 214.6334 * emsqo + 146.5816 * eoc,
                    -41.122 + 242.6940 * emo - 471.0940 * emsqo + 313.9530 * eoc,
                    -146.407 + 841.8800 * emo - 1_629.014 * emsqo + 1_083.435_0 * eoc,
                    -532.114 + 3_017.977 * emo - 5_740.032 * emsqo + 3_708.276_0 * eoc,
                )
            } else {
                (
                    -72.099 + 331.819 * emo - 508.738 * emsqo + 266.724 * eoc,
                    -346.844 + 1_582.851 * emo - 2_415.925 * emsqo + 1_246.113 * eoc,
                    -342.585 + 1_554.908 * emo - 2_366.899 * emsqo + 1_215.972 * eoc,
                    -1_052.797 + 4_758.686 * emo - 7_193.992 * emsqo + 3_651.957 * eoc,
                    -3_581.690 + 16_178.110 * emo - 24_462.770 * emsqo + 12_422.520 * eoc,
                    1_464.74 - 4_664.75 * emo + 3_763.64 * emsqo,
                )
            };
            let (g533, g521, g532) = if emo < 0.7 {
                (
                    -919.227_70 + 4_988.610_0 * emo - 9_064.770_0 * emsqo + 5_542.21 * eoc,
                    -822.710_72 + 4_568.617_3 * emo - 8_491.414_6 * emsqo + 5_337.524 * eoc,
                    -853.666_00 + 4_690.250_0 * emo - 8_624.770_0 * emsqo + 5_341.4 * eoc,
                )
            } else {
                (
                    -37_995.780 + 161_616.52 * emo - 229_838.20 * emsqo + 109_377.94 * eoc,
                    -51_752.104 + 218_913.95 * emo - 309_468.16 * emsqo + 146_349.42 * eoc,
                    -40_023.880 + 170_470.89 * emo - 242_699.48 * emsqo + 115_605.82 * eoc,
                )
            };

            let sini2 = sinim * sinim;
            let f220 = 0.75 * (1.0 + 2.0 * cosim + cosisq);
            let f221 = 1.5 * sini2;
            let f321 = 1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq);
            let f322 = -1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq);
            let f441 = 35.0 * sini2 * f220;
            let f442 = 39.3750 * sini2 * sini2;
            let f522 = 9.843_75
                * sinim
                * (sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq)
                    + 0.333_333_33 * (-2.0 + 4.0 * cosim + 6.0 * cosisq));
            let f523 = sinim
                * (4.921_875_12 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq)
                    + 6.562_500_12 * (1.0 + 2.0 * cosim - 3.0 * cosisq));
            let f542 = 29.531_25 * sinim * (2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq));
            let f543 = 29.531_25 * sinim * (-2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq));
            let xno2 = np * np;
            let temp1 = 3.0 * xno2 * ainv2;
            let temp = temp1 * ROOT22;
            self.d2201 = temp * f220 * g201;
            self.d2211 = temp * f221 * g211;
            let temp1_a = temp1 * aonv;
            let temp_a = temp1_a * ROOT32;
            self.d3210 = temp_a * f321 * g310;
            self.d3222 = temp_a * f322 * g322;
            let temp1_b = temp1_a * aonv;
            let temp_b = 2.0 * temp1_b * ROOT44;
            self.d4410 = temp_b * f441 * g410;
            self.d4422 = temp_b * f442 * g422;
            let temp1_c = temp1_b * aonv;
            let temp_c = temp1_c * ROOT52;
            self.d5220 = temp_c * f522 * g520;
            self.d5232 = temp_c * f523 * g532;
            let temp_d = 2.0 * temp1_c * ROOT54;
            self.d5421 = temp_d * f542 * g521;
            self.d5433 = temp_d * f543 * g533;
            self.xlamo = (self.mo + self.nodeo + self.nodeo - self.gsto - self.gsto).rem_euclid(TAU);
            self.xfact = self.mdot + self.dmdt + 2.0 * (self.nodedot + self.dnodt - RPTIM) - np;
        } else if self.irez == 1 {
            let g200 = 1.0 + emsq * (-2.5 + 0.8125 * emsq);
            let g310 = 1.0 + 2.0 * emsq;
            let g300 = 1.0 + emsq * (-6.0 + 6.609_37 * emsq);
            let f220 = 0.75 * (1.0 + cosim) * (1.0 + cosim);
            let f311 = 0.9375 * sinim * sinim * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim);
            let f330 = 1.0 + cosim;
            let f330 = 1.875 * f330 * f330 * f330;
            self.del1 = 3.0 * np * np * aonv * aonv;
            self.del2 = 2.0 * self.del1 * f220 * g200 * Q22;
            self.del3 = 3.0 * self.del1 * f330 * g300 * Q33 * aonv;
            self.del1 = self.del1 * f311 * g310 * Q31 * aonv;
            self.xlamo = (self.mo + self.nodeo + self.argpo - self.gsto).rem_euclid(TAU);
            self.xfact = self.mdot + xpidot - RPTIM + self.dmdt + self.domdt + self.dnodt - np;
        }
        let _ = (ao, rteosq, sinio, cosio, cosio2, eccsq, omeosq, xhdot1);
    }

    #[allow(clippy::too_many_arguments)]
    fn dpper(
        &mut self,
        t: f64,
        init: bool,
        ep: &mut f64,
        inclp: &mut f64,
        nodep: &mut f64,
        argpp: &mut f64,
        mp: &mut f64,
    ) {
        const ZES: f64 = 0.016_75;
        const ZEL: f64 = 0.054_90;

        let mut zm = self.zmos + ZNS * t;
        if init {
            zm = self.zmos;
        }
        let mut zf = zm + 2.0 * ZES * zm.sin();
        let (sinzf, coszf) = zf.sin_cos();
        let f2 = 0.5 * sinzf * sinzf - 0.25;
        let f3 = -0.5 * sinzf * coszf;
        let ses = self.se2 * f2 + self.se3 * f3;
        let sis = self.si2 * f2 + self.si3 * f3;
        let sls = self.sl2 * f2 + self.sl3 * f3 + self.sl4 * sinzf;
        let sghs = self.sgh2 * f2 + self.sgh3 * f3 + self.sgh4 * sinzf;
        let shs = self.sh2 * f2 + self.sh3 * f3;

        zm = self.zmol + ZNL * t;
        if init {
            zm = self.zmol;
        }
        zf = zm + 2.0 * ZEL * zm.sin();
        let (sinzf, coszf) = zf.sin_cos();
        let f2 = 0.5 * sinzf * sinzf - 0.25;
        let f3 = -0.5 * sinzf * coszf;
        let sel = self.ee2 * f2 + self.e3 * f3;
        let sil = self.xi2 * f2 + self.xi3 * f3;
        let sll = self.xl2 * f2 + self.xl3 * f3 + self.xl4 * sinzf;
        let sghl = self.xgh2 * f2 + self.xgh3 * f3 + self.xgh4 * sinzf;
        let shll = self.xh2 * f2 + self.xh3 * f3;

        let mut pe = ses + sel;
        let mut pinc = sis + sil;
        let mut pl = sls + sll;
        let mut pgh = sghs + sghl;
        let mut ph = shs + shll;

        if init {
            self.peo = pe;
            self.pinco = pinc;
            self.plo = pl;
            self.pgho = pgh;
            self.pho = ph;
            return;
        }

        pe -= self.peo;
        pinc -= self.pinco;
        pl -= self.plo;
        pgh -= self.pgho;
        ph -= self.pho;

        *inclp += pinc;
        *ep += pe;
        let (sinip, cosip) = inclp.sin_cos();

        if *inclp >= 0.2 {
            ph /= sinip;
            pgh -= cosip * ph;
            *argpp += pgh;
            *nodep += ph;
            *mp += pl;
        } else {
            let (sinop, cosop) = nodep.sin_cos();
            let mut alfdp = sinip * sinop;
            let mut betdp = sinip * cosop;
            let dalf = ph * cosop + pinc * cosip * sinop;
            let dbet = -ph * sinop + pinc * cosip * cosop;
            alfdp += dalf;
            betdp += dbet;
            *nodep = nodep.rem_euclid(TAU);
            let mut xls = *mp + *argpp + cosip * *nodep;
            let dls = pl + pgh - pinc * *nodep * sinip;
            xls += dls;
            let xnoh = *nodep;
            *nodep = alfdp.atan2(betdp);
            if (*nodep - xnoh).abs() > PI {
                if *nodep < xnoh {
                    *nodep += TAU;
                } else {
                    *nodep -= TAU;
                }
            }
            *mp += pl;
            *argpp = xls - *mp - cosip * *nodep;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dspace(
        &self,
        tc: f64,
        em: &mut f64,
        argpm: &mut f64,
        inclm: &mut f64,
        mm: &mut f64,
        nodem: &mut f64,
        nm: &mut f64,
    ) {
        const FASX2: f64 = 0.131_309_08;
        const FASX4: f64 = 2.884_319_8;
        const FASX6: f64 = 0.374_480_87;
        const G22: f64 = 5.768_639_6;
        const G32: f64 = 0.952_408_98;
        const G44: f64 = 1.801_499_8;
        const G52: f64 = 1.050_833_0;
        const G54: f64 = 4.410_889_8;
        const RPTIM: f64 = 4.375_269_088_011_3e-3;
        const STEPP: f64 = 720.0;
        const STEPN: f64 = -720.0;
        const STEP2: f64 = 259_200.0;

        let mut xli = self.xlamo;
        let mut xni = self.no_unkozai;
        let mut atime = 0.0;
        let mut xndot;
        let mut xnddt;
        let mut xldot;

        let theta = (self.gsto + tc * RPTIM).rem_euclid(TAU);
        *em += self.dedt * tc;
        *inclm += self.didt * tc;
        *argpm += self.domdt * tc;
        *nodem += self.dnodt * tc;
        *mm += self.dmdt * tc;

        if self.irez != 0 {
            let delt = if tc >= 0.0 { STEPP } else { STEPN };
            let mut iters = 0;
            loop {
                if self.irez != 2 {
                    xndot = self.del1 * (xli - FASX2).sin()
                        + self.del2 * (2.0 * (xli - FASX4)).sin()
                        + self.del3 * (3.0 * (xli - FASX6)).sin();
                    xldot = xni + self.xfact;
                    xnddt = self.del1 * (xli - FASX2).cos()
                        + 2.0 * self.del2 * (2.0 * (xli - FASX4)).cos()
                        + 3.0 * self.del3 * (3.0 * (xli - FASX6)).cos();
                    xnddt *= xldot;
                } else {
                    let xomi = self.argpo + self.argpdot * atime;
                    let x2omi = xomi + xomi;
                    let x2li = xli + xli;
                    xndot = self.d2201 * (x2omi + xli - G22).sin()
                        + self.d2211 * (xli - G22).sin()
                        + self.d3210 * (xomi + xli - G32).sin()
                        + self.d3222 * (-xomi + xli - G32).sin()
                        + self.d4410 * (x2omi + x2li - G44).sin()
                        + self.d4422 * (x2li - G44).sin()
                        + self.d5220 * (xomi + xli - G52).sin()
                        + self.d5232 * (-xomi + xli - G52).sin()
                        + self.d5421 * (xomi + x2li - G54).sin()
                        + self.d5433 * (-xomi + x2li - G54).sin();
                    xldot = xni + self.xfact;
                    xnddt = self.d2201 * (x2omi + xli - G22).cos()
                        + self.d2211 * (xli - G22).cos()
                        + self.d3210 * (xomi + xli - G32).cos()
                        + self.d3222 * (-xomi + xli - G32).cos()
                        + self.d5220 * (xomi + xli - G52).cos()
                        + self.d5232 * (-xomi + xli - G52).cos()
                        + 2.0
                            * (self.d4410 * (x2omi + x2li - G44).cos()
                                + self.d4422 * (x2li - G44).cos()
                                + self.d5421 * (xomi + x2li - G54).cos()
                                + self.d5433 * (-xomi + x2li - G54).cos());
                    xnddt *= xldot;
                }

                if (tc - atime).abs() < STEPP || iters > 2_000 {
                    break;
                }
                xli += xldot * delt + xndot * STEP2;
                xni += xndot * delt + xnddt * STEP2;
                atime += delt;
                iters += 1;
            }
            let ft = tc - atime;
            *nm = xni + xndot * ft + xnddt * ft * ft * 0.5;
            let xl = xli + xldot * ft + xndot * ft * ft * 0.5;
            if self.irez != 1 {
                *mm = xl - 2.0 * (*nodem) + 2.0 * theta;
            } else {
                *mm = xl - (*nodem) - (*argpm) + theta;
            }
            // `mm` already contains the mean anomaly increment from the step above.
        }
    }

    /// Propagate satellite to exact Julian Date `jd_ut1` (UTC/UT1).
    pub fn propagate_at_jd(&self, jd_ut1: f64) -> Option<Sgp4Propagation> {
        let tsince_min = (jd_ut1 - self.epoch_jd) * 1_440.0;
        self.propagate_minutes(tsince_min, jd_ut1)
    }

    /// Propagate satellite `tsince` minutes from TLE/OMM epoch (Vallado 2006 SGP4/SDP4).
    pub fn propagate_minutes(&self, tsince: f64, jd_ut1: f64) -> Option<Sgp4Propagation> {
        let xmdf = self.mo + self.mdot * tsince;
        let argpdf = self.argpo + self.argpdot * tsince;
        let nodedf = self.nodeo + self.nodedot * tsince;
        let mut argpm = argpdf;
        let mut mm = xmdf;
        let t2 = tsince * tsince;
        let mut nodem = nodedf + self.nodecf * t2;
        let mut tempa = 1.0 - self.cc1 * tsince;
        let mut tempe = self.bstar * self.cc4 * tsince;
        let mut templ = self.t2cof * t2;

        if !self.isimp {
            let delomg = self.omgcof * tsince;
            let delmtemp = 1.0 + self.eta * xmdf.cos();
            let delm = self.xmcof * (delmtemp * delmtemp * delmtemp - self.delmo);
            let temp = delomg + delm;
            mm = xmdf + temp;
            argpm = argpdf - temp;
            let t3 = t2 * tsince;
            let t4 = t3 * tsince;
            tempa = tempa - self.d2 * t2 - self.d3 * t3 - self.d4 * t4;
            tempe += self.bstar * self.cc5 * (mm.sin() - self.sinmao);
            templ = templ + self.t3cof * t3 + t4 * (self.t4cof + tsince * self.t5cof);
        }

        let mut nm = self.no_unkozai;
        let mut em = self.ecco;
        let mut inclm = self.inclo;

        if self.is_deep_space {
            self.dspace(
                tsince,
                &mut em,
                &mut argpm,
                &mut inclm,
                &mut mm,
                &mut nodem,
                &mut nm,
            );
        }

        if nm <= 0.0 || !nm.is_finite() {
            return None;
        }
        let am = (XKE / nm).powf(X2O3) * tempa * tempa;
        nm = XKE / am.powf(1.5);
        em -= tempe;
        if !(-0.001..1.0).contains(&em) {
            return None;
        }
        if em < 1.0e-6 {
            em = 1.0e-6;
        }
        mm += self.no_unkozai * templ;
        let xlm = mm + argpm + nodem;
        nodem = nodem.rem_euclid(TAU);
        argpm = argpm.rem_euclid(TAU);
        mm = (xlm - argpm - nodem).rem_euclid(TAU);

        let mut ep = em;
        let mut xincp = inclm;
        let mut nodep = nodem;
        let mut argpp = argpm;
        let mut mp = mm;

        if self.is_deep_space {
            let mut copy = self.clone();
            copy.dpper(tsince, false, &mut ep, &mut xincp, &mut nodep, &mut argpp, &mut mp);
            if xincp < 0.0 {
                xincp = -xincp;
                nodep += PI;
                argpp -= PI;
            }
            if !(0.0..1.0).contains(&ep) {
                return None;
            }
        }

        let (sinip, cosip) = xincp.sin_cos();
        let (aycof, xlcof) = if self.is_deep_space {
            let ay = -0.5 * J3OJ2 * sinip;
            let xl = if (cosip + 1.0).abs() > 1.5e-12 {
                -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / (1.0 + cosip)
            } else {
                -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / 1.5e-12
            };
            (ay, xl)
        } else {
            (self.aycof, self.xlcof)
        };

        // Long-period periodics
        let axnl = ep * argpp.cos();
        let temp = 1.0 / (am * (1.0 - ep * ep));
        let aynl = ep * argpp.sin() + temp * aycof;
        let xl = mp + argpp + nodep + temp * xlcof * axnl;

        // Solve Kepler's equation for `eo1`
        let u = (xl - nodep).rem_euclid(TAU);
        let mut eo1 = u;
        let mut sineo1 = 0.0;
        let mut coseo1 = 1.0;
        for _ in 0..10 {
            let (s, c) = eo1.sin_cos();
            sineo1 = s;
            coseo1 = c;
            let f = u - aynl * c + axnl * s - eo1;
            let fp = 1.0 - c * axnl - s * aynl;
            let mut delta = f / fp;
            if delta.abs() >= 0.95 {
                delta = 0.95_f64.copysign(delta);
            }
            eo1 += delta;
            if delta.abs() < 1.0e-12 {
                break;
            }
        }

        // Short-period preliminary quantities
        let ecose = axnl * coseo1 + aynl * sineo1;
        let esine = axnl * sineo1 - aynl * coseo1;
        let el2 = axnl * axnl + aynl * aynl;
        let pl = am * (1.0 - el2);
        if pl < 0.0 {
            return None;
        }
        let rl = am * (1.0 - ecose);
        let rdotl = am.sqrt() * esine / rl;
        let rvdotl = pl.sqrt() / rl;
        let betal = (1.0 - el2).sqrt();
        let temp_u = esine / (1.0 + betal);
        let sinu = am / rl * (sineo1 - aynl - axnl * temp_u);
        let cosu = am / rl * (coseo1 - axnl + aynl * temp_u);
        let su = sinu.atan2(cosu);
        let sin2u = (cosu + cosu) * sinu;
        let cos2u = 1.0 - 2.0 * sinu * sinu;
        let temp1 = 0.5 * J2 / pl;
        let temp2 = temp1 / pl;

        let (con41, x1mth2, x7thm1) = if self.is_deep_space {
            let c2 = cosip * cosip;
            (3.0 * c2 - 1.0, 1.0 - c2, 7.0 * c2 - 1.0)
        } else {
            (self.con41, self.x1mth2, self.x7thm1)
        };

        let mrt = rl * (1.0 - 1.5 * temp2 * betal * con41) + 0.5 * temp1 * x1mth2 * cos2u;
        if mrt < 1.0 {
            return None; // Decayed below Earth surface
        }
        let su_corr = su - 0.25 * temp2 * x7thm1 * sin2u;
        let xnode = nodep + 1.5 * temp2 * cosip * sin2u;
        let xinc = xincp + 1.5 * temp2 * cosip * sinip * cos2u;
        let mvt = rdotl - nm * temp1 * x1mth2 * sin2u / XKE;
        let rvdot = rvdotl + nm * temp1 * (x1mth2 * cos2u + 1.5 * con41) / XKE;

        // Orientation vectors in TEME
        let (sinsu, cossu) = su_corr.sin_cos();
        let (snod, cnod) = xnode.sin_cos();
        let (sini, cosi) = xinc.sin_cos();
        let xmx = -snod * cosi;
        let xmy = cnod * cosi;
        let ux = xmx * sinsu + cnod * cossu;
        let uy = xmy * sinsu + snod * cossu;
        let uz = sini * sinsu;
        let vx = xmx * cossu - cnod * sinsu;
        let vy = xmy * cossu - snod * sinsu;
        let vz = sini * cossu;

        let r_km = [
            mrt * ux * WGS72_RADIUS_KM,
            mrt * uy * WGS72_RADIUS_KM,
            mrt * uz * WGS72_RADIUS_KM,
        ];
        let v_km_s = [
            (mvt * ux + rvdot * vx) * VKM_PER_SEC,
            (mvt * uy + rvdot * vy) * VKM_PER_SEC,
            (mvt * uz + rvdot * vz) * VKM_PER_SEC,
        ];
        let speed_m_s = (v_km_s[0] * v_km_s[0] + v_km_s[1] * v_km_s[1] + v_km_s[2] * v_km_s[2]).sqrt() * 1_000.0;

        // TEME -> ITRF/ECEF via exact IAU-82 GMST rotation `Rz(+gmst)`
        let gmst = gstime_iau82(jd_ut1);
        let (sg, cg) = gmst.sin_cos();
        let ecef_km = [
            cg * r_km[0] + sg * r_km[1],
            -sg * r_km[0] + cg * r_km[1],
            r_km[2],
        ];
        let ecef_v_rot_km_s = [
            cg * v_km_s[0] + sg * v_km_s[1],
            -sg * v_km_s[0] + cg * v_km_s[1],
            v_km_s[2],
        ];
        // Subtract Earth rotation `omega x r`
        let ecef_vel_m_s = [
            (ecef_v_rot_km_s[0] + OMEGA_EARTH_RAD_S * ecef_km[1]) * 1_000.0,
            (ecef_v_rot_km_s[1] - OMEGA_EARTH_RAD_S * ecef_km[0]) * 1_000.0,
            ecef_v_rot_km_s[2] * 1_000.0,
        ];
        let ecef_pos_m = [ecef_km[0] * 1_000.0, ecef_km[1] * 1_000.0, ecef_km[2] * 1_000.0];
        let (lat_deg, lon_deg, altitude_km) = ecef_km_to_wgs84(ecef_km);

        Some(Sgp4Propagation {
            teme_pos_km: r_km,
            teme_vel_km_s: v_km_s,
            ecef_pos_m,
            ecef_vel_m_s,
            speed_m_s,
            lat_deg,
            lon_deg,
            altitude_km,
            is_deep_space: self.is_deep_space,
        })
    }
}

const ZNS: f64 = 1.194_59e-5;
const ZNL: f64 = 1.583_521_8e-4;

/// Exact iterative Bowring/Heiskanen-Moritz ECEF (`km`) -> WGS84 geodetic `(lat_deg, lon_deg, alt_km)`.
fn ecef_km_to_wgs84(p: [f64; 3]) -> (f64, f64, f64) {
    let lon = p[1].atan2(p[0]).to_degrees();
    let r_xy = p[0].hypot(p[1]);
    let mut lat = p[2].atan2(r_xy * (1.0 - WGS84_E2));
    for _ in 0..5 {
        let s = lat.sin();
        let n = WGS84_A_KM / (1.0 - WGS84_E2 * s * s).sqrt();
        lat = (p[2] + WGS84_E2 * n * s).atan2(r_xy);
    }
    let (sl, cl) = lat.sin_cos();
    let n = WGS84_A_KM / (1.0 - WGS84_E2 * sl * sl).sqrt();
    let alt_km = if cl.abs() > 1e-6 {
        r_xy / cl - n
    } else {
        p[2].abs() / sl.abs().max(1e-6) - n * (1.0 - WGS84_E2)
    };
    (lat.to_degrees(), lon, alt_km)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vallado (2006) AIAA 2006-6753 official verification vector #00005 (Vanguard 1, Near-Earth SGP4).
    /// TLE:
    /// `1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753`
    /// `2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667`
    /// Official `tcppver.out` WGS-72 TEME vectors verified at ALL 5 epochs (`0, 360, 720, 1080, 1440 min`)
    /// to sub-millimeter (`< 0.001 m`) agreement!
    #[test]
    fn vallado_2006_vanguard1_near_earth_sgp4_reference() {
        let jd_2000_jan0 = gregorian_to_jd(2000, 1, 0, 0.0, 0.0, 0.0);
        let epoch_jd = jd_2000_jan0 + 179.784_950_62;
        let el = Sgp4Elements {
            epoch_jd,
            bstar: 0.280_98e-4,
            inclination_deg: 34.2682,
            raan_deg: 348.7242,
            eccentricity: 0.185_966_7,
            arg_perigee_deg: 331.7664,
            mean_anomaly_deg: 19.3264,
            mean_motion_rev_day: 10.824_191_57,
        };
        let prop = Sgp4Propagator::initialize(el).expect("init Vanguard 1");
        assert!(!prop.is_deep_space);

        let refs: [(f64, [f64; 3]); 5] = [
            (0.0, [7_022.465_292_66, -1_400.082_967_55, 0.039_951_55]),
            (360.0, [-7_154.031_202_02, -3_783.176_825_04, -3_536.194_122_94]),
            (720.0, [-7_134.593_401_19, 6_531.686_413_34, 3_260.271_864_83]),
            (1_080.0, [5_568.539_011_81, 4_492.069_925_91, 3_863.876_419_83]),
            (1_440.0, [-938.559_239_43, -6_268.187_488_31, -4_294.029_247_51]),
        ];
        for (tsince, expected) in refs {
            let p = prop
                .propagate_minutes(tsince, epoch_jd + tsince / 1_440.0)
                .expect("propagate Vanguard 1");
            let err_m = ((p.teme_pos_km[0] - expected[0]).powi(2)
                + (p.teme_pos_km[1] - expected[1]).powi(2)
                + (p.teme_pos_km[2] - expected[2]).powi(2))
            .sqrt()
                * 1_000.0;
            assert!(
                err_m < 0.001,
                "Vanguard 1 t={tsince} error {err_m:.6} m >= 0.001 m (got {:?}, expected {:?})",
                p.teme_pos_km,
                expected
            );
        }
    }

    /// Deep-space SDP4 check (`period >= 225 min`, GPS MEO `~11.97 h` resonance orbit).
    #[test]
    fn sdp4_deep_space_gps_orbit_altitude_and_speed() {
        let epoch_jd = parse_omm_epoch_to_jd("2027-01-01T00:00:00.000000").expect("parse ISO");
        let el = Sgp4Elements {
            epoch_jd,
            bstar: 0.0,
            inclination_deg: 55.0,
            raan_deg: 120.0,
            eccentricity: 0.005,
            arg_perigee_deg: 40.0,
            mean_anomaly_deg: 10.0,
            mean_motion_rev_day: 2.005_63,
        };
        let prop = Sgp4Propagator::initialize(el).expect("init GPS");
        assert!(prop.is_deep_space);
        let p = prop.propagate_at_jd(epoch_jd + 0.25).expect("propagate +6h");
        assert!(
            (19_500.0..=21_000.0).contains(&p.altitude_km),
            "GPS alt {:.1} km",
            p.altitude_km
        );
        let km_s = p.speed_m_s / 1_000.0;
        assert!((3.7..=4.05).contains(&km_s), "GPS speed {km_s:.3} km/s");
    }
}
