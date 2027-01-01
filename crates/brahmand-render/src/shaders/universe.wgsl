// Brahmand — 1:1 True-Scale Hyper-Realistic Physically-Based WGSL Universe Shaders
// (Apple Silicon Metal / Vulkan / DX12 / OpenXR, Adaptive Tier 0..3 LOD)

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    /// Camera forward (xyz), fov_tan (w)
    cam_forward: vec4<f32>,
    /// Camera right (xyz), aspect (w)
    cam_right: vec4<f32>,
    /// Camera up (xyz), live_sky_mode (w: 0.0 = Space, 1.0 = Live Earth Sky)
    cam_up: vec4<f32>,
    /// Local zenith in ICRS (xyz), sun_apparent_alt_rad (w)
    zenith_sun: vec4<f32>,
    /// Direction from camera toward Sun in ICRS (xyz), elapsed_time_s (w)
    sun_dir_time: vec4<f32>,
    /// Viewport dimensions in pixels: (width, height, 1/width, 1/height)
    viewport_px: vec4<f32>,
    /// Camera position relative to Sun in ICRS AU (xyz), asteroid_visibility / cosmic_scale (w)
    cam_rel_sun_au: vec4<f32>,
    /// Camera 3D ICRS position in parsecs relative to Sol (xyz), diffuse starless Milky Way opacity (w)
    cam_pos_pc_fade: vec4<f32>,
};

struct SolarUniforms {
    /// x = active_region_count (0..16), y = solar_time_days, z = shader_lod (0.0..3.0), w = star_teff_k
    params: vec4<f32>,
    /// rgb = Planckian star photosphere color tint, w = corona_strength
    star_tint_corona: vec4<f32>,
    /// Live NOAA SWPC active regions: (lat_rad, lon_rad, angular_radius_rad, magnetic_activity_intensity)
    regions: array<vec4<f32>, 16>,
};

struct BodyUniforms {
    /// Model matrix in virtual camera-relative space (exact triaxial (a,b,c) radii & IAU rotation!)
    model: mat4x4<f32>,
    /// Body-fixed -> ICRS rotation matrix
    rot_icrs: mat4x4<f32>,
    /// Unit direction from body center toward Sun/Host Star in ICRS (xyz),
    /// body_kind (w: 0=Rocky, 1=Earth, 2=GasGiant, 3=Sun/Star, 4=Saturn, 5=Exoplanet)
    sun_dir_kind: vec4<f32>,
    /// Atmosphere Rayleigh scatter RGB (xyz), atmosphere_strength (w)
    atmo_color_strength: vec4<f32>,
    /// Earth: Moon pos in BF norm (xyz), moon_radius_norm (w) for LIVE SOLAR ECLIPSES!
    /// Exoplanet: (t_eq_k, radius_earth, seed_phase, is_habitable)
    eclipse_moon: vec4<f32>,
    /// x = sun_ang_rad, y = has_clouds, z = has_night_lights, w = oblate_c_over_a
    extra_params: vec4<f32>,
    /// x = altitude_over_radius_norm (for altitude-aware deep-zoom detail!), y = detail_strength, z = unused, w = unused
    zoom_params: vec4<f32>,
};

struct PatchUniforms {
    /// Geographic patch bounds in radians: (lat_min, lat_max, lon_min, lon_max)
    lat_lon_rad: vec4<f32>,
    /// Imagery sub-UV crop inside cached ancestor/exact tile: (u0, v0, u1, v1)
    imagery_uv: vec4<f32>,
    /// Terrarium DEM sub-UV crop inside cached tile: (u0, v0, u1, v1)
    dem_uv: vec4<f32>,
    /// x = imagery_atlas_layer, y = dem_atlas_layer, z = has_dem (>0.5), w = dem_scale_over_r_eq
    atlas_params: vec4<f32>,
    /// Exact f64-computed body-center relative to camera in virtual units (xyz), body_radius_virt (w)
    body_center_virt: vec4<f32>,
    /// x = is_web_mercator (>0.5), y = skirt_drop_norm, z = patch_blend_alpha, w = cdlod_morph
    patch_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var sky_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> solar: SolarUniforms;

@group(1) @binding(0) var<uniform> body: BodyUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var night_tex: texture_2d<f32>;
@group(1) @binding(3) var cloud_tex: texture_2d<f32>;
@group(1) @binding(4) var ring_tex: texture_2d<f32>;

@group(2) @binding(0) var<uniform> patch_u: PatchUniforms;
@group(2) @binding(1) var tile_atlas: texture_2d_array<f32>;
@group(2) @binding(2) var clamp_sampler: sampler;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact IAU J2000 ICRS Equatorial -> Galactic coordinate transform
fn icrs_to_galactic(d: vec3<f32>) -> vec3<f32> {
    let gx = dot(d, vec3<f32>(-0.05487556, -0.87343709, -0.48383502));
    let gy = dot(d, vec3<f32>( 0.49410943, -0.44482963,  0.74698225));
    let gz = dot(d, vec3<f32>(-0.86766615, -0.19807637,  0.45598378));
    return normalize(vec3<f32>(gx, gy, gz));
}

// =========================================================================
// FAST 3D SPHERE-SPACE PROCEDURAL NOISE & VORONOI (ZERO POLE PINCHING!)
// =========================================================================
fn hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

fn hash33(p_in: vec3<f32>) -> vec3<f32> {
    var p = fract(p_in * vec3<f32>(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

fn noise3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn fbm3d(p_in: vec3<f32>, octaves: i32) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 5; i = i + 1) {
        if (i >= octaves) {
            break;
        }
        val += amp * noise3d(p);
        p = p * 2.04 + vec3<f32>(17.3, 31.7, 11.1);
        amp *= 0.5;
    }
    return val;
}

// 3D Cellular Voronoi returning (f1_dist, edge_dist = f2 - f1) for boiling solar convection granules!
fn voronoi_granules(p: vec3<f32>, phase: f32) -> vec2<f32> {
    let i = floor(p);
    let f = fract(p);
    var f1 = 8.0;
    var f2 = 8.0;
    for (var z = -1; z <= 1; z = z + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let g = vec3<f32>(f32(x), f32(y), f32(z));
                let rnd = hash33(i + g);
                let cell = 0.5 + 0.38 * sin(phase + TAU * rnd);
                let d_vec = g + cell - f;
                let d = dot(d_vec, d_vec);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    return vec2<f32>(sqrt(f1), sqrt(f2) - sqrt(f1));
}

// =========================================================================
// PASS 1: REAL MILKY WAY GALACTIC DOME + LIVE EARTH SKY ATMOSPHERE
// =========================================================================
struct SkyVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) vid: u32) -> SkyVsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    let p = pts[vid];
    var out: SkyVsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn sky_fs(in: SkyVsOut) -> @location(0) vec4<f32> {
    let fov_tan = frame.cam_forward.w;
    let aspect = frame.cam_right.w;
    let ray_dir = normalize(
        frame.cam_forward.xyz
        + frame.cam_right.xyz * (in.ndc.x * fov_tan * aspect)
        + frame.cam_up.xyz * (in.ndc.y * fov_tan)
    );

    let gal = icrs_to_galactic(ray_dir);
    let u = fract(atan2(gal.y, gal.x) / TAU + 0.5);
    let v = clamp(acos(clamp(gal.z, -1.0, 1.0)) / PI, 0.001, 0.999);
    let uv0 = vec2<f32>(u, v);
    let milky_c = textureSample(sky_tex, linear_sampler, uv0).rgb;
    // Build 209: Crisp detail-preserving unsharp contrast + dark Great-Rift dust-lane definition
    // on NASA SVS #4851 starless Milky Way (zero muddy blur, zero procedural fake stars!).
    let du = 0.00065;
    let dv = 0.0012;
    let blur4 = 0.25 * (
        textureSample(sky_tex, linear_sampler, vec2<f32>(fract(u + du), v)).rgb
      + textureSample(sky_tex, linear_sampler, vec2<f32>(fract(u - du), v)).rgb
      + textureSample(sky_tex, linear_sampler, vec2<f32>(u, clamp(v + dv, 0.001, 0.999))).rgb
      + textureSample(sky_tex, linear_sampler, vec2<f32>(u, clamp(v - dv, 0.001, 0.999))).rgb
    );
    let milky_sharp = max(milky_c + (milky_c - blur4) * 1.15, vec3<f32>(0.0));
    // Subtle dark molecular dust filaments along the Galactic plane (`|b| < 18 deg`) for razor-sharp depth!
    let plane_mask = exp(-gal.z * gal.z * 26.0);
    let dust_f = fbm3d(gal * 22.0 + vec3<f32>(3.1, -1.7, 5.4), 3);
    let dust_absorb = 1.0 - plane_mask * smoothstep(0.46, 0.78, dust_f) * 0.42;
    // Subtle warm golden Galactic Center glow toward `l = 0, b = 0` (`gal.x > 0`)
    let gc_align = max(gal.x, 0.0);
    let gc_bulge = pow(gc_align, 18.0) * exp(-gal.z * gal.z * 48.0) * vec3<f32>(0.34, 0.24, 0.12);

    var color = (pow(milky_sharp, vec3<f32>(1.14)) * dust_absorb * 0.88 + gc_bulge) * frame.cam_pos_pc_fade.w;

    // Physical additive distant solar glare in space (subtle so close-up Sun corona shines cleanly)
    let sun_dir = normalize(frame.sun_dir_time.xyz);
    let cos_sun = max(dot(ray_dir, sun_dir), 0.0);
    let sun_vis = select(1.0, smoothstep(-0.02, 0.015, frame.zenith_sun.w), frame.cam_up.w > 0.5);
    let corona_col = solar.star_tint_corona.rgb;
    let corona_amp = solar.star_tint_corona.w;
    let glare = (pow(cos_sun, 220.0) * corona_col * vec3<f32>(1.0, 0.80, 0.52) * 0.34
               + pow(cos_sun, 2400.0) * corona_col * 1.9) * sun_vis * corona_amp;
    color += glare;

    if (frame.cam_up.w > 0.5) {
        let zenith = normalize(frame.zenith_sun.xyz);
        let elev = dot(ray_dir, zenith);
        let sun_alt = frame.zenith_sun.w;

        if (elev < 0.0) {
            let ground_lit = clamp((sun_alt + 0.18) * 3.0, 0.02, 0.45);
            let ground = vec3<f32>(0.04, 0.06, 0.05) * ground_lit;
            return vec4<f32>(aces_tonemap(ground), 1.0);
        }

        let airmass = 1.0 / max(elev + 0.08, 0.08);
        let day_factor = smoothstep(-0.22, 0.14, sun_alt);
        let twilight_factor = smoothstep(-0.30, -0.02, sun_alt) * (1.0 - smoothstep(0.02, 0.25, sun_alt));

        let rayleigh_day = mix(
            vec3<f32>(0.10, 0.30, 0.72),
            vec3<f32>(0.55, 0.76, 0.96),
            clamp(1.0 - pow(elev, 0.45), 0.0, 1.0)
        );
        let horizon_glow = exp(-elev * 7.5) * (0.35 + 0.65 * pow(max(dot(ray_dir, sun_dir), 0.0), 3.0));
        let twilight_col = vec3<f32>(0.98, 0.42, 0.18) * horizon_glow * twilight_factor * 1.4
                         + vec3<f32>(0.04, 0.08, 0.18) * twilight_factor * (1.0 - elev * 0.4);
        let night_airglow = vec3<f32>(0.008, 0.015, 0.028) * clamp(airmass * 0.15, 0.15, 1.0);

        let star_vis = (1.0 - day_factor * 0.985) * exp(-0.18 * (airmass - 1.0));
        let sky_rad = color * star_vis + rayleigh_day * day_factor * 1.25 + twilight_col + night_airglow;
        return vec4<f32>(aces_tonemap(sky_rad), 1.0);
    }

    return vec4<f32>(aces_tonemap(color), 1.0);
}

// =========================================================================
// PASS 2: HYPER-REALISTIC SUN (BOILING CONVECTION + LIVE NOAA SUNSPOTS),
//         DEEP-ZOOM PLANETS, MOONS & EXOPLANETS
// =========================================================================
struct PlanetVsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct PlanetVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rel_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) body_pos_unit: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn planet_vs(in: PlanetVsIn) -> PlanetVsOut {
    var out: PlanetVsOut;
    let wpos = body.model * vec4<f32>(in.position, 1.0);
    out.clip_pos = frame.view_proj * wpos;
    out.world_rel_pos = wpos.xyz;
    let oblate_n = normalize(vec3<f32>(in.normal.x, in.normal.y, in.normal.z / max(body.extra_params.w, 0.5)));
    out.world_normal = normalize((body.rot_icrs * vec4<f32>(oblate_n, 0.0)).xyz);
    out.body_pos_unit = in.position;
    out.uv = in.uv;
    return out;
}

// Evaluate Hyper-Realistic Physically Grounded Solar / Stellar Photosphere (Pillar B!)
fn shade_hyper_realistic_star(p_unit_in: vec3<f32>, n: vec3<f32>, v: vec3<f32>, base_tex: vec3<f32>) -> vec3<f32> {
    let p_unit = normalize(p_unit_in);
    let mu = clamp(dot(n, v), 0.0, 1.0);
    let t_anim = frame.sun_dir_time.w;
    let lod = solar.params.z; // 0 = Tier 0 Legacy, 1 = Balanced, 2 = High, 3 = Cinema

    // 1. Snodgrass & Ulrich (1990) solar differential rotation: ω(φ) = 14.713 - 2.396 sin²φ - 1.787 sin⁴φ deg/day
    let sin_lat = clamp(p_unit.z, -1.0, 1.0);
    let sin2 = sin_lat * sin_lat;
    let omega_deg_day = 14.713 - 2.396 * sin2 - 1.787 * sin2 * sin2;
    let diff_shift = radians((omega_deg_day - 14.18) * solar.params.y * 0.25) + t_anim * 0.004 * (omega_deg_day / 14.713);
    let c_sh = cos(diff_shift);
    let s_sh = sin(diff_shift);
    let p_rot = vec3<f32>(
        p_unit.x * c_sh - p_unit.y * s_sh,
        p_unit.x * s_sh + p_unit.y * c_sh,
        p_unit.z
    );

    // 2. Multi-Octave Boiling Convective Photosphere (Supergranulation + Cellular Plasma Granules)
    let fbm_oct = select(2, select(3, 5, lod >= 2.0), lod >= 1.0);
    let warp_v = vec3<f32>(
        fbm3d(p_rot * 4.2 + vec3<f32>(0.0, t_anim * 0.04, 0.0), fbm_oct) - 0.5,
        fbm3d(p_rot * 4.2 + vec3<f32>(11.4, -t_anim * 0.03, 5.2), fbm_oct) - 0.5,
        fbm3d(p_rot * 4.2 + vec3<f32>(-7.1, 3.8, t_anim * 0.035), fbm_oct) - 0.5
    );
    let p_warped = normalize(p_rot + warp_v * 0.09);

    // Supergranulation magnetic network (large ~30 Mm bright convective cells)
    let supergran = fbm3d(p_warped * 9.5 + vec3<f32>(t_anim * 0.03, -t_anim * 0.02, 0.0), fbm_oct);
    // Fine boiling photospheric granulation (bright rising plasma centers + darker intergranular lanes!)
    var gran_bright = 0.55;
    var lane_dark = 0.0;
    if (lod >= 0.5) {
        let vor1 = voronoi_granules(p_warped * 24.0, t_anim * 0.45);
        let cell_core = smoothstep(0.04, 0.28, vor1.y); // bright inside granule, dark along intergranular border!
        var fine = cell_core;
        if (lod >= 2.0) {
            let vor2 = voronoi_granules(p_warped * 54.0 + warp_v * 2.5, t_anim * 0.75);
            fine = mix(cell_core, smoothstep(0.03, 0.24, vor2.y), 0.38);
        }
        gran_bright = 0.42 + 0.58 * fine;
        lane_dark = (1.0 - fine) * 0.35;
    } else {
        // Tier 0 lightweight fast convection approximation (zero Voronoi loop!)
        let fast_g = fbm3d(p_warped * 22.0 + vec3<f32>(t_anim * 0.06, 0.0, 0.0), 2);
        gran_bright = 0.5 + 0.5 * smoothstep(0.25, 0.75, fast_g);
        lane_dark = (1.0 - gran_bright) * 0.28;
    }

    // Subtle real NASA SDO texture luminance modulation blended with live 3D convection
    let tex_luma = dot(base_tex, vec3<f32>(0.299, 0.587, 0.114));
    let conv_temp = clamp(
        0.58 * gran_bright + 0.32 * supergran + 0.18 * (tex_luma - 0.5) - lane_dark * 0.45,
        0.08,
        1.25
    );

    // 3. LIVE NOAA SWPC DARK SUNSPOTS (Umbra + Striated Radial Penumbra + Bright Magnetic Faculae!)
    var spot_darken = 1.0;
    var faculae_glow = 0.0;
    let reg_count = i32(clamp(solar.params.x, 0.0, 16.0));
    let up_ref = vec3<f32>(0.0, 0.0, 1.0);
    for (var i = 0; i < 16; i = i + 1) {
        if (i >= reg_count) {
            break;
        }
        let reg = solar.regions[i];
        let r_lat = reg.x;
        let r_lon = reg.y;
        let r_ang = max(reg.z, 0.015);
        let activity = reg.w;

        let cl = cos(r_lat);
        let s_pos = vec3<f32>(cl * cos(r_lon), cl * sin(r_lon), sin(r_lat));
        let cos_d = clamp(dot(p_unit, s_pos), -1.0, 1.0);
        // Fast dot-product reject far from this active region!
        if (cos_d < cos(r_ang * 4.5)) {
            continue;
        }
        let ang_d = acos(cos_d);
        let east_s = normalize(cross(up_ref, s_pos));
        let north_s = normalize(cross(s_pos, east_s));
        let rel = p_unit - s_pos * cos_d;
        let lx = dot(rel, east_s) / r_ang;
        let ly = dot(rel, north_s) / r_ang;

        // Bipolar leading + trailing spot pair perturbed by magnetic noise
        let spot_warp = (noise3d(p_unit * 42.0 + vec3<f32>(f32(i) * 3.7, 0.0, 0.0)) - 0.5) * 0.32;
        let d_lead = length(vec2<f32>(lx + 0.34, ly * 1.12)) + spot_warp * 0.45;
        let d_trail = length(vec2<f32>(lx - 0.42, ly * 1.25 - 0.08)) * 1.22 + spot_warp * 0.40;
        let d_eff = min(d_lead, d_trail);

        // Radial magnetic penumbral fibrils!
        let az = atan2(ly, lx + 0.20);
        let fibrils = 0.5 + 0.5 * sin(az * 26.0 + noise3d(p_unit * 68.0) * 6.0);

        // Deep cool dark Umbra core (~3,600 K charred magnetic core!)
        let umbra_mask = 1.0 - smoothstep(0.32, 0.58, d_eff);
        // Striated Penumbra filament ring (~4,900 K radial magnetic fibrils!)
        let penumbra_ring = (1.0 - smoothstep(0.50, 1.24, d_eff)) * smoothstep(0.26, 0.48, d_eff);
        let penumbra_att = mix(0.18, 0.62, fibrils);

        let local_att = mix(1.0, penumbra_att, penumbra_ring);
        let final_att = mix(local_att, 0.025, umbra_mask);
        spot_darken = min(spot_darken, final_att);

        // Bright magnetic Faculae / Plage network encircling the active region (brightest near limb!)
        let plage_band = smoothstep(0.95, 1.55, ang_d / r_ang) * (1.0 - smoothstep(1.8, 3.8, ang_d / r_ang));
        let plage_net = smoothstep(0.34, 0.76, supergran);
        let limb_boost = 0.55 + 0.95 * (1.0 - mu);
        faculae_glow += plage_band * plage_net * activity * limb_boost * 0.78;
    }

    // 4. Physical Wavelength-Dependent Eddington / Neckel-Labs Solar Limb Darkening!
    //    5,778 K golden-white center -> blazing solar amber -> deep molten crimson-orange limb
    let one_m_mu = 1.0 - mu;
    let limb_rgb = vec3<f32>(
        1.0 - 0.50 * one_m_mu - 0.24 * one_m_mu * one_m_mu,
        1.0 - 0.72 * one_m_mu - 0.22 * one_m_mu * one_m_mu,
        1.0 - 0.88 * one_m_mu - 0.12 * one_m_mu * one_m_mu
    );

    // Thermal plasma color ramp: charred crimson-brown intergranular lanes -> molten orange-gold -> blazing white-gold core
    let tint = solar.star_tint_corona.rgb;
    let cool_plasma = vec3<f32>(0.76, 0.14, 0.015) * tint;
    let mid_plasma  = vec3<f32>(1.04, 0.52, 0.09) * tint;
    let hot_blend   = select(0.50, 0.22, solar.params.w < 3800.0);
    let hot_plasma  = vec3<f32>(1.12, 0.96, 0.76) * mix(tint, vec3<f32>(1.0, 0.92, 0.78), hot_blend);

    var photosphere = mix(cool_plasma, mid_plasma, smoothstep(0.18, 0.64, conv_temp));
    photosphere = mix(photosphere, hot_plasma, smoothstep(0.60, 1.04, conv_temp));

    // Apply dark sunspot umbra/penumbra cooling (velvety deep charcoal-ember core) + faculae brightening
    let umbra_ember = vec3<f32>(0.035, 0.006, 0.001) * tint;
    photosphere = mix(umbra_ember, photosphere, spot_darken);
    photosphere += vec3<f32>(1.0, 0.90, 0.70) * tint * faculae_glow;

    // Subtle fiery chromospheric rim emission at grazing angles (mu < 0.25)
    let chromo_rim = pow(1.0 - mu, 4.2) * vec3<f32>(1.0, 0.24, 0.05) * tint * 1.15;

    return photosphere * limb_rgb * 1.92 + chromo_rim;
}

@fragment
fn planet_fs(in: PlanetVsOut) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    let v = normalize(-in.world_rel_pos);
    let l = normalize(body.sun_dir_kind.xyz);
    let body_kind = body.sun_dir_kind.w;
    let p_unit = normalize(in.body_pos_unit);
    let lod = solar.params.z;

    let albedo_raw = textureSample(albedo_tex, linear_sampler, in.uv).rgb;

    // --- HYPER-REALISTIC SUN & EXOPLANET HOST STARS (body_kind == 3.0) ---
    if (body_kind > 2.5 && body_kind < 3.5) {
        let hdr = shade_hyper_realistic_star(p_unit, n, v, albedo_raw);
        return vec4<f32>(aces_tonemap(hdr), 1.0);
    }

    // --- CONFIRMED EXOPLANET PHYSICAL SHADING (body_kind == 5.0) ---
    if (body_kind > 4.5) {
        let t_eq = body.eclipse_moon.x;
        let r_earth = body.eclipse_moon.y;
        let seed = body.eclipse_moon.z;
        let is_hz = body.eclipse_moon.w;
        let ndotl_e = dot(n, l);
        let ndotv_e = clamp(dot(n, v), 0.0, 1.0);

        let p_s = p_unit * 4.5 + vec3<f32>(seed * 13.7, seed * 7.3, seed * 5.1);
        let h1 = fbm3d(p_s, select(2, 4, lod >= 1.0));
        let h2 = fbm3d(p_s * 3.2 + vec3<f32>(h1 * 1.4), select(2, 4, lod >= 2.0));
        let lat_abs = abs(p_unit.z);

        var exo_col = vec3<f32>(0.55, 0.50, 0.45);
        var emissive = vec3<f32>(0.0);
        var spec_mask = 0.0;

        if (r_earth > 3.8) {
            // Gas / Ice Giant exoplanet: rich zonal bands + turbulent storms!
            let band = sin(p_unit.z * 18.0 + h1 * 4.5 + seed * 3.0) * 0.5 + 0.5;
            let warm = smoothstep(300.0, 1100.0, t_eq);
            let cold_col = mix(vec3<f32>(0.22, 0.44, 0.78), vec3<f32>(0.76, 0.84, 0.92), band);
            let hot_col = mix(vec3<f32>(0.68, 0.34, 0.16), vec3<f32>(0.92, 0.76, 0.54), band);
            exo_col = mix(cold_col, hot_col, warm) * (0.82 + 0.36 * h2);
            if (t_eq > 1100.0) {
                emissive = vec3<f32>(0.95, 0.30, 0.06) * smoothstep(1100.0, 2200.0, t_eq) * (0.4 + 0.6 * h2) * 0.65;
            }
        } else if (t_eq > 850.0) {
            // Molten lava / scorched rocky world (e.g., ultra-short-period super-Earth!)
            let crust = smoothstep(0.32, 0.62, h2);
            exo_col = mix(vec3<f32>(0.16, 0.13, 0.12), vec3<f32>(0.36, 0.28, 0.24), crust);
            let magma = (1.0 - crust) * smoothstep(0.45, 0.85, h1);
            emissive = vec3<f32>(1.0, 0.36, 0.05) * magma * 1.45;
        } else if (is_hz > 0.5 || (t_eq >= 195.0 && t_eq <= 365.0)) {
            // Temperate Habitable-Zone terrestrial world (continents, specular oceans, polar ice, clouds!)
            let is_land = smoothstep(0.46, 0.53, h1);
            let ocean_col = mix(vec3<f32>(0.03, 0.12, 0.28), vec3<f32>(0.08, 0.28, 0.48), h2);
            let land_col = mix(vec3<f32>(0.16, 0.34, 0.18), vec3<f32>(0.54, 0.46, 0.32), smoothstep(0.45, 0.78, h2));
            exo_col = mix(ocean_col, land_col, is_land);
            let ice = smoothstep(0.66, 0.82, lat_abs + (h2 - 0.5) * 0.18);
            exo_col = mix(exo_col, vec3<f32>(0.88, 0.92, 0.96), ice);
            let clouds_e = smoothstep(0.50, 0.78, fbm3d(p_s * 1.6 + vec3<f32>(frame.sun_dir_time.w * 0.01, 4.2, 0.0), 3));
            exo_col = mix(exo_col, vec3<f32>(0.94, 0.96, 0.98), clouds_e * 0.58);
            spec_mask = (1.0 - is_land) * (1.0 - ice) * (1.0 - clouds_e);
        } else if (t_eq < 195.0) {
            // Cryogenic ice world (fractured Europa/Enceladus crust)
            let ridge = abs(h2 - 0.5) * 2.0;
            exo_col = mix(vec3<f32>(0.52, 0.64, 0.76), vec3<f32>(0.84, 0.90, 0.96), smoothstep(0.12, 0.55, ridge));
        } else {
            // Warm desert / Venusian super-Earth
            exo_col = mix(vec3<f32>(0.54, 0.34, 0.22), vec3<f32>(0.82, 0.66, 0.44), h1 * 0.7 + h2 * 0.3);
        }

        let diff_e = max(ndotl_e, 0.0);
        let h_e = normalize(l + v);
        let spec_e = pow(max(dot(n, h_e), 0.0), 42.0) * spec_mask * 0.55 * smoothstep(0.0, 0.15, ndotl_e);
        let fres_e = pow(1.0 - ndotv_e, 3.4);
        let atmo_e = body.atmo_color_strength.rgb * fres_e * smoothstep(-0.2, 0.4, ndotl_e) * body.atmo_color_strength.w * 1.5;
        let lit = exo_col * (diff_e * 1.55 + 0.03) + vec3<f32>(spec_e) + atmo_e + emissive;
        return vec4<f32>(aces_tonemap(lit), 1.0);
    }

    // --- LOG-ALTITUDE MULTI-OCTAVE MICRO-RELIEF & ATMOSPHERE FLOW (ANTI-FLAT-COLOR ZOOM!) ---
    let alt_norm = body.zoom_params.x; // altitude / R_eq
    let zoom_detail = clamp(1.0 - smoothstep(0.08, 3.5, alt_norm), 0.0, 1.0);
    // Screen-density-matched continuous log-altitude octave cascade (`freq ~ 36 / alt_norm`) so
    // zooming from 10,000 km -> 14 km -> 1 km -> 5 m NEVER flattens into plain solid colors!
    let target_f = clamp(32.0 / max(alt_norm, 1.0e-5), 36.0, 262144.0);
    let log_f = log2(target_f);
    let oct_blend = fract(log_f);
    let freq_lo = pow(2.0, floor(log_f));
    let freq_hi = freq_lo * 2.0;
    var albedo = albedo_raw;

    // Gas & Ice Giants (Venus, Jupiter, Saturn, Uranus, Neptune): multi-scale zonal flow wisps & eddies!
    if ((body_kind > 1.5 && body_kind < 2.5) || body_kind > 3.5) {
        if (lod >= 1.0) {
            let lat_band = p_unit.z * 26.0;
            let zonal_flow = frame.sun_dir_time.w * 0.012 * (0.4 + 0.6 * cos(lat_band));
            let eddy_p = vec3<f32>(p_unit.x * 16.0 + zonal_flow, p_unit.y * 16.0 - zonal_flow, p_unit.z * 32.0);
            let wisp = fbm3d(eddy_p, select(2, 4, lod >= 2.0)) - 0.5;
            let fine_a = fbm3d(p_unit * (freq_lo * 0.35) + vec3<f32>(zonal_flow, -zonal_flow, 0.0), 2) - 0.5;
            let fine_b = fbm3d(p_unit * (freq_hi * 0.35) + vec3<f32>(zonal_flow, -zonal_flow, 0.0), 2) - 0.5;
            let fine_wisp = mix(fine_a, fine_b, oct_blend);
            let band_uv = vec2<f32>(fract(in.uv.x + (wisp * 0.008 + fine_wisp * 0.0025) * (0.35 + 0.65 * zoom_detail)), clamp(in.uv.y + wisp * 0.0035, 0.002, 0.998));
            let advected = textureSample(albedo_tex, linear_sampler, band_uv).rgb;
            albedo = mix(albedo, advected, 0.45 + 0.35 * zoom_detail) * (1.0 + (wisp * 0.14 + fine_wisp * 0.18 * zoom_detail) * (0.4 + 0.6 * zoom_detail));
        }
    }

    // Rocky Planets, Moons & Earth Land Relief: Sobel albedo-gradient + screen-matched rocky ridges & micro-craters!
    if (body_kind < 1.5 && lod >= 1.0) {
        let eps_uv = 0.00075;
        let h_r = dot(textureSampleLevel(albedo_tex, linear_sampler, vec2<f32>(fract(in.uv.x + eps_uv), in.uv.y), 0.0).rgb, vec3<f32>(0.3, 0.59, 0.11));
        let h_l = dot(textureSampleLevel(albedo_tex, linear_sampler, vec2<f32>(fract(in.uv.x - eps_uv), in.uv.y), 0.0).rgb, vec3<f32>(0.3, 0.59, 0.11));
        let h_u = dot(textureSampleLevel(albedo_tex, linear_sampler, vec2<f32>(in.uv.x, clamp(in.uv.y - eps_uv, 0.001, 0.999)), 0.0).rgb, vec3<f32>(0.3, 0.59, 0.11));
        let h_d = dot(textureSampleLevel(albedo_tex, linear_sampler, vec2<f32>(in.uv.x, clamp(in.uv.y + eps_uv, 0.001, 0.999)), 0.0).rgb, vec3<f32>(0.3, 0.59, 0.11));
        let east_bf = normalize(vec3<f32>(-p_unit.y, p_unit.x, 0.0001));
        let north_bf = normalize(cross(p_unit, east_bf));
        let east_w = normalize((body.rot_icrs * vec4<f32>(east_bf, 0.0)).xyz);
        let north_w = normalize(cross(n, east_w));

        let is_earth_ocean = select(0.0, clamp((albedo.b - max(albedo.r, albedo.g) * 1.04) * 5.0, 0.0, 1.0), body_kind > 0.5);
        let land_f = 1.0 - is_earth_ocean;
        // Multi-scale finely-grained rocky regolith & ridged relief evaluated in true tangent offsets!
        let f_med = freq_lo * 1.4;
        let f_fine = freq_hi * 3.2;
        let d_step = 0.18 / max(f_med, 64.0);
        let m_c = fbm3d(p_unit * f_med, 3);
        let m_e = fbm3d((p_unit + east_bf * d_step) * f_med, 2);
        let m_n = fbm3d((p_unit + north_bf * d_step) * f_med, 2);
        let r_c = 1.0 - abs(fbm3d(p_unit * (f_med * 2.2), 3) * 2.0 - 1.0);
        let r_e = 1.0 - abs(noise3d((p_unit + east_bf * d_step * 0.45) * (f_med * 2.2)) * 2.0 - 1.0);
        let r_n = 1.0 - abs(noise3d((p_unit + north_bf * d_step * 0.45) * (f_med * 2.2)) * 2.0 - 1.0);
        let grit = (noise3d(p_unit * f_fine) - 0.5) * 0.55 + (noise3d(p_unit * f_fine * 2.3) - 0.5) * 0.45;
        let detail_h = mix(m_c - 0.5, r_c - 0.5, 0.42 + 0.20 * oct_blend) * 0.65 + grit * 0.45;
        let dx_proc = (m_c - m_e) * 0.75 + (r_c - r_e) * 0.38;
        let dy_proc = (m_c - m_n) * 0.75 + (r_c - r_n) * 0.38;
        let micro_amp = (0.14 + 0.34 * zoom_detail) * select(0.95, 0.48, body_kind > 0.5) * land_f;
        let bump_amp = land_f * (0.48 + 0.85 * zoom_detail) * select(1.10, 0.82, body_kind > 0.5);
        n = normalize(
            n + east_w * ((h_l - h_r) * bump_amp + dx_proc * micro_amp)
              + north_w * ((h_u - h_d) * bump_amp + dy_proc * micro_amp)
        );
        // Natural photorealistic regolith/rock micro-contrast (crisp surface texture, zero over-darkening!)
        let contrast_gain = select(0.22, 0.16, body_kind > 0.5);
        albedo *= clamp(1.0 + detail_h * (0.12 + contrast_gain * zoom_detail) * land_f, 0.74, 1.32);
    }

    let ndotl = dot(n, l);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);

    // Analytic Solar Eclipse Shadow on Earth (real DE440 Moon umbra/penumbra!)
    var shadow_factor: f32 = 1.0;
    if (body_kind > 0.5 && body_kind < 1.5 && body.eclipse_moon.w > 0.001) {
        let p_bf = vec3<f32>(in.body_pos_unit.x, in.body_pos_unit.y, in.body_pos_unit.z * body.extra_params.w);
        let l_bf = normalize(vec3<f32>(
            dot(body.rot_icrs[0].xyz, l),
            dot(body.rot_icrs[1].xyz, l),
            dot(body.rot_icrs[2].xyz, l)
        ));
        let to_moon = body.eclipse_moon.xyz - p_bf;
        let t_proj = dot(to_moon, l_bf);
        if (t_proj > 0.0) {
            let perp = length(to_moon - l_bf * t_proj);
            let ang_moon = body.eclipse_moon.w / t_proj;
            let ang_sun = body.extra_params.x;
            let ang_sep = perp / t_proj;
            let eclipse_t = smoothstep(abs(ang_moon - ang_sun), ang_moon + ang_sun, ang_sep);
            shadow_factor *= mix(0.03, 1.0, eclipse_t);
        }
    }

    // Analytic Saturn Ring Shadow Cast Onto Saturn's Cloud Tops!
    if (body_kind > 3.5 && body_kind < 4.5) {
        let p_bf = vec3<f32>(in.body_pos_unit.x, in.body_pos_unit.y, in.body_pos_unit.z * body.extra_params.w);
        let l_bf = normalize(vec3<f32>(
            dot(body.rot_icrs[0].xyz, l),
            dot(body.rot_icrs[1].xyz, l),
            dot(body.rot_icrs[2].xyz, l)
        ));
        if (abs(l_bf.z) > 1e-4) {
            let t_plane = -p_bf.z / l_bf.z;
            if (t_plane > 0.0) {
                let hit = p_bf + l_bf * t_plane;
                let r_hit = length(hit.xy);
                if (r_hit >= 1.110 && r_hit <= 2.327) {
                    let ring_u = (r_hit - 1.110) / (2.327 - 1.110);
                    let ring_alpha = textureSampleLevel(ring_tex, linear_sampler, vec2<f32>(ring_u, 0.5), 0.0).a;
                    shadow_factor *= (1.0 - ring_alpha * 0.85);
                }
            }
        }
    }

    let diffuse_raw = max(ndotl, 0.0);
    let lommel = diffuse_raw / max(diffuse_raw + ndotv * 0.35, 0.22);
    let is_rocky = select(0.0, 1.0, body_kind < 0.5);
    let diffuse = mix(diffuse_raw, mix(diffuse_raw, lommel, 0.45), is_rocky) * shadow_factor;

    var surface = albedo * diffuse * 1.48;

    // Earth: Clouds + Cloud-Shadow Parallax + Fresnel Ocean Specular + Black Marble Night Lights!
    if (body_kind > 0.5 && body_kind < 1.5) {
        let cloud_uv = in.uv;
        let clouds = textureSampleLevel(cloud_tex, linear_sampler, cloud_uv, 0.0).r * body.extra_params.y;
        // Subtle projected cloud shadow onto land & ocean directly opposite Sun direction
        let shadow_uv = vec2<f32>(fract(cloud_uv.x - 0.0018), clamp(cloud_uv.y + 0.0009, 0.001, 0.999));
        let cloud_shadow = 1.0 - textureSampleLevel(cloud_tex, linear_sampler, shadow_uv, 0.0).r * body.extra_params.y * 0.32 * smoothstep(0.0, 0.25, ndotl);
        surface *= cloud_shadow;

        let ocean_mask = clamp((albedo.b - max(albedo.r, albedo.g) * 1.04) * 5.0, 0.0, 1.0) * (1.0 - clouds);
        let h_vec = normalize(l + v);
        let fresnel_ocean = 0.25 + 0.75 * pow(1.0 - ndotv, 4.0);
        let spec = pow(max(dot(n, h_vec), 0.0), 56.0) * ocean_mask * (0.55 + 0.35 * fresnel_ocean) * shadow_factor * smoothstep(0.0, 0.15, ndotl);

        let terminator_warmth = exp(-abs(ndotl) * 10.0) * shadow_factor;
        let cloud_col = mix(vec3<f32>(0.96, 0.98, 1.0), vec3<f32>(1.0, 0.62, 0.34), terminator_warmth * 0.65);
        // Gently fade global cloud veil when zooming below 2,500 km altitude (z >= 5) like Google Earth
        // so cities, coastlines & mountain ranges stay crystal clear!
        let cloud_opacity = clouds * 0.84 * smoothstep(0.04, 0.39, alt_norm);
        surface = mix(surface + vec3<f32>(spec), cloud_col * (diffuse_raw * shadow_factor * 1.35 + 0.012), cloud_opacity);

        let night_mask = (1.0 - smoothstep(-0.18, 0.06, ndotl)) * (1.0 - cloud_opacity * 0.55) * body.extra_params.z;
        let night_raw = textureSampleLevel(night_tex, linear_sampler, in.uv, 0.0).rgb * (1.0 - ocean_mask * 0.95);
        let close_night = 1.0 - smoothstep(0.015, 0.65, alt_norm);
        // Sub-texel sparkling city-cluster & arterial web sharpener so global VIIRS breaks into crisp urban networks!
        let n_cluster = fbm3d(p_unit * (freq_lo * 2.2), 3);
        let n_road = pow(1.0 - abs(noise3d(p_unit * (freq_hi * 3.0)) * 2.0 - 1.0), 4.0);
        let n_spark = smoothstep(0.54, 0.88, noise3d(p_unit * (freq_hi * 6.5)));
        let urban_sharp = mix(1.0, 0.30 + 1.15 * smoothstep(0.24, 0.74, n_cluster) + 0.65 * n_road + 0.45 * n_spark, close_night);
        let night_lights = night_raw * urban_sharp;
        // Subtle moonlight fill + crisp land-vs-ocean coastal silhouette + warm city-lit terrain glow!
        let night_luma = dot(night_lights, vec3<f32>(0.3, 0.59, 0.11));
        surface += albedo * (vec3<f32>(0.15, 0.22, 0.34) * (0.55 + 0.45 * (1.0 - ocean_mask)) + vec3<f32>(0.42, 0.32, 0.18) * night_luma) * night_mask * (0.35 + 0.65 * close_night);
        surface += night_lights * vec3<f32>(1.28, 0.95, 0.58) * night_mask * mix(1.70, 1.32, close_night);
    }

    // Physical Rayleigh + Mie Atmospheric Limb & Sunset Terminator Scattering
    let atmo_strength = body.atmo_color_strength.w;
    if (atmo_strength > 0.001) {
        let fresnel = pow(1.0 - ndotv, 3.6);
        let day_limb = smoothstep(-0.22, 0.35, ndotl) * shadow_factor;
        let sunset_band = exp(-pow((ndotl - 0.02) * 5.5, 2.0)) * shadow_factor;
        let rayleigh_rim = body.atmo_color_strength.rgb * fresnel * day_limb * atmo_strength * 1.55;
        let mie_sunset = vec3<f32>(1.0, 0.45, 0.16) * fresnel * sunset_band * atmo_strength * 0.95;
        let night_airglow = body.atmo_color_strength.rgb * pow(1.0 - ndotv, 5.0) * (1.0 - day_limb) * atmo_strength * 0.16;
        surface += rayleigh_rim + mie_sunset + night_airglow;
    }

    surface += albedo * 0.014;
    return vec4<f32>(aces_tonemap(surface), 1.0);
}

// =========================================================================
// PASS 2B: VOLUMETRIC SOLAR CORONA + CHROMOSPHERIC SPICULE RIM (PILLAR B!)
// =========================================================================
struct CoronaVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_xy: vec2<f32>, // in units of R_sun (disk radius = 1.0, billboard spans ±2.7 R_sun)
};

@vertex
fn corona_vs(@builtin(vertex_index) vid: u32) -> CoronaVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0)
    );
    let c = corners[vid];
    let extent = 2.65;
    // Extract Sun center & virtual radius directly from `body.model`!
    let center_virt = body.model[3].xyz;
    let r_virt = length(body.model[0].xyz);
    // Offset slightly toward camera by 0.02*r_virt only? No — place right through Sun center so
    // Reverse-Z depth test lets the photosphere cleanly occlude the inner disk while corona halo glows outside!
    let wpos = center_virt
        + frame.cam_right.xyz * (c.x * r_virt * extent)
        + frame.cam_up.xyz * (c.y * r_virt * extent);
    var out: CoronaVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wpos, 1.0);
    out.local_xy = c * extent;
    return out;
}

@fragment
fn corona_fs(in: CoronaVsOut) -> @location(0) vec4<f32> {
    let r = length(in.local_xy);
    if (r < 0.96 || r > 2.65) {
        discard;
    }
    let ang = atan2(in.local_xy.y, in.local_xy.x);
    let t = frame.sun_dir_time.w;
    let lod = solar.params.z;
    let tint = solar.star_tint_corona.rgb;

    // 1. Chromosphere & Animated Spicules right along the solar limb (`r = 0.99..1.055 R_sun`)
    let spicule_wave = 0.5 + 0.5 * sin(ang * 48.0 + t * 1.4) * cos(ang * 29.0 - t * 0.9);
    let spicule_reach = 1.032 + 0.026 * spicule_wave;
    let chromo = exp(-max(r - 0.995, 0.0) * 34.0) * smoothstep(spicule_reach + 0.04, 0.99, r);
    let chromo_col = vec3<f32>(1.0, 0.24, 0.10) * tint * chromo * 1.45;

    // 2. Dynamic Radial Coronal Helmet Streamers & Magnetic Plumes
    let ray_coord = vec3<f32>(cos(ang) * 3.8, sin(ang) * 3.8, r * 0.65 - t * 0.08);
    let streamer_n = fbm3d(ray_coord, select(2, 4, lod >= 2.0));
    let fine_plumes = 0.5 + 0.5 * sin(ang * 14.0 + streamer_n * 5.2 + t * 0.18);
    // Equatorial helmet streamers stronger than polar plumes (physical solar cycle corona geometry!)
    let eq_bias = 0.62 + 0.38 * pow(abs(cos(ang)), 1.6);
    let radial_decay = exp(-(r - 0.98) * 3.1) * smoothstep(2.65, 1.02, r);
    let inner_glow = exp(-(r - 0.98) * 8.5) * smoothstep(2.0, 0.99, r);

    let corona_intensity = (inner_glow * 0.95 + radial_decay * (0.28 + 0.72 * streamer_n * fine_plumes) * eq_bias * 0.75)
        * solar.star_tint_corona.w;
    let corona_rgb = mix(vec3<f32>(1.0, 0.48, 0.14), vec3<f32>(1.0, 0.88, 0.66), inner_glow) * tint * corona_intensity;

    let total = chromo_col + corona_rgb;
    let alpha = clamp(max(total.r, max(total.g, total.b)), 0.0, 0.95);
    return vec4<f32>(aces_tonemap(total), alpha);
}

// =========================================================================
// PASS 2C: 3D MAGNETIC CORONAL LOOPS / SOLAR PROMINENCE ARCHES (PILLAR B!)
// =========================================================================
struct PromVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) loop_params: vec3<f32>, // (activity, arch_sin, phase)
};

@vertex
fn prominence_vs(in: PlanetVsIn) -> PromVsOut {
    var out: PromVsOut;
    // Rotate NOAA prominence footpoints by live Earth-facing Central Meridian longitude (`zoom_params.z`)
    // so every 3D magnetic plasma arch stays 100% locked onto its exact live NOAA dark sunspot group!
    let cm_lon = body.zoom_params.z;
    let c_cm = cos(cm_lon);
    let s_cm = sin(cm_lon);
    let p_rot = vec3<f32>(
        in.position.x * c_cm - in.position.y * s_cm,
        in.position.x * s_cm + in.position.y * c_cm,
        in.position.z
    );
    let wpos = body.model * vec4<f32>(p_rot, 1.0);
    out.clip_pos = frame.view_proj * wpos;
    out.uv = in.uv;
    out.loop_params = in.normal;
    return out;
}

@fragment
fn prominence_fs(in: PromVsOut) -> @location(0) vec4<f32> {
    let cross_d = abs(in.uv.y - 0.5) * 2.0; // 0 at loop core, 1 at ribbon edge
    let core = exp(-cross_d * cross_d * 5.5);
    let t = frame.sun_dir_time.w;
    let activity = in.loop_params.x;
    let arch_sin = in.loop_params.y;
    let phase = in.loop_params.z;

    // Animated ionized plasma knots streaming along the magnetic dipole flux tube!
    let flow1 = 0.55 + 0.45 * sin(in.uv.x * 26.0 - t * 2.4 + phase * 3.0);
    let flow2 = 0.65 + 0.35 * sin(in.uv.x * 52.0 + t * 1.8 - phase * 2.1);
    let strand = 0.45 + 0.55 * sin(cross_d * 14.0 + in.uv.x * 18.0 + phase);
    let foot_fade = smoothstep(0.0, 0.18, in.uv.x) * smoothstep(1.0, 0.82, in.uv.x);
    let intensity = core * (0.42 + 0.58 * flow1 * flow2) * strand * foot_fade * (0.48 + 0.52 * activity);
    if (intensity < 0.02) {
        discard;
    }

    // Authentic SDO AIA 304 Å H-alpha fiery crimson-orange outer sheath + glowing amber inner plasma loop
    let tint = solar.star_tint_corona.rgb;
    let col = mix(vec3<f32>(1.0, 0.18, 0.03), vec3<f32>(1.0, 0.64, 0.20), core * (0.4 + 0.6 * arch_sin)) * tint * intensity * 1.15;
    return vec4<f32>(aces_tonemap(col), clamp(intensity * 0.72, 0.0, 0.84));
}

// =========================================================================
// PASS 2D: SPHERICAL QUADTREE CDLOD PLANETARY PATCH + TERRARIUM 3D DEM (PILLAR A!)
// =========================================================================
struct PatchVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rel_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) body_pos_unit: vec3<f32>,
    @location(3) local_uv: vec2<f32>,
    @location(4) global_uv: vec2<f32>,
};

fn decode_terrarium_m(rgb: vec3<f32>) -> f32 {
    return (rgb.r * 255.0 * 256.0 + rgb.g * 255.0 + rgb.b * 255.0 / 256.0) - 32768.0;
}

/// Bit-exact AWS Terrarium RGB DEM elevation sampler (meters above sea level, clamped `[0, 9000 m]`).
/// Fetches exact integer texels via `textureLoad` and performs bilinear interpolation AFTER decoding
/// to completely eliminate base-256 RGB carry cliffs at 256 m contours AND underwater SRTM ocean seams!
fn sample_terrarium_m(uv: vec2<f32>, dem_layer: i32) -> f32 {
    let dims_u = textureDimensions(tile_atlas);
    let dims = vec2<f32>(f32(dims_u.x), f32(dims_u.y));
    let max_c = vec2<i32>(i32(dims_u.x) - 1, i32(dims_u.y) - 1);
    let fcoord = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * (dims - vec2<f32>(1.0));
    let i0 = clamp(vec2<i32>(floor(fcoord)), vec2<i32>(0, 0), max_c);
    let i1 = clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0, 0), max_c);
    let f = fract(fcoord);
    let h00 = max(decode_terrarium_m(textureLoad(tile_atlas, vec2<i32>(i0.x, i0.y), dem_layer, 0).rgb), 0.0);
    let h10 = max(decode_terrarium_m(textureLoad(tile_atlas, vec2<i32>(i1.x, i0.y), dem_layer, 0).rgb), 0.0);
    let h01 = max(decode_terrarium_m(textureLoad(tile_atlas, vec2<i32>(i0.x, i1.y), dem_layer, 0).rgb), 0.0);
    let h11 = max(decode_terrarium_m(textureLoad(tile_atlas, vec2<i32>(i1.x, i1.y), dem_layer, 0).rgb), 0.0);
    let hx0 = mix(h00, h10, f.x);
    let hx1 = mix(h01, h11, f.x);
    return clamp(mix(hx0, hx1, f.y), 0.0, 9000.0);
}

@vertex
fn patch_vs(in: PlanetVsIn) -> PatchVsOut {
    let u = in.position.x;
    let v = in.position.y;
    let is_skirt = in.position.z;

    let lat_min = patch_u.lat_lon_rad.x;
    let lat_max = patch_u.lat_lon_rad.y;
    let lon_min = patch_u.lat_lon_rad.z;
    let lon_max = patch_u.lat_lon_rad.w;

    // Exact Web Mercator (EPSG:3857) latitude interpolation when `patch_flags.x > 0.5`
    // (`v = 0 -> North edge lat_max`, `v = 1 -> South edge lat_min`), eliminating any N-S GPS
    // distortion on Esri World Imagery & AWS Terrarium DEM tiles across z = 0..18!
    var lat: f32;
    if (patch_u.patch_flags.x > 0.5) {
        let l_max = clamp(lat_max, -1.4844222, 1.4844222);
        let l_min = clamp(lat_min, -1.4844222, 1.4844222);
        let merc_max = log(tan(0.78539816 + 0.5 * l_max));
        let merc_min = log(tan(0.78539816 + 0.5 * l_min));
        let merc_y = mix(merc_max, merc_min, v);
        lat = 2.0 * atan(exp(merc_y)) - 1.5707963;
    } else {
        lat = mix(lat_max, lat_min, v);
    }
    let lon = mix(lon_min, lon_max, u);

    let cl = cos(lat);
    let sl = sin(lat);
    let co = cos(lon);
    let so = sin(lon);
    let p_unit = vec3<f32>(cl * co, cl * so, sl);

    // Sample bit-exact Terrarium DEM height if available on GPU atlas, else subtle radial bias
    var elev_norm: f32 = 0.00018; // micro radial bias above base sphere so zero Z-fighting!
    if (patch_u.atlas_params.z > 0.5) {
        let dem_uv = vec2<f32>(
            mix(patch_u.dem_uv.x, patch_u.dem_uv.z, u),
            mix(patch_u.dem_uv.y, patch_u.dem_uv.w, v)
        );
        let dem_layer = i32(patch_u.atlas_params.y);
        let elev_m = sample_terrarium_m(dem_uv, dem_layer);
        elev_norm += elev_m * patch_u.atlas_params.w;
    }
    elev_norm -= is_skirt * patch_u.patch_flags.y;

    let c_over_a = max(body.extra_params.w, 0.5);
    let r_scale = 1.0 + elev_norm;
    let p_bf = vec3<f32>(p_unit.x * r_scale, p_unit.y * r_scale, p_unit.z * c_over_a * r_scale);
    let r_virt = patch_u.body_center_virt.w;
    let w_offset = (body.rot_icrs * vec4<f32>(p_bf * r_virt, 0.0)).xyz;
    let wpos = patch_u.body_center_virt.xyz + w_offset;

    var out: PatchVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wpos, 1.0);
    out.world_rel_pos = wpos;
    let oblate_n = normalize(vec3<f32>(p_unit.x, p_unit.y, p_unit.z / c_over_a));
    out.world_normal = normalize((body.rot_icrs * vec4<f32>(oblate_n, 0.0)).xyz);
    out.body_pos_unit = p_unit;
    out.local_uv = vec2<f32>(u, v);
    out.global_uv = vec2<f32>(lon / TAU + 0.5, 0.5 - lat / PI);
    return out;
}

@fragment
fn patch_fs(in: PatchVsOut) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    let v = normalize(-in.world_rel_pos);
    let l = normalize(body.sun_dir_kind.xyz);
    let body_kind = body.sun_dir_kind.w;

    let img_uv = vec2<f32>(
        mix(patch_u.imagery_uv.x, patch_u.imagery_uv.z, in.local_uv.x),
        mix(patch_u.imagery_uv.y, patch_u.imagery_uv.w, in.local_uv.y)
    );
    let img_layer = i32(patch_u.atlas_params.x);
    let albedo_srgb_c = textureSample(tile_atlas, clamp_sampler, img_uv, img_layer).rgb;
    // Build 209 (#2): Sub-texel edge-preserving unsharp contrast + log-scale octave micro-relief
    // so over-zooming on Earth, Moon, Mars & Mercury NEVER dissolves into plain flat colors!
    let tex_step = 1.0 / 256.0;
    let avg4 = 0.25 * (
        textureSample(tile_atlas, clamp_sampler, clamp(img_uv + vec2<f32>(tex_step, 0.0), vec2<f32>(0.002), vec2<f32>(0.998)), img_layer).rgb
      + textureSample(tile_atlas, clamp_sampler, clamp(img_uv - vec2<f32>(tex_step, 0.0), vec2<f32>(0.002), vec2<f32>(0.998)), img_layer).rgb
      + textureSample(tile_atlas, clamp_sampler, clamp(img_uv + vec2<f32>(0.0, tex_step), vec2<f32>(0.002), vec2<f32>(0.998)), img_layer).rgb
      + textureSample(tile_atlas, clamp_sampler, clamp(img_uv - vec2<f32>(0.0, tex_step), vec2<f32>(0.002), vec2<f32>(0.998)), img_layer).rgb
    );
    let alt_norm = body.zoom_params.x;
    let close_zoom = 1.0 - smoothstep(0.002, 0.18, alt_norm);
    let albedo_srgb = clamp(albedo_srgb_c + (albedo_srgb_c - avg4) * (0.45 + 0.55 * close_zoom), vec3<f32>(0.0), vec3<f32>(1.0));
    var albedo = pow(max(albedo_srgb, vec3<f32>(0.0)), vec3<f32>(2.2));

    let is_earth = body_kind > 0.5 && body_kind < 1.5;
    let ocean_mask = select(0.0, clamp((albedo.b - max(albedo.r, albedo.g) * 1.04) * 5.0, 0.0, 1.0), is_earth);

    // Continuous screen-matched log-altitude topographic micro-detail & normal grain cascade (100 km -> 5 m)!
    let p_u = normalize(in.body_pos_unit);
    let east_bf = normalize(vec3<f32>(-p_u.y, p_u.x, 0.0001));
    let north_bf = normalize(cross(p_u, east_bf));
    let east_w = normalize((body.rot_icrs * vec4<f32>(east_bf, 0.0)).xyz);
    let north_w = normalize(cross(n, east_w));
    let target_f = clamp(36.0 / max(alt_norm, 1.0e-5), 64.0, 262144.0);
    let log_f = log2(target_f);
    let oct_f = fract(log_f);
    let mf_lo = pow(2.0, floor(log_f));
    let mf_hi = mf_lo * 2.0;
    let d_step = 0.22 / max(mf_lo, 64.0);
    let grain_lo = fbm3d(p_u * mf_lo, 2) - 0.5;
    let grain_hi = noise3d(p_u * mf_hi) - 0.5;
    let micro_grain = mix(grain_lo, grain_hi, oct_f);
    let g_c = fbm3d(p_u * mf_lo, 2);
    let g_e = g_c - fbm3d((p_u + east_bf * d_step) * mf_lo, 2);
    let g_n = g_c - fbm3d((p_u + north_bf * d_step) * mf_lo, 2);
    let land_w = 1.0 - ocean_mask;
    // Derive real surface slope hints from high-res tile luminance contrast + micro-grain!
    let tile_dx = dot(albedo_srgb_c - avg4, vec3<f32>(0.3, 0.59, 0.11));
    let micro_n_amp = (0.16 + 0.36 * close_zoom) * land_w;
    n = normalize(n + east_w * (g_e * micro_n_amp + tile_dx * 0.42 * land_w) + north_w * (g_n * micro_n_amp));
    // Subtle ocean wave micro-ripples on water, crisp rock/soil/foliage texture grain on land!
    if (ocean_mask > 0.35) {
        let wave_t = frame.sun_dir_time.w * 0.35;
        let w1 = noise3d(p_u * mf_lo * 1.6 + vec3<f32>(wave_t, -wave_t * 0.7, 0.0)) - 0.5;
        let w2 = noise3d(p_u * mf_lo * 3.1 + vec3<f32>(-wave_t * 0.6, wave_t * 0.9, 0.0)) - 0.5;
        n = normalize(n + (east_w * w1 + north_w * w2) * 0.09 * ocean_mask * close_zoom);
    }
    albedo *= clamp(1.0 + micro_grain * (0.10 + 0.18 * close_zoom) * land_w, 0.78, 1.26);

    // Bit-exact finite-difference Terrarium DEM shaded relief normal (land only — ocean stays glass-smooth
    // with ZERO SRTM bathymetry seam artifacts!)
    if (patch_u.atlas_params.z > 0.5 && ocean_mask < 0.92) {
        let eps = 0.008;
        let dem_layer = i32(patch_u.atlas_params.y);
        let du = vec2<f32>(
            mix(patch_u.dem_uv.x, patch_u.dem_uv.z, clamp(in.local_uv.x + eps, 0.0, 1.0)),
            mix(patch_u.dem_uv.y, patch_u.dem_uv.w, in.local_uv.y)
        );
        let dl = vec2<f32>(
            mix(patch_u.dem_uv.x, patch_u.dem_uv.z, clamp(in.local_uv.x - eps, 0.0, 1.0)),
            mix(patch_u.dem_uv.y, patch_u.dem_uv.w, in.local_uv.y)
        );
        let dn = vec2<f32>(
            mix(patch_u.dem_uv.x, patch_u.dem_uv.z, in.local_uv.x),
            mix(patch_u.dem_uv.y, patch_u.dem_uv.w, clamp(in.local_uv.y - eps, 0.0, 1.0))
        );
        let ds = vec2<f32>(
            mix(patch_u.dem_uv.x, patch_u.dem_uv.z, in.local_uv.x),
            mix(patch_u.dem_uv.y, patch_u.dem_uv.w, clamp(in.local_uv.y + eps, 0.0, 1.0))
        );
        let hr = sample_terrarium_m(du, dem_layer);
        let hl = sample_terrarium_m(dl, dem_layer);
        let hn = sample_terrarium_m(dn, dem_layer);
        let hs = sample_terrarium_m(ds, dem_layer);
        let slope_scale = (0.00058 + 0.00042 * close_zoom) * land_w;
        n = normalize(n + east_w * ((hl - hr) * slope_scale) + north_w * ((hs - hn) * slope_scale));
    }

    let ndotl = dot(n, l);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let diffuse = max(ndotl, 0.0);
    var surface = albedo * (diffuse * 1.48 + 0.02);

    if (is_earth) {
        let h_vec = normalize(l + v);
        let spec = pow(max(dot(n, h_vec), 0.0), 56.0) * ocean_mask * 0.58 * smoothstep(0.0, 0.15, ndotl);
        surface += vec3<f32>(spec);

        // Build 209 (#1): Crisp Night-Side Earth Zoom!
        // Snap global NASA VIIRS Black Marble lights onto real high-res Esri urban roads/coastlines
        // (masked off oceans!) + adaptive moonlight & warm city-bounce fill so night zoom is razor-sharp!
        let night_mask = (1.0 - smoothstep(-0.18, 0.06, ndotl)) * body.extra_params.z;
        let close_night = 1.0 - smoothstep(0.015, 0.34, alt_norm);
        let night_raw = textureSampleLevel(night_tex, linear_sampler, in.global_uv, 0.0).rgb * (1.0 - ocean_mask * 0.93);
        let night_luma = dot(night_raw, vec3<f32>(0.30, 0.59, 0.11));
        let tile_luma = dot(albedo, vec3<f32>(0.30, 0.59, 0.11));
        let tile_edge = clamp(length(dpdx(albedo_srgb) + dpdy(albedo_srgb)) * 9.5, 0.0, 1.25);
        // Modulate VIIRS night glow onto actual high-res buildings, streets & bright urban fabric (eliminates 20km/px blur!)
        let urban_snap = mix(1.0, 0.32 + 1.45 * smoothstep(0.025, 0.32, tile_luma) + 0.72 * tile_edge, close_night);
        // Natural moonlight ambient + warm sodium-vapor city bounce lighting on zoomed night tiles
        let moonlight = vec3<f32>(0.18, 0.24, 0.36) * close_night * (0.75 + 0.25 * land_w);
        let city_bounce = vec3<f32>(0.44, 0.34, 0.20) * night_luma * close_night * land_w;
        surface += albedo * (moonlight + city_bounce) * night_mask;
        surface += night_raw * urban_snap * vec3<f32>(1.24, 0.94, 0.62) * night_mask * mix(1.55, 0.95, close_night);
    }

    let atmo_strength = body.atmo_color_strength.w;
    if (atmo_strength > 0.001) {
        let haze_vis = smoothstep(0.003, 0.25, alt_norm);
        let fresnel = pow(1.0 - ndotv, 3.6);
        let day_limb = smoothstep(-0.22, 0.35, ndotl);
        surface += body.atmo_color_strength.rgb * fresnel * day_limb * atmo_strength * 1.45 * haze_vis;
    }

    return vec4<f32>(aces_tonemap(surface), patch_u.patch_flags.z);
}

// =========================================================================
// PASS 3: REAL CASSINI SATURN RINGS + FINE MICRO-RINGLETS + OBLATE SHADOW
// =========================================================================
@vertex
fn ring_vs(in: PlanetVsIn) -> PlanetVsOut {
    var out: PlanetVsOut;
    let wpos = body.model * vec4<f32>(in.position, 1.0);
    out.clip_pos = frame.view_proj * wpos;
    out.world_rel_pos = wpos.xyz;
    out.world_normal = normalize((body.rot_icrs * vec4<f32>(in.normal, 0.0)).xyz);
    out.body_pos_unit = in.position;
    out.uv = in.uv;
    return out;
}

@fragment
fn ring_fs(in: PlanetVsOut) -> @location(0) vec4<f32> {
    let is_uranus = body.sun_dir_kind.w < 3.0;
    var base_rgb: vec3<f32>;
    var alpha: f32;
    if (is_uranus) {
        // Authentic narrow dark-icy Uranian ring system (6, 5, 4, alpha, beta, eta, gamma, delta, epsilon)
        // locked strictly to Uranus's 97.77° sideways equatorial plane (`u = 0 -> 1.635 R_U`, `u = 1 -> 2.005 R_U`)!
        let u = in.uv.x;
        let r_eps = smoothstep(0.032, 0.008, abs(u - 0.91)) * 0.72;
        let r_del = smoothstep(0.016, 0.004, abs(u - 0.69)) * 0.44;
        let r_gam = smoothstep(0.014, 0.004, abs(u - 0.60)) * 0.40;
        let r_eta = smoothstep(0.016, 0.004, abs(u - 0.54)) * 0.32;
        let r_bet = smoothstep(0.016, 0.004, abs(u - 0.42)) * 0.38;
        let r_alp = smoothstep(0.015, 0.004, abs(u - 0.34)) * 0.38;
        let r_456 = smoothstep(0.018, 0.005, abs(u - 0.14)) * 0.28 + smoothstep(0.014, 0.004, abs(u - 0.06)) * 0.24;
        let dust_sheet = 0.055 * smoothstep(0.0, 0.15, u) * (1.0 - smoothstep(0.92, 1.0, u));
        alpha = clamp(r_eps + r_del + r_gam + r_eta + r_bet + r_alp + r_456 + dust_sheet, 0.0, 0.85);
        base_rgb = mix(vec3<f32>(0.42, 0.64, 0.74), vec3<f32>(0.76, 0.88, 0.95), r_eps);
    } else {
        let sample_rgba = textureSample(ring_tex, linear_sampler, vec2<f32>(in.uv.x, 0.5));
        // High-frequency Cassini/Encke optical-depth fine icy ringlets for crisp close-up inspection!
        let ringlet = 0.88 + 0.12 * sin(in.uv.x * 260.0) * cos(in.uv.x * 117.0);
        alpha = sample_rgba.a * (0.90 + 0.10 * ringlet);
        base_rgb = sample_rgba.rgb * ringlet;
    }
    if (alpha < 0.015) {
        discard;
    }

    let l = normalize(body.sun_dir_kind.xyz);
    let v = normalize(-in.world_rel_pos);
    let l_bf = normalize(vec3<f32>(
        dot(body.rot_icrs[0].xyz, l),
        dot(body.rot_icrs[1].xyz, l),
        dot(body.rot_icrs[2].xyz, l)
    ));
    let p_bf = in.body_pos_unit;

    let inv_c = 1.0 / max(body.extra_params.w, 0.5);
    let ps = vec3<f32>(p_bf.x, p_bf.y, p_bf.z * inv_c);
    let ls = normalize(vec3<f32>(l_bf.x, l_bf.y, l_bf.z * inv_c));
    let b_term = dot(ps, ls);
    let c_term = dot(ps, ps) - 1.0;
    let disc = b_term * b_term - c_term;
    var shadow = 1.0;
    if (b_term < 0.0 && disc > 0.0) {
        shadow = 1.0 - smoothstep(0.0, 0.018, sqrt(disc));
    }

    let cos_theta = dot(v, l);
    let phase = 0.78 + 0.22 * (0.5 + 0.5 * cos_theta);
    let col = base_rgb * phase * (0.04 + 1.40 * shadow);

    return vec4<f32>(aces_tonemap(col), clamp(alpha * 0.94, 0.0, 0.98));
}

// =========================================================================
// PASS 4: ORBITAL TRAJECTORIES, HABITABLE ZONE RINGS & 3D VELOCITY VECTORS
// =========================================================================
struct LineVsIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn line_vs(in: LineVsIn) -> LineVsOut {
    var out: LineVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn line_fs(in: LineVsOut) -> @location(0) vec4<f32> {
    return in.color;
}

// =========================================================================
// PASS 5 & 6: BATCHED GPU-INSTANCED GAIA STARS, SBDB ASTEROIDS, EXOPLANETS & GALAXIES
// =========================================================================
struct PointInstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) color_alpha: vec4<f32>,
};

struct PointVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

fn billboard_corner(vid: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0)
    );
    return corners[vid];
}

struct StarVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    /// Pure peak-normalized linear Planckian blackbody chromaticity (`rgb`) + visibility alpha (`a`).
    @location(1) chroma_alpha: vec4<f32>,
    /// Physical Pogson flux amplitude (`0.1..2.6`) for hue-preserving HDR star core & diffraction!
    @location(2) flux: f32,
};

@vertex
fn star_vs(@builtin(vertex_index) vid: u32, inst: PointInstIn) -> StarVsOut {
    var out: StarVsOut;
    let corner = billboard_corner(vid);
    out.quad_uv = corner;
    out.flux = 0.0;

    // True 3D parsec-space camera-relative vector (`inst.pos_size.xyz = star_pos_pc`, `w = M_V`)!
    let rel_pc = inst.pos_size.xyz - frame.cam_pos_pc_fade.xyz;
    let dist_pc = length(rel_pc);
    // Discard star dot if within 1 AU (rendered as a resolved boiling 3D star sphere instead!)
    if (dist_pc <= 0.000005) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.chroma_alpha = vec4<f32>(0.0);
        return out;
    }

    let dir = rel_pc / dist_pc;
    let z = dot(dir, frame.cam_forward.xyz);
    if (z <= 0.01) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.chroma_alpha = vec4<f32>(0.0);
        return out;
    }

    // Exact Pogson inverse-square law: V_app = M_V + 5 * log10(dist_pc / 10)
    // 5 / ln(10) = 2.1714724095
    let abs_mag = inst.pos_size.w;
    let v_app = abs_mag + 2.17147241 * log(max(dist_pc, 0.00001) * 0.1);
    if (v_app > 10.6) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.chroma_alpha = vec4<f32>(0.0);
        return out;
    }

    var vis: f32 = inst.color_alpha.a;
    if (frame.cam_up.w > 0.5) {
        let zenith = normalize(frame.zenith_sun.xyz);
        let elev = dot(dir, zenith);
        if (elev <= 0.005) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
            out.chroma_alpha = vec4<f32>(0.0);
            return out;
        }
        let airmass = 1.0 / max(elev + 0.08, 0.08);
        let day_factor = smoothstep(-0.22, 0.14, frame.zenith_sun.w);
        vis *= (1.0 - day_factor * 0.99) * exp(-0.18 * (airmass - 1.0));
    }

    let mag_c = clamp(v_app, -4.5, 10.6);
    let flux = clamp(pow(10.0, -0.32 * (mag_c - 2.0)), 0.12, 2.8);
    let size_px = clamp(1.25 + clamp(6.6 - mag_c, 0.0, 10.5) * 0.52, 1.15, 7.6);
    let alpha = clamp(0.22 + clamp(7.8 - mag_c, 0.0, 11.5) * 0.085, 0.12, 0.98) * vis;

    let fov_tan = frame.cam_forward.w;
    let aspect = frame.cam_right.w;
    let ndc_x = dot(dir, frame.cam_right.xyz) / (z * fov_tan * aspect);
    let ndc_y = dot(dir, frame.cam_up.xyz) / (z * fov_tan);

    let radius_ndc = size_px * vec2<f32>(frame.viewport_px.z, frame.viewport_px.w);
    out.clip_pos = vec4<f32>(ndc_x + corner.x * radius_ndc.x, ndc_y + corner.y * radius_ndc.y, 0.000001, 1.0);
    // Preserve pure linear Planckian chromaticity without per-channel clipping!
    out.chroma_alpha = vec4<f32>(inst.color_alpha.rgb, alpha);
    out.flux = flux;
    return out;
}

/// Build 209 (#8): Hue-Preserving Astrophysical Star Fragment Shader!
/// Renders a luminous Airy core + vivid true-color Planckian chromatic halo + subtle optical
/// cross-diffraction spikes on brightest stars (`Betelgeuse` fiery orange-red, `Rigel` electric blue,
/// `Arcturus` rich golden-amber, `Sirius` blazing ice-blue-white — ZERO flat-white clipping!).
@fragment
fn star_fs(in: StarVsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_uv, in.quad_uv);
    if (r2 > 1.0 || in.chroma_alpha.a <= 0.002) {
        discard;
    }
    let chroma = in.chroma_alpha.rgb;
    let core = exp(-r2 * 14.5);
    let halo = exp(-r2 * 3.4);
    // Subtle crisp 4-point optical telescope diffraction glint ONLY on very bright landmark stars!
    let spike_str = smoothstep(1.30, 2.40, in.flux) * 0.38;
    let spike = (exp(-abs(in.quad_uv.x) * 16.0 - r2 * 4.5) + exp(-abs(in.quad_uv.y) * 16.0 - r2 * 4.5)) * spike_str;

    // Hue-preserving luminance compression: halo retains 100% pure Planckian RGB ratio,
    // while only the tiny central pinpoint core kisses warm/cool white at extreme flux!
    let energy = (core * 1.15 + halo * 0.58 + spike) * in.flux;
    let compressed = energy / (1.0 + energy * 0.42);
    let core_whiten = smoothstep(0.65, 1.45, core * in.flux) * 0.38;
    let star_col = mix(chroma, mix(chroma, vec3<f32>(1.0), 0.72), core_whiten) * compressed;
    let alpha = clamp((halo + core * 0.75 + spike) * in.chroma_alpha.a, 0.0, 1.0);
    return vec4<f32>(star_col, alpha);
}

@vertex
fn asteroid_vs(@builtin(vertex_index) vid: u32, inst: PointInstIn) -> PointVsOut {
    var out: PointVsOut;
    let corner = billboard_corner(vid);
    out.quad_uv = corner;

    let vis = frame.cam_rel_sun_au.w;
    if (vis <= 0.001 || frame.cam_up.w > 0.5) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let rel_au = inst.pos_size.xyz - frame.cam_rel_sun_au.xyz;
    let d_au = length(rel_au);
    if (d_au <= 1e-6) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let d_m = d_au * 149597870700.0;
    let linear_max_m = 50000000.0;
    let d_virt = select(
        d_m / 1000.0,
        50000.0 + 25000.0 * log(d_m / linear_max_m),
        d_m > linear_max_m
    );
    let virt_pos = (rel_au / d_au) * d_virt;
    let clip = frame.view_proj * vec4<f32>(virt_pos, 1.0);
    if (clip.w <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let ndc = clip.xyz / clip.w;
    let radius_ndc = inst.pos_size.w * vec2<f32>(frame.viewport_px.z, frame.viewport_px.w);
    out.clip_pos = vec4<f32>(ndc.x + corner.x * radius_ndc.x, ndc.y + corner.y * radius_ndc.y, ndc.z, 1.0);
    out.color = vec4<f32>(inst.color_alpha.rgb, inst.color_alpha.a * vis);
    return out;
}

@vertex
fn cosmic_vs(@builtin(vertex_index) vid: u32, inst: PointInstIn) -> PointVsOut {
    var out: PointVsOut;
    let corner = billboard_corner(vid);
    out.quad_uv = corner;

    let scale = frame.cam_rel_sun_au.w;
    let rel = (inst.pos_size.xyz - frame.cam_rel_sun_au.xyz) * scale;
    let dist = length(rel);
    if (dist <= 1e-4) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let clip = frame.view_proj * vec4<f32>(rel, 1.0);
    if (clip.w <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let ndc = clip.xyz / clip.w;
    let persp_scale = clamp(18000.0 / max(dist, 500.0), 0.55, 2.8);
    let radius_ndc = (inst.pos_size.w * persp_scale) * vec2<f32>(frame.viewport_px.z, frame.viewport_px.w);
    out.clip_pos = vec4<f32>(ndc.x + corner.x * radius_ndc.x, ndc.y + corner.y * radius_ndc.y, 0.0001, 1.0);
    out.color = inst.color_alpha;
    return out;
}

@fragment
fn point_fs(in: PointVsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_uv, in.quad_uv);
    if (r2 > 1.0 || in.color.a <= 0.002) {
        discard;
    }
    let falloff = exp(-r2 * 4.2);
    let col = in.color.rgb * falloff;
    return vec4<f32>(col, clamp(in.color.a * falloff, 0.0, 1.0));
}

// =========================================================================
// PASS 7: LIVE SATELLITE DIAMONDS & HEADING-ORIENTED LIVE ADS-B AIRCRAFT
// =========================================================================
struct MarkerInstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) color_kind: vec4<f32>,
    @location(2) heading_alpha: vec4<f32>,
};

struct MarkerVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) kind: f32,
};

@vertex
fn marker_vs(@builtin(vertex_index) vid: u32, inst: MarkerInstIn) -> MarkerVsOut {
    var out: MarkerVsOut;
    let corner = billboard_corner(vid);
    out.quad_uv = corner;
    out.kind = inst.color_kind.w;

    let clip = frame.view_proj * vec4<f32>(inst.pos_size.xyz, 1.0);
    if (clip.w <= 0.0 || inst.heading_alpha.w <= 0.002) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.15 || abs(ndc.y) > 1.15) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    var off_px = corner * inst.pos_size.w;
    if (inst.color_kind.w > 0.5) {
        // Rotate aircraft chevron quad so +Y aligns with true live ground-track heading on screen!
        let hx = dot(inst.heading_alpha.xyz, frame.cam_right.xyz);
        let hy = dot(inst.heading_alpha.xyz, frame.cam_up.xyz);
        let hlen = max(length(vec2<f32>(hx, hy)), 1e-4);
        let dir2 = vec2<f32>(hx / hlen, hy / hlen);
        let perp2 = vec2<f32>(dir2.y, -dir2.x);
        off_px = (perp2 * corner.x + dir2 * corner.y) * inst.pos_size.w;
    }
    let off_ndc = off_px * vec2<f32>(frame.viewport_px.z * 2.0, frame.viewport_px.w * 2.0);
    out.clip_pos = vec4<f32>(ndc.x + off_ndc.x, ndc.y + off_ndc.y, ndc.z, 1.0);
    out.color = vec4<f32>(inst.color_kind.rgb, inst.heading_alpha.w);
    return out;
}

@fragment
fn marker_fs(in: MarkerVsOut) -> @location(0) vec4<f32> {
    let uv = in.quad_uv;
    if (in.kind > 0.5) {
        // Crisp aviation swept-wing chevron pointing toward +Y (live true heading!)
        let ax = abs(uv.x);
        let y = uv.y;
        // Fuselage spine
        let fuselage = smoothstep(0.18, 0.08, ax) * smoothstep(-0.78, -0.58, y) * smoothstep(0.92, 0.72, y);
        // Swept main wings
        let wing_y = 0.25 - ax * 0.65;
        let wings = smoothstep(0.19, 0.08, abs(y - wing_y)) * smoothstep(0.88, 0.72, ax) * smoothstep(-0.02, 0.08, ax);
        // Tail horizontal stabilizer
        let tail_y = -0.56 - ax * 0.28;
        let tail = smoothstep(0.12, 0.05, abs(y - tail_y)) * smoothstep(0.38, 0.26, ax);
        let mask = clamp(max(max(fuselage, wings), tail), 0.0, 1.0);
        if (mask < 0.06) {
            discard;
        }
        let col = mix(in.color.rgb, vec3<f32>(1.0, 1.0, 1.0), fuselage * 0.35);
        return vec4<f32>(col, clamp(mask * in.color.a, 0.0, 1.0));
    } else {
        // Crisp glowing satellite diamond + subtle solar-array glint wings
        let diamond = abs(uv.x) + abs(uv.y);
        let core = 1.0 - smoothstep(0.24, 0.52, diamond);
        let wings = (1.0 - smoothstep(0.08, 0.18, abs(uv.y))) * (1.0 - smoothstep(0.45, 0.88, abs(uv.x))) * 0.68;
        let halo = exp(-dot(uv, uv) * 4.5) * 0.48;
        let alpha = clamp((max(core, wings) + halo) * in.color.a, 0.0, 1.0);
        if (alpha < 0.03) {
            discard;
        }
        let col = mix(in.color.rgb, vec3<f32>(1.0, 1.0, 1.0), core * 0.45);
        return vec4<f32>(col, alpha);
    }
}

// =========================================================================
// PASS 8: GPU-INSTANCED MULTI-PART LIT PBR 3D SPACECRAFT & COMMERCIAL AIRLINERS
// =========================================================================
struct CraftVertIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) mat_uv: vec4<f32>,
};

struct CraftInstIn {
    @location(3) pos_scale: vec4<f32>,
    @location(4) forward_focus: vec4<f32>,
    @location(5) up_sunlit: vec4<f32>,
    @location(6) tint_phase: vec4<f32>,
};

struct CraftVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rel_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) mat_uv: vec4<f32>,
    @location(3) tint_sunlit: vec4<f32>,
    @location(4) focus_phase: vec2<f32>,
};

@vertex
fn craft_vs(v: CraftVertIn, inst: CraftInstIn) -> CraftVsOut {
    var out: CraftVsOut;
    let fwd = normalize(inst.forward_focus.xyz);
    let up_in = normalize(inst.up_sunlit.xyz);
    let right = normalize(cross(fwd, up_in));
    let up = normalize(cross(right, fwd));

    let s = inst.pos_scale.w;
    let local_p = v.position * s;
    let world_p = inst.pos_scale.xyz + right * local_p.x + fwd * local_p.y + up * local_p.z;
    let world_n = normalize(right * v.normal.x + fwd * v.normal.y + up * v.normal.z);

    out.clip_pos = frame.view_proj * vec4<f32>(world_p, 1.0);
    out.world_rel_pos = world_p;
    out.world_normal = world_n;
    out.mat_uv = v.mat_uv;
    out.tint_sunlit = vec4<f32>(inst.tint_phase.rgb, inst.up_sunlit.w);
    out.focus_phase = vec2<f32>(inst.forward_focus.w, inst.tint_phase.w);
    return out;
}

@fragment
fn craft_fs(in: CraftVsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(-in.world_rel_pos);
    let l = normalize(frame.sun_dir_time.xyz);
    let t = frame.sun_dir_time.w;
    let mat_id = in.mat_uv.x;
    let uv = in.mat_uv.yz;
    let sunlit = clamp(in.tint_sunlit.w, 0.25, 1.0);
    let focus_boost = in.focus_phase.x;
    let phase_seed = in.focus_phase.y;

    let ndotl = max(dot(n, l), 0.0);
    let ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
    let h_vec = normalize(l + v);
    let ndoth = max(dot(n, h_vec), 0.0);
    // Realistic blue Earthshine fill from the planet below so backlit/umbra spacecraft read crisply!
    let earthshine = vec3<f32>(0.16, 0.28, 0.48) * (0.28 + 0.42 * max(-dot(n, l), 0.0));

    var base_col = vec3<f32>(0.88, 0.90, 0.94);
    var spec_pow = 36.0;
    var spec_str = 0.55;
    var spec_tint = vec3<f32>(1.0);
    var emissive = vec3<f32>(0.0);

    if (mat_id < 0.5) {
        // 0: White aerospace thermal blanket / airliner composite fuselage & wings
        base_col = mix(vec3<f32>(0.90, 0.92, 0.95), in.tint_sunlit.rgb, 0.16);
        spec_pow = 42.0;
        spec_str = 0.55;
    } else if (mat_id < 1.5) {
        // 1: Brushed titanium / aluminum structural truss, bus, turbofan cowling
        base_col = mix(vec3<f32>(0.64, 0.68, 0.74), in.tint_sunlit.rgb, 0.22);
        spec_pow = 72.0;
        spec_str = 1.05;
        spec_tint = vec3<f32>(0.92, 0.95, 1.0);
    } else if (mat_id < 2.5) {
        // 2: Golden-sapphire photovoltaic solar cell array with crisp cell grid!
        let gx = abs(fract(uv.x * 8.0) - 0.5);
        let gy = abs(fract(uv.y * 18.0) - 0.5);
        let grid_line = smoothstep(0.42, 0.48, max(gx, gy));
        let gold_cell = vec3<f32>(0.82, 0.58, 0.16);
        let blue_cell = vec3<f32>(0.10, 0.22, 0.56);
        // Space stations carry iconic Kapton golden solar wings; LEO/MEO/GEO show sapphire-gold glint
        let cell_base = mix(blue_cell, gold_cell, smoothstep(0.55, 0.95, in.tint_sunlit.r));
        base_col = mix(cell_base, vec3<f32>(0.95, 0.85, 0.55), grid_line * 0.45);
        spec_pow = 96.0;
        spec_str = 1.45;
        spec_tint = vec3<f32>(1.0, 0.86, 0.48);
    } else if (mat_id < 3.5) {
        // 3: Dark carbon / optical telescope aperture / cockpit windscreen / turbofan intake
        base_col = vec3<f32>(0.05, 0.07, 0.10);
        spec_pow = 110.0;
        spec_str = 0.95;
    } else if (mat_id < 4.5) {
        // 4: Port RED aviation navigation light
        base_col = vec3<f32>(1.0, 0.10, 0.08);
        emissive = vec3<f32>(2.8, 0.18, 0.10);
    } else if (mat_id < 5.5) {
        // 5: Starboard GREEN aviation navigation light
        base_col = vec3<f32>(0.10, 1.0, 0.28);
        emissive = vec3<f32>(0.14, 2.8, 0.45);
    } else if (mat_id < 6.5) {
        // 6: Pulsing aviation WHITE anti-collision strobe / Hall-effect cyan ion thruster glow
        let pulse = smoothstep(0.68, 0.98, sin(t * 7.5 + phase_seed * 6.283));
        base_col = vec3<f32>(0.65, 0.94, 1.0);
        emissive = mix(vec3<f32>(0.35, 0.85, 1.4), vec3<f32>(2.8, 2.9, 3.0), pulse);
    } else if (mat_id < 7.5) {
        // 7: Brushed 24k aerospace gold beryllium mirror (JWST 18-hex) / Voyager Golden Record / gold MLI foil!
        let hex_grain = 0.92 + 0.08 * sin(uv.x * 42.0) * cos(uv.y * 42.0);
        base_col = vec3<f32>(0.96, 0.72, 0.14) * hex_grain;
        spec_pow = 128.0;
        spec_str = 1.95;
        spec_tint = vec3<f32>(1.0, 0.88, 0.42);
    } else {
        // 8: Silver-violet metallic Kapton sunshield (JWST 5-layer diamond shield!)
        base_col = vec3<f32>(0.76, 0.72, 0.84);
        spec_pow = 84.0;
        spec_str = 1.35;
        spec_tint = vec3<f32>(0.96, 0.88, 1.0);
    }

    let fres = pow(1.0 - ndotv, 3.5);
    let direct = base_col * (ndotl * 1.65 * sunlit + 0.14) + spec_tint * (pow(ndoth, spec_pow) * spec_str * sunlit * (0.35 + 0.65 * ndotl));
    let rim = in.tint_sunlit.rgb * fres * (0.28 + 0.85 * focus_boost);
    let lit = direct + base_col * earthshine + rim + emissive;
    return vec4<f32>(aces_tonemap(lit), 1.0);
}

// =========================================================================
// PASS 9A: 3D PHYSICALLY STRUCTURED BARRED-SPIRAL MILKY WAY DISK & BLAZING
//          GALACTIC CENTER (REID ET AL. 2019 BESSEL 4-ARM + WEGG 27 DEG BAR!)
// =========================================================================
struct MwDiskVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    /// Galactocentric coordinates in kpc `(x_gc, y_gc, z_gc)` centered at Sgr A* `(0,0,0)`!
    @location(0) gc_kpc: vec3<f32>,
};

// Transpose of ICRS_TO_GALACTIC: converts Galactic `(X_gc, Y_gc, Z_gc)` to ICRS!
fn galactic_to_icrs_v(g: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        -0.05487556 * g.x + 0.49410943 * g.y - 0.86766615 * g.z,
        -0.87343709 * g.x - 0.44482963 * g.y - 0.19807637 * g.z,
        -0.48383502 * g.x + 0.74698225 * g.y + 0.45598378 * g.z
    );
}

@vertex
fn mw_disk_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst_id: u32) -> MwDiskVsOut {
    let corner = billboard_corner(vid);
    // 5 volumetric slices across Galactic thickness (`z_gc = -0.65..+0.65 kpc`) spanning `±18.5 kpc`!
    let z_slices = array<f32, 5>(-0.58, -0.26, 0.0, 0.26, 0.58);
    let z_gc = z_slices[min(inst_id, 4u)];
    let extent_kpc = 18.5;
    let gc_pos = vec3<f32>(corner.x * extent_kpc, corner.y * extent_kpc, z_gc);

    // Sun sits at Galactic `(-8.178, 0, +0.0208)` kpc -> Sgr A* relative to Sun is `(+8.178, 0, -0.0208)` kpc!
    let sun_rel_gal = gc_pos + vec3<f32>(8.178, 0.0, -0.0208);
    let icrs_kpc = galactic_to_icrs_v(sun_rel_gal);
    let scale = frame.cam_rel_sun_au.w;
    let rel = (icrs_kpc - frame.cam_rel_sun_au.xyz) * scale;

    var out: MwDiskVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.gc_kpc = gc_pos;
    return out;
}

@fragment
fn mw_disk_fs(in: MwDiskVsOut) -> @location(0) vec4<f32> {
    let x = in.gc_kpc.x;
    let y = in.gc_kpc.y;
    let z = abs(in.gc_kpc.z);
    let r = length(vec2<f32>(x, y));
    if (r > 18.2) {
        discard;
    }

    // 1. Wegg & Gerhard (2013) 27 deg Barred Galactic Bulge + Blazing Golden Nuclear Core around Sgr A*!
    let ca = cos(0.4712389); // 27 deg
    let sa = sin(0.4712389);
    let xb = x * ca + y * sa;
    let yb = -x * sa + y * ca;
    let r_bar = length(vec3<f32>(xb / 3.4, yb / 1.15, z / 0.68));
    let bar_glow = exp(-pow(r_bar, 1.35)) * 1.65;
    // Blazing Nuclear Star Cluster & Inner Bulge right around Sgr A* (`r < 1.2 kpc`)!
    let core_r = length(vec3<f32>(x, y, z * 1.8));
    let nuclear_blaze = exp(-core_r * 1.65) * 2.8 + exp(-core_r * 6.5) * 4.5;

    // 2. Reid et al. (2019) BeSSeL 4-Arm Logarithmic Spiral Structure (pitch angle ~12.5 deg)
    //    with turbulent clumpy OB star-clouds, dark dust filaments & sparkling stellar granularity!
    let theta = atan2(y, x);
    let log_r = log(max(r, 0.25));
    let pitch_k = 4.45; // 1 / tan(12.6 deg)
    let p_n = vec3<f32>(x * 0.48, y * 0.48, in.gc_kpc.z * 2.2);
    let turb = fbm3d(p_n, 4) - 0.5;
    let fine_fil = fbm3d(p_n * 3.8 + vec3<f32>(turb * 3.2, -turb * 2.8, 1.3), 4);
    let micro_clouds = fbm3d(p_n * 11.5 + vec3<f32>(fine_fil * 2.1, -fine_fil * 1.9, 0.4), 3);
    let star_grain = smoothstep(0.56, 0.92, noise3d(p_n * 28.0));

    // 2 primary arms (Perseus & Scutum-Centaurus) + 2 secondary arms (Sagittarius-Carina & Norma)
    let phase2 = 2.0 * (theta + pitch_k * log_r) + turb * 1.65 + (fine_fil - 0.5) * 0.75;
    let phase4 = 4.0 * (theta + pitch_k * log_r + 0.42) + turb * 1.95;
    let arm_primary = pow(0.5 + 0.5 * cos(phase2), 3.4) * (0.45 + 0.95 * smoothstep(0.28, 0.78, fine_fil));
    let arm_secondary = pow(0.5 + 0.5 * cos(phase4), 4.6) * 0.58 * (0.50 + 0.85 * micro_clouds);
    // Local Orion Spur passing right near Sun `(-8.178, 0, 0)`!
    let spur_d = length(vec2<f32>(x + 8.18, (y - 0.3) * 0.38));
    let orion_spur = exp(-spur_d * spur_d * 0.45) * (0.42 + 0.55 * fine_fil);

    let radial_env = smoothstep(1.2, 3.4, r) * smoothstep(17.8, 9.8, r);
    let z_disk = exp(-z * 2.8);
    let z_thin = exp(-z * 5.8);
    let spiral_dens = (arm_primary + arm_secondary + orion_spur) * radial_env * z_thin;

    // 3. Crisp Dark Interstellar Absorption Dust Filaments carving along concave arm edges & spurs!
    let dust_phase = 2.0 * (theta + pitch_k * log_r + 0.35) + turb * 1.75;
    let dust_ridge = pow(0.5 + 0.5 * cos(dust_phase), 5.5) * smoothstep(0.26, 0.74, fine_fil);
    let dust_veins = pow(1.0 - abs(micro_clouds * 2.0 - 1.0), 3.2) * 0.55;
    let dust_att = 1.0 - clamp((dust_ridge + dust_veins * 0.42) * radial_env * exp(-z * 6.5) * 0.92, 0.0, 0.92);

    // 4. Glowing Pink-Magenta H-II Star-Forming Knots & Resolved Star-Cloud Granularity along arms!
    let hii_knots = smoothstep(0.66, 0.88, fine_fil * 0.65 + micro_clouds * 0.35) * spiral_dens * 1.85;

    // Physical multi-population colors: blazing warm gold core, young sapphire-blue clumpy arms, crimson H-II knots!
    let bulge_col = vec3<f32>(1.00, 0.78, 0.42) * bar_glow * (0.85 + 0.30 * micro_clouds) + vec3<f32>(1.00, 0.94, 0.74) * nuclear_blaze * 1.35;
    let disk_base = vec3<f32>(0.42, 0.56, 0.82) * exp(-r / 5.0) * z_disk * 0.30;
    let arm_col = mix(vec3<f32>(0.46, 0.72, 1.00), vec3<f32>(0.88, 0.94, 1.00), star_grain * 0.55)
        * spiral_dens * (0.55 + 1.05 * micro_clouds + 0.75 * star_grain);
    let hii_col = vec3<f32>(1.00, 0.26, 0.54) * hii_knots;

    let col = (bulge_col + (disk_base + arm_col + hii_col) * dust_att) * 0.46;
    let alpha = clamp((bar_glow * 0.48 + nuclear_blaze * 0.44 + spiral_dens * 0.56 + exp(-r / 5.5) * z_disk * 0.18) * 0.44, 0.0, 0.94);
    if (alpha < 0.008) {
        discard;
    }
    return vec4<f32>(aces_tonemap(col), alpha);
}

// =========================================================================
// PASS 9B: VOLUMETRIC 3D STAR-FORMING NEBULAE, PLANETARY NEBULAE, SNRs &
//          DARK MOLECULAR DUST CLOUDS (18 REAL CATALOGED OBJECTS!)
// =========================================================================
struct NebulaInstIn {
    /// Camera-relative virtual 3D position (`xyz`) and billboard half-extent in virtual units (`w`).
    @location(0) pos_extent: vec4<f32>,
    /// Primary optical emission/dust RGB (`xyz`) + `kind` (`0=HII, 1=Reflection, 2=Planetary, 3=SNR, 4=DarkMolecular`).
    @location(1) primary_kind: vec4<f32>,
    /// Secondary optical emission/backlight RGB (`xyz`) + deterministic seed (`w`).
    @location(2) secondary_seed: vec4<f32>,
};

struct NebulaVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) primary_kind: vec4<f32>,
    @location(2) secondary_seed: vec4<f32>,
};

@vertex
fn nebula_vs(@builtin(vertex_index) vid: u32, inst: NebulaInstIn) -> NebulaVsOut {
    var out: NebulaVsOut;
    let corner = billboard_corner(vid);
    out.uv = corner;
    out.primary_kind = inst.primary_kind;
    out.secondary_seed = inst.secondary_seed;

    let ext = inst.pos_extent.w;
    if (ext <= 1.0e-5) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        return out;
    }
    let wpos = inst.pos_extent.xyz
        + frame.cam_right.xyz * (corner.x * ext)
        + frame.cam_up.xyz * (corner.y * ext);
    out.clip_pos = frame.view_proj * vec4<f32>(wpos, 1.0);
    return out;
}

@fragment
fn nebula_fs(in: NebulaVsOut) -> @location(0) vec4<f32> {
    let p = in.uv;
    let r = length(p);
    if (r >= 1.0) {
        discard;
    }
    let kind = in.primary_kind.w;
    let seed = in.secondary_seed.w;
    let c1 = in.primary_kind.rgb;
    let c2 = in.secondary_seed.rgb;

    // Domain-warped 3D procedural gas filaments anchored by unique real catalog seed
    let base_q = vec3<f32>(p * 2.8, seed * 7.3);
    let w1 = fbm3d(base_q, 4);
    let w2 = fbm3d(base_q * 2.2 + vec3<f32>(w1 * 1.9, -w1 * 1.6, 2.1), 4);
    let ridge = 1.0 - abs(w2 * 2.0 - 1.0);
    let env = smoothstep(1.0, 0.14, r);

    var col = vec3<f32>(0.0);
    var alpha = 0.0;

    if (kind > 3.5) {
        // 4: Dark Molecular Dust Cloud (Horsehead B33, Coalsack, Great Rift, Pipe Nebula!)
        // Dense dark silhouetted pillar/cloud with subtle rim-lit hydrogen backlighting
        let silhouette = smoothstep(0.32, 0.72, w1 * 0.58 + w2 * 0.42) * env;
        let rim = smoothstep(0.24, 0.44, w1 * 0.58 + w2 * 0.42) * (1.0 - smoothstep(0.44, 0.68, w1 * 0.58 + w2 * 0.42)) * env;
        col = c1 * silhouette + c2 * rim * 1.15;
        alpha = clamp(silhouette * 0.86 + rim * 0.45, 0.0, 0.90);
    } else if (kind > 2.5) {
        // 3: Supernova Remnant (Crab M1 / Veil NGC 6960): shock-heated lacy synchrotron filigree!
        let shell = exp(-pow((r - 0.58 + (w1 - 0.5) * 0.24) * 5.2, 2.0));
        let web = pow(ridge, 2.6) * env;
        let core_pwn = exp(-r * r * 6.0) * 0.75;
        col = mix(c1, c2, w2) * (shell * 0.95 + web * 1.15) + c1 * core_pwn;
        alpha = clamp((shell * 0.65 + web * 0.55 + core_pwn * 0.45) * env, 0.0, 0.88);
    } else if (kind > 1.5) {
        // 2: Planetary Nebula (Ring M57 / Helix NGC 7293): crisp ionized double torus + central white dwarf!
        let torus = exp(-pow((r - 0.54 + (w1 - 0.5) * 0.14) * 6.5, 2.0));
        let outer = exp(-pow((r - 0.70) * 6.0, 2.0)) * 0.55;
        let wd_core = exp(-r * r * 48.0) * 1.8;
        col = c1 * torus * (0.75 + 0.5 * ridge) + c2 * outer + vec3<f32>(0.85, 0.95, 1.0) * wd_core;
        alpha = clamp((torus * 0.82 + outer * 0.5 + wd_core * 0.7) * env, 0.0, 0.92);
    } else if (kind > 0.5) {
        // 1: Reflection Nebula (Pleiades M45): silky sapphire gossamer striations!
        let streaks = pow(ridge, 1.8) * (0.5 + 0.5 * sin(p.x * 9.0 + w1 * 5.0));
        let core_glow = exp(-r * r * 4.5);
        col = mix(c1, c2, core_glow * 0.6 + w2 * 0.4) * (streaks * 0.92 + core_glow * 0.72) * env;
        alpha = clamp((streaks * 0.55 + core_glow * 0.48) * env, 0.0, 0.82);
    } else {
        // 0: H-II Star-Forming Emission Nebula (Orion M42, Eagle Pillars M16, Carina, Lagoon, Trifid, Rosette, Tarantula!)
        let cloud = smoothstep(0.24, 0.82, w1 * 0.55 + ridge * 0.45) * env;
        let pillars = smoothstep(0.56, 0.80, fbm3d(base_q * 1.7 + vec3<f32>(0.0, 2.3, 4.7), 3)) * smoothstep(0.85, 0.20, r);
        let ob_core = exp(-r * r * 7.5) * 1.25;
        // Dark dust carving inside H-II cloud (like Trifid dust lanes & Eagle Pillars!)
        let dust_carve = 1.0 - pillars * 0.58;
        col = (mix(c1, c2, smoothstep(0.32, 0.72, w2)) * cloud * 1.25 * dust_carve)
            + mix(c2, vec3<f32>(1.0, 0.95, 0.88), 0.55) * ob_core;
        alpha = clamp((cloud * 0.72 + ob_core * 0.58) * env, 0.0, 0.90);
    }

    if (alpha < 0.012) {
        discard;
    }
    return vec4<f32>(aces_tonemap(col), alpha);
}

// =========================================================================
// PASS 9C: REAL-TIME RELATIVISTIC BLACK HOLE ACCRETION DISK, PHOTON RING,
//          GRAVITATIONAL LENSING & SYNCHROTRON JETS (15 REAL BLACK HOLES!)
// =========================================================================
struct BlackHoleInstIn {
    /// Camera-relative virtual 3D position (`xyz`) and visual outer accretion disk radius (`w`).
    @location(0) pos_radius: vec4<f32>,
    /// Spin/jet axis unit vector (`xyz`) + `has_relativistic_jet` (`w > 0.5`).
    @location(1) axis_jet: vec4<f32>,
    /// `(kerr_spin, inclination_rad, glow_boost, phase_seed)`.
    @location(2) params: vec4<f32>,
};

struct BlackHoleVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) axis_jet: vec4<f32>,
    @location(2) params: vec4<f32>,
};

@vertex
fn bh_vs(@builtin(vertex_index) vid: u32, inst: BlackHoleInstIn) -> BlackHoleVsOut {
    var out: BlackHoleVsOut;
    let corner = billboard_corner(vid);
    out.uv = corner;
    out.axis_jet = inst.axis_jet;
    out.params = inst.params;

    let rad = inst.pos_radius.w;
    if (rad <= 1.0e-5) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        return out;
    }
    // Orient billboard around screen-projected spin axis so relativistic jets & disk tilt align in true 3D!
    let ax_x = dot(inst.axis_jet.xyz, frame.cam_right.xyz);
    let ax_y = dot(inst.axis_jet.xyz, frame.cam_up.xyz);
    let ax_len = length(vec2<f32>(ax_x, ax_y));
    var up_b = frame.cam_up.xyz;
    var right_b = frame.cam_right.xyz;
    if (ax_len > 0.02) {
        let dir2 = vec2<f32>(ax_x / ax_len, ax_y / ax_len);
        let perp2 = vec2<f32>(dir2.y, -dir2.x);
        right_b = frame.cam_right.xyz * perp2.x + frame.cam_up.xyz * perp2.y;
        up_b = frame.cam_right.xyz * dir2.x + frame.cam_up.xyz * dir2.y;
    }
    let wpos = inst.pos_radius.xyz
        + right_b * (corner.x * rad)
        + up_b * (corner.y * rad);
    out.clip_pos = frame.view_proj * vec4<f32>(wpos, 1.0);
    return out;
}

@fragment
fn bh_fs(in: BlackHoleVsOut) -> @location(0) vec4<f32> {
    let p = in.uv;
    let r = length(p);
    if (r >= 1.0) {
        discard;
    }
    let t = frame.sun_dir_time.w;
    let spin = clamp(in.params.x, 0.0, 0.998);
    let tilt = clamp(abs(sin(in.params.y)), 0.16, 0.72);
    let boost = in.params.z;
    let seed = in.params.w;
    let has_jet = in.axis_jet.w > 0.5;

    // 1. Pitch-black Event Horizon Shadow (`r_shadow = 0.21`) + razor-crisp blazing Einstein Photon Ring!
    let r_shadow = 0.21;
    let shadow_mask = 1.0 - smoothstep(r_shadow * 0.95, r_shadow * 1.02, r);
    let photon_ring = exp(-pow((r - r_shadow * 1.03) * 62.0, 2.0)) * 3.1
                    + exp(-pow((r - r_shadow * 1.06) * 24.0, 2.0)) * 0.85;

    // 2. Relativistic Doppler Beaming (approaching left side blazing white-gold, receding right deep molten amber!)
    let doppler = clamp(1.0 - p.x * (0.78 + 0.38 * spin), 0.24, 2.05);
    let doppler_col = mix(vec3<f32>(1.00, 0.26, 0.04), vec3<f32>(1.00, 0.86, 0.64), smoothstep(0.42, 1.55, doppler));
    let hot_blue = vec3<f32>(0.92, 0.96, 1.00);

    // 3. Equatorial Accretion Disk (`y` foreshortened by inclination `tilt`, razor-sharp magnetorotational filaments!)
    let disk_p = vec2<f32>(p.x, p.y / tilt);
    let r_disk = length(disk_p);
    let ang_disk = atan2(disk_p.y, disk_p.x);
    let shear_a = sin(ang_disk * 6.0 - log(max(r_disk, 0.06)) * 22.0 - t * 2.4 + seed * 6.0);
    let shear_b = sin(ang_disk * 14.0 - log(max(r_disk, 0.06)) * 42.0 - t * 3.6 + seed * 9.0);
    let spiral = 0.42 + 0.34 * (0.5 + 0.5 * shear_a) + 0.32 * pow(0.5 + 0.5 * shear_b, 2.2);
    let turb = fbm3d(vec3<f32>(disk_p * 9.5, t * 0.22 + seed), 4);
    let fil_ridge = 1.0 - abs(fbm3d(vec3<f32>(cos(ang_disk) * 5.0, sin(ang_disk) * 5.0, r_disk * 14.0 - t * 0.5), 3) * 2.0 - 1.0);
    let disk_band = smoothstep(r_shadow * 1.02, r_shadow * 1.38, r_disk)
                  * smoothstep(0.97, 0.34, r_disk)
                  * exp(-abs(p.y) * (6.8 / tilt) * 0.22);
    // Front equatorial disk passes IN FRONT of shadow when `p.y < 0`!
    let front_disk = disk_band * smoothstep(0.05, -0.04, p.y);
    let back_disk = disk_band * (1.0 - smoothstep(0.05, -0.04, p.y)) * (1.0 - shadow_mask);
    let eq_plasma = (front_disk + back_disk) * spiral * (0.45 + 0.72 * turb + 0.48 * pow(fil_ridge, 2.0));

    // 4. Gravitationally Lensed Upper & Lower Warped Far-Side Accretion Arches (Kip Thorne / Gargantua!)
    let arch_r = length(vec2<f32>(p.x * 1.03, p.y * 1.11));
    let arch_band = exp(-pow((arch_r - r_shadow * 1.16) * 14.5, 2.0))
                  * smoothstep(0.02, 0.14, abs(p.y))
                  * (1.0 - shadow_mask * 0.94);
    let arch_ang = atan2(p.y, p.x);
    let arch_tex = (0.55 + 0.45 * sin(arch_ang * 11.0 + t * 2.0 + seed * 4.0)) * (0.55 + 0.65 * fil_ridge);
    let lensed_arch = arch_band * arch_tex * 1.28;

    // 5. Gravitational Lensing Einstein Halo Glow + Twin Collimated Relativistic Synchrotron Jets!
    let einstein_halo = exp(-pow((r - r_shadow * 1.35) * 4.2, 2.0)) * 0.26 * (1.0 - shadow_mask);
    var jet_col = vec3<f32>(0.0);
    var jet_a = 0.0;
    if (has_jet) {
        let jet_cone = exp(-pow(p.x / max(0.032 + abs(p.y) * 0.095, 0.025), 2.0));
        let jet_len = smoothstep(r_shadow * 0.85, r_shadow * 1.45, abs(p.y)) * smoothstep(0.99, 0.30, abs(p.y));
        let jet_knot = 0.68 + 0.32 * sin(abs(p.y) * 28.0 - t * 3.8 + seed * 5.0);
        let j_int = jet_cone * jet_len * jet_knot * 1.35;
        jet_col = mix(vec3<f32>(0.36, 0.68, 1.00), vec3<f32>(0.88, 0.94, 1.00), jet_cone * 0.65) * j_int;
        jet_a = clamp(j_int * 0.72, 0.0, 0.85);
    }

    let disk_hdr = doppler_col * (eq_plasma * 1.55 + lensed_arch * 1.10) * pow(doppler, 1.25)
                 + mix(doppler_col, hot_blue, 0.55) * photon_ring * (0.65 + 0.55 * doppler)
                 + vec3<f32>(1.00, 0.64, 0.28) * einstein_halo
                 + jet_col;

    // Inside the Event Horizon shadow, ONLY front-side accretion plasma & subtle front jet shine;
    // the shadow core itself stays pitch-black (`alpha = 0.98`) occluding background stars!
    let final_rgb = aces_tonemap(disk_hdr * boost) * (1.0 - shadow_mask * (1.0 - clamp(front_disk * 1.4, 0.0, 1.0)));
    let alpha = clamp(
        max(shadow_mask * 0.98, clamp((eq_plasma + lensed_arch + photon_ring * 0.7 + einstein_halo + jet_a), 0.0, 0.96)),
        0.0,
        0.99
    );
    if (alpha < 0.015) {
        discard;
    }
    return vec4<f32>(final_rgb, alpha);
}
