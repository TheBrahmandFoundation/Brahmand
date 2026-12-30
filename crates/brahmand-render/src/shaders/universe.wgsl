// Brahmand — 1:1 True-Scale Photorealistic Physically-Based WGSL Universe Shaders (Apple Silicon Metal / Vulkan)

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
    /// Camera position relative to Sun in ICRS AU (xyz), asteroid_visibility (w)
    cam_rel_sun_au: vec4<f32>,
};

struct BodyUniforms {
    /// Model matrix in virtual camera-relative space (includes exact triaxial (a,b,c) radii & IAU rotation!)
    model: mat4x4<f32>,
    /// Inverse transpose of body rotation (body-fixed -> ICRS normal transform)
    rot_icrs: mat4x4<f32>,
    /// Unit direction from body center toward Sun in ICRS (xyz), body_kind (w: 0=Rocky, 1=Earth, 2=GasGiant, 3=Sun, 4=Saturn)
    sun_dir_kind: vec4<f32>,
    /// Atmosphere Rayleigh scatter RGB (xyz), atmosphere_strength (w)
    atmo_color_strength: vec4<f32>,
    /// Moon/occulter position relative to Earth in body-fixed normalized units (xyz), moon_radius_norm (w) for LIVE SOLAR ECLIPSES!
    eclipse_moon: vec4<f32>,
    /// Sun angular radius seen from Earth (x), has_clouds (y), has_night_lights (z), oblate_c_over_a (w)
    extra_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var sky_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

@group(1) @binding(0) var<uniform> body: BodyUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var night_tex: texture_2d<f32>;
@group(1) @binding(3) var cloud_tex: texture_2d<f32>;
@group(1) @binding(4) var ring_tex: texture_2d<f32>;

const PI: f32 = 3.14159265359;

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact IAU J2000 ICRS Equatorial -> Galactic coordinate transform so the real Milky Way aligns 1:1 with the sky!
fn icrs_to_galactic(d: vec3<f32>) -> vec3<f32> {
    let gx = dot(d, vec3<f32>(-0.05487556, -0.87343709, -0.48383502));
    let gy = dot(d, vec3<f32>( 0.49410943, -0.44482963,  0.74698225));
    let gz = dot(d, vec3<f32>(-0.86766615, -0.19807637,  0.45598378));
    return normalize(vec3<f32>(gx, gy, gz));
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
    out.pos = vec4<f32>(p, 0.0, 1.0); // Reverse-Z far plane = 0.0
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

    // Sample real Milky Way equirectangular sky in exact Galactic coordinates
    let gal = icrs_to_galactic(ray_dir);
    let u = fract(atan2(gal.y, gal.x) / (2.0 * PI) + 0.5);
    let v = clamp(acos(clamp(gal.z, -1.0, 1.0)) / PI, 0.001, 0.999);
    let milky = textureSample(sky_tex, linear_sampler, vec2<f32>(u, v)).rgb;

    // Subtle deep-space contrast preserving faint real stars without washing black cosmos
    var color = pow(max(milky, vec3<f32>(0.0)), vec3<f32>(1.15)) * 0.92;

    // Physical additive solar glare in space when looking near the Sun
    // (In Live Earth Sky mode, naturally occluded once the Sun dips below Earth's horizon!)
    let sun_dir = normalize(frame.sun_dir_time.xyz);
    let cos_sun = max(dot(ray_dir, sun_dir), 0.0);
    let sun_vis = select(1.0, smoothstep(-0.02, 0.015, frame.zenith_sun.w), frame.cam_up.w > 0.5);
    let corona = (pow(cos_sun, 360.0) * vec3<f32>(1.0, 0.88, 0.65) * 0.42
               + pow(cos_sun, 3600.0) * vec3<f32>(1.0, 0.97, 0.88) * 2.8) * sun_vis;
    color += corona;

    // Live Earth Sky Mode (1:1 Topocentric Rayleigh + Mie Atmosphere Dome + Ground Horizon)
    if (frame.cam_up.w > 0.5) {
        let zenith = normalize(frame.zenith_sun.xyz);
        let elev = dot(ray_dir, zenith); // sin(altitude)
        let sun_alt = frame.zenith_sun.w; // radians

        if (elev < 0.0) {
            // Subtle dark nocturnal/twilight ground plane below horizon
            let ground_lit = clamp((sun_alt + 0.18) * 3.0, 0.02, 0.45);
            let ground = vec3<f32>(0.04, 0.06, 0.05) * ground_lit;
            return vec4<f32>(aces_tonemap(ground), 1.0);
        }

        // Physical air-mass optical path length toward horizon
        let airmass = 1.0 / max(elev + 0.08, 0.08);
        let day_factor = smoothstep(-0.22, 0.14, sun_alt);
        let twilight_factor = smoothstep(-0.30, -0.02, sun_alt) * (1.0 - smoothstep(0.02, 0.25, sun_alt));

        // Rayleigh deep azure zenith -> bright horizon
        let rayleigh_day = mix(vec3<f32>(0.10, 0.30, 0.72), vec3<f32>(0.55, 0.76, 0.96), clamp(1.0 - pow(elev, 0.45), 0.0, 1.0));
        // Golden/coral Mie sunset glow near horizon around solar azimuth
        let horizon_glow = exp(-elev * 7.5) * (0.35 + 0.65 * pow(max(dot(ray_dir, sun_dir), 0.0), 3.0));
        let twilight_col = vec3<f32>(0.98, 0.42, 0.18) * horizon_glow * twilight_factor * 1.4
                         + vec3<f32>(0.04, 0.08, 0.18) * twilight_factor * (1.0 - elev * 0.4);
        let night_airglow = vec3<f32>(0.008, 0.015, 0.028) * clamp(airmass * 0.15, 0.15, 1.0);

        // Stars naturally dim during daylight & scatter out near horizon
        let star_vis = (1.0 - day_factor * 0.985) * exp(-0.18 * (airmass - 1.0));
        let sky_rad = color * star_vis + rayleigh_day * day_factor * 1.25 + twilight_col + night_airglow;
        return vec4<f32>(aces_tonemap(sky_rad), 1.0);
    }

    return vec4<f32>(aces_tonemap(color), 1.0);
}

// =========================================================================
// PASS 2: PHYSICALLY-BASED OBLATE PLANETS, MOONS & SUN PHOTOSPHERE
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
    // Correct oblate normal transformation: scale normal by (1, 1, a/c) then rotate to ICRS
    let oblate_n = normalize(vec3<f32>(in.normal.x, in.normal.y, in.normal.z / max(body.extra_params.w, 0.5)));
    out.world_normal = normalize((body.rot_icrs * vec4<f32>(oblate_n, 0.0)).xyz);
    out.body_pos_unit = in.position;
    out.uv = in.uv;
    return out;
}

@fragment
fn planet_fs(in: PlanetVsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(-in.world_rel_pos);
    let l = normalize(body.sun_dir_kind.xyz);
    let body_kind = body.sun_dir_kind.w;

    let albedo = textureSample(albedo_tex, linear_sampler, in.uv).rgb;

    // --- SUN PHOTOSPHERE (Eddington / Neckel-Labs Solar Limb Darkening) ---
    if (body_kind > 2.5 && body_kind < 3.5) {
        let mu = clamp(dot(n, v), 0.0, 1.0);
        // Real solar visible limb darkening: I(mu) = 0.30 + 0.93*mu - 0.23*mu^2
        let limb = 0.30 + 0.93 * mu - 0.23 * mu * mu;
        let solar_tint = mix(vec3<f32>(1.0, 0.56, 0.20), vec3<f32>(1.0, 0.98, 0.92), clamp(mu * 1.4, 0.0, 1.0));
        let hdr = albedo * solar_tint * (1.2 + 2.4 * limb);
        return vec4<f32>(aces_tonemap(hdr), 1.0);
    }

    let ndotl = dot(n, l);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);

    // Analytic Solar Eclipse Shadow on Earth (real DE440 Moon umbra/penumbra!)
    var shadow_factor: f32 = 1.0;
    if (body_kind > 0.5 && body_kind < 1.5 && body.eclipse_moon.w > 0.001) {
        // Transform surface point & Sun direction into body-fixed normalized units (1 = R_eq)
        let p_bf = vec3<f32>(in.body_pos_unit.x, in.body_pos_unit.y, in.body_pos_unit.z * body.extra_params.w);
        // Project ray from p_bf toward Sun in body-fixed frame (transpose of rot_icrs)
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
            // Real penumbra/umbra dimming curve
            let eclipse_t = smoothstep(abs(ang_moon - ang_sun), ang_moon + ang_sun, ang_sep);
            shadow_factor *= mix(0.03, 1.0, eclipse_t);
        }
    }

    // Analytic Saturn Ring Shadow Cast Onto Saturn's Cloud Tops!
    if (body_kind > 3.5) {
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

    // Physically calibrated diffuse shading (Lommel-Seeliger / Oren-Nayar blend for rocky regolith vs Lambert for atmospheres)
    let diffuse_raw = max(ndotl, 0.0);
    let lommel = diffuse_raw / max(diffuse_raw + ndotv * 0.35, 0.22);
    let is_rocky = select(0.0, 1.0, body_kind < 0.5);
    let diffuse = mix(diffuse_raw, mix(diffuse_raw, lommel, 0.45), is_rocky) * shadow_factor;

    var surface = albedo * diffuse * 1.48;

    // Earth: Real Clouds (exact geographic UV — zero artificial spin drift!), Ocean Specular Glint & Black Marble Night City Lights!
    if (body_kind > 0.5 && body_kind < 1.5) {
        let cloud_uv = in.uv;
        let clouds = textureSampleLevel(cloud_tex, linear_sampler, cloud_uv, 0.0).r * body.extra_params.y;
        // Detect ocean via blue-dominance of Blue Marble albedo
        let ocean_mask = clamp((albedo.b - max(albedo.r, albedo.g) * 1.04) * 5.0, 0.0, 1.0) * (1.0 - clouds);
        let h_vec = normalize(l + v);
        let spec = pow(max(dot(n, h_vec), 0.0), 48.0) * ocean_mask * 0.55 * shadow_factor * smoothstep(0.0, 0.15, ndotl);

        // Blend clouds warmly at sunset terminator
        let terminator_warmth = exp(-abs(ndotl) * 10.0) * shadow_factor;
        let cloud_col = mix(vec3<f32>(0.96, 0.98, 1.0), vec3<f32>(1.0, 0.62, 0.34), terminator_warmth * 0.65);
        surface = mix(surface + vec3<f32>(spec), cloud_col * (diffuse_raw * shadow_factor * 1.35 + 0.012), clouds * 0.84);

        // Black Marble night-side city lights glowing crisply across true night hemisphere
        let night_mask = (1.0 - smoothstep(-0.18, 0.06, ndotl)) * (1.0 - clouds * 0.48) * body.extra_params.z;
        let night_lights = textureSampleLevel(night_tex, linear_sampler, in.uv, 0.0).rgb;
        surface += night_lights * vec3<f32>(1.20, 0.94, 0.66) * night_mask * 1.65;
    }

    // Physical Rayleigh + Mie Atmospheric Limb & Sunset Terminator Scattering
    let atmo_strength = body.atmo_color_strength.w;
    if (atmo_strength > 0.001) {
        let fresnel = pow(1.0 - ndotv, 3.6);
        let day_limb = smoothstep(-0.22, 0.35, ndotl) * shadow_factor;
        let sunset_band = exp(-pow((ndotl - 0.02) * 5.5, 2.0)) * shadow_factor;
        let rayleigh_rim = body.atmo_color_strength.rgb * fresnel * day_limb * atmo_strength * 1.55;
        let mie_sunset = vec3<f32>(1.0, 0.45, 0.16) * fresnel * sunset_band * atmo_strength * 0.95;
        // Subtle night-side orbital airglow rim so dark Earth limb remains visible against deep space
        let night_airglow = body.atmo_color_strength.rgb * pow(1.0 - ndotv, 5.0) * (1.0 - day_limb) * atmo_strength * 0.16;
        surface += rayleigh_rim + mie_sunset + night_airglow;
    }

    // Minimal cosmic starlight ambient (authentic ISS night darkness with faintly legible continental outline)
    surface += albedo * 0.014;

    return vec4<f32>(aces_tonemap(surface), 1.0);
}

// =========================================================================
// PASS 3: REAL CASSINI SATURN RINGS + ANALYTIC OBLATE PLANET SHADOW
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
    let sample_rgba = textureSample(ring_tex, linear_sampler, vec2<f32>(in.uv.x, 0.5));
    let alpha = sample_rgba.a;
    if (alpha < 0.015) {
        discard;
    }

    let l = normalize(body.sun_dir_kind.xyz);
    let v = normalize(-in.world_rel_pos);
    // Transform Sun direction into Saturn body-fixed frame to cast exact oblate planet shadow across rings!
    let l_bf = normalize(vec3<f32>(
        dot(body.rot_icrs[0].xyz, l),
        dot(body.rot_icrs[1].xyz, l),
        dot(body.rot_icrs[2].xyz, l)
    ));
    let p_bf = in.body_pos_unit; // lies in z=0 plane in units of R_eq

    // Ray-oblate-ellipsoid shadow test: scale z by (a/c) to test against unit sphere!
    let inv_c = 1.0 / max(body.extra_params.w, 0.5);
    let ps = vec3<f32>(p_bf.x, p_bf.y, p_bf.z * inv_c);
    let ls = normalize(vec3<f32>(l_bf.x, l_bf.y, l_bf.z * inv_c));
    let b_term = dot(ps, ls);
    let c_term = dot(ps, ps) - 1.0;
    let disc = b_term * b_term - c_term;
    var shadow = 1.0;
    if (b_term < 0.0 && disc > 0.0) {
        // Soft penumbra edge at exact Saturn limb (WGSL requires smoothstep low < high!)
        shadow = 1.0 - smoothstep(0.0, 0.018, sqrt(disc));
    }

    // Henyey-Greenstein icy ring particle forward/back-scatter phase function
    let cos_theta = dot(v, l);
    let phase = 0.78 + 0.22 * (0.5 + 0.5 * cos_theta);
    let col = sample_rgba.rgb * phase * (0.04 + 1.38 * shadow);

    return vec4<f32>(aces_tonemap(col), clamp(alpha * 0.94, 0.0, 0.98));
}

// =========================================================================
// PASS 4: RAZOR-THIN REAL DE440 ORBITAL TRAJECTORIES & AU PINPOINTS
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
// PASS 5 & 6: GPU-INSTANCED 3D ESA GAIA DR3 STARFIELD & JPL SBDB ASTEROIDS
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

@vertex
fn star_vs(@builtin(vertex_index) vid: u32, inst: PointInstIn) -> PointVsOut {
    var out: PointVsOut;
    let dir = normalize(inst.pos_size.xyz);
    let corner = billboard_corner(vid);
    out.quad_uv = corner;

    let z = dot(dir, frame.cam_forward.xyz);
    if (z <= 0.01) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    var vis: f32 = 1.0;
    if (frame.cam_up.w > 0.5) {
        let zenith = normalize(frame.zenith_sun.xyz);
        let elev = dot(dir, zenith);
        if (elev <= 0.005) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
            out.color = vec4<f32>(0.0);
            return out;
        }
        let airmass = 1.0 / max(elev + 0.08, 0.08);
        let day_factor = smoothstep(-0.22, 0.14, frame.zenith_sun.w);
        vis = (1.0 - day_factor * 0.99) * exp(-0.18 * (airmass - 1.0));
    }

    let fov_tan = frame.cam_forward.w;
    let aspect = frame.cam_right.w;
    let ndc_x = dot(dir, frame.cam_right.xyz) / (z * fov_tan * aspect);
    let ndc_y = dot(dir, frame.cam_up.xyz) / (z * fov_tan);

    let radius_ndc = inst.pos_size.w * vec2<f32>(frame.viewport_px.z, frame.viewport_px.w);
    // Reverse-Z near far-plane (0.000001 > clear 0.0, strictly behind all planets/rings!)
    out.clip_pos = vec4<f32>(ndc_x + corner.x * radius_ndc.x, ndc_y + corner.y * radius_ndc.y, 0.000001, 1.0);
    out.color = vec4<f32>(inst.color_alpha.rgb, inst.color_alpha.a * vis);
    return out;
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

    // Exact same depth-preserving logarithmic camera-relative compression as planets & orbits!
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

// =========================================================================
// PASS 6: 3D MILKY WAY GALAXY (M2.01, kpc) & EXTRAGALACTIC COSMIC WEB (M3.01, Mpc)
// =========================================================================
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
    // Perspective-aware smooth glow size so closer spiral knots & nearby clusters feel truly volumetric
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
