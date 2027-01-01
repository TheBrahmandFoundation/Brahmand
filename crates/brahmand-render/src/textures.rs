//! Real NASA/USGS/Solar System Scope Equirectangular Texture Bank for `brahmand-render`.

use std::collections::HashMap;
use std::path::Path;

use brahmand_kernel::{
    NAIF_CHARON, NAIF_EARTH, NAIF_JUPITER_BARYCENTER, NAIF_MARS_BARYCENTER,
    NAIF_MERCURY_BARYCENTER, NAIF_MOON, NAIF_NEPTUNE_BARYCENTER, NAIF_PLUTO_BARYCENTER,
    NAIF_SATURN_BARYCENTER, NAIF_SUN, NAIF_TITAN, NAIF_TRITON, NAIF_URANUS_BARYCENTER,
    NAIF_VENUS_BARYCENTER, PlanetaryMoonCatalog,
};

/// Uploaded GPU texture paired with its sampled view.
pub struct GpuTexture {
    pub _texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub is_real_asset: bool,
}

/// Complete set of planetary, ring, night-light, cloud, and galactic sky textures.
pub struct TextureBank {
    pub milky_way: GpuTexture,
    pub earth_night: GpuTexture,
    pub earth_clouds: GpuTexture,
    pub saturn_rings: GpuTexture,
    pub black_dummy: GpuTexture,
    pub body_albedos: HashMap<i32, GpuTexture>,
    pub loaded_real_count: usize,
    pub missing_files: Vec<String>,
}

impl TextureBank {
    /// Load all real high-res planetary/sky maps from `textures_dir` onto the Metal/Vulkan GPU.
    pub fn load(device: &wgpu::Device, queue: &wgpu::Queue, textures_dir: &Path) -> Self {
        let mut loaded_real_count = 0usize;
        let mut missing_files = Vec::new();

        let mut load_or_fallback =
            |filename: &str, srgb: bool, fallback_rgba: [u8; 4]| -> GpuTexture {
                let path = textures_dir.join(filename);
                if let Ok(img) = image::open(&path) {
                    let rgba = img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    loaded_real_count += 1;
                    return upload_rgba_texture(device, queue, filename, (w, h), &rgba, srgb, true);
                }
                missing_files.push(filename.to_string());
                upload_solid_4x4(device, queue, filename, fallback_rgba, srgb)
            };

        let milky_way = load_or_fallback("milky_way.jpg", true, [6, 9, 15, 255]);
        let earth_night = load_or_fallback("earth_night.jpg", true, [0, 0, 0, 255]);
        let earth_clouds = load_or_fallback("earth_clouds.jpg", false, [0, 0, 0, 255]);
        let black_dummy = upload_solid_4x4(device, queue, "black_dummy", [0, 0, 0, 255], false);

        let mut body_albedos = HashMap::new();
        let specs: &[(i32, &str, [u8; 4])] = &[
            (NAIF_SUN, "sun.jpg", [255, 224, 150, 255]),
            (NAIF_MERCURY_BARYCENTER, "mercury.jpg", [145, 142, 138, 255]),
            (NAIF_VENUS_BARYCENTER, "venus.jpg", [218, 188, 136, 255]),
            (NAIF_EARTH, "earth_day.jpg", [46, 92, 154, 255]),
            (NAIF_MOON, "moon.jpg", [162, 160, 156, 255]),
            (NAIF_MARS_BARYCENTER, "mars.jpg", [188, 102, 68, 255]),
            (NAIF_JUPITER_BARYCENTER, "jupiter.jpg", [204, 174, 142, 255]),
            (NAIF_SATURN_BARYCENTER, "saturn.jpg", [222, 198, 152, 255]),
            (NAIF_URANUS_BARYCENTER, "uranus.jpg", [158, 212, 222, 255]),
            (NAIF_NEPTUNE_BARYCENTER, "neptune.jpg", [72, 114, 206, 255]),
            (NAIF_PLUTO_BARYCENTER, "pluto.jpg", [194, 172, 156, 255]),
            // NASA/JPL/USGS Planetary Satellite Global Maps (`data/textures/moons/*.jpg`)
            (501, "moons/io.jpg", [235, 214, 122, 255]),
            (502, "moons/europa.jpg", [214, 204, 189, 255]),
            (503, "moons/ganymede.jpg", [176, 168, 156, 255]),
            (504, "moons/callisto.jpg", [130, 122, 114, 255]),
            (601, "moons/mimas.jpg", [196, 194, 190, 255]),
            (602, "moons/enceladus.jpg", [240, 242, 248, 255]),
            (603, "moons/tethys.jpg", [222, 224, 228, 255]),
            (604, "moons/dione.jpg", [214, 214, 218, 255]),
            (605, "moons/rhea.jpg", [204, 204, 208, 255]),
            (608, "moons/iapetus.jpg", [158, 146, 134, 255]),
            (NAIF_TRITON, "moons/triton.jpg", [214, 200, 194, 255]),
            (NAIF_CHARON, "moons/charon.jpg", [158, 152, 148, 255]),
        ];

        for &(naif_id, file, fallback) in specs {
            let tex = load_or_fallback(file, true, fallback);
            body_albedos.insert(naif_id, tex);
        }
        // Titan's authentic Cassini orange-gold organic tholin haze global albedo
        body_albedos.insert(
            NAIF_TITAN,
            upload_solid_4x4(device, queue, "titan_haze_albedo", [226, 172, 92, 255], true),
        );
        drop(load_or_fallback);

        let saturn_rings = load_saturn_ring_or_cassini_fallback(
            device,
            queue,
            textures_dir,
            &mut loaded_real_count,
            &mut missing_files,
        );

        Self {
            milky_way,
            earth_night,
            earth_clouds,
            saturn_rings,
            black_dummy,
            body_albedos,
            loaded_real_count,
            missing_files,
        }
    }

    /// Register exact JPL SSD geometric-albedo solid fallback maps for any planetary moons
    /// without dedicated global equirectangular maps (Phobos, Deimos, Uranus moons, small Pluto moons).
    pub fn register_moon_albedo_fallbacks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        moons: &PlanetaryMoonCatalog,
    ) {
        for moon in &moons.moons {
            if self.body_albedos.contains_key(&moon.naif_id) {
                continue;
            }
            let rgba = [
                (moon.surface_rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
                (moon.surface_rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
                (moon.surface_rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
                255,
            ];
            let tex = upload_solid_4x4(device, queue, &moon.name, rgba, true);
            self.body_albedos.insert(moon.naif_id, tex);
        }
    }

    pub fn albedo_for(&self, naif_id: i32) -> &GpuTexture {
        self.body_albedos
            .get(&naif_id)
            .unwrap_or(&self.black_dummy)
    }
}

/// Load real `saturn_ring_alpha.png`, or if missing generate an authentic Cassini D/C/B/Cassini-Division/A/Encke radial strip.
fn load_saturn_ring_or_cassini_fallback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    textures_dir: &Path,
    loaded_real_count: &mut usize,
    missing_files: &mut Vec<String>,
) -> GpuTexture {
    let path = textures_dir.join("saturn_ring_alpha.png");
    if let Ok(img) = image::open(&path) {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        *loaded_real_count += 1;
        return upload_rgba_texture(device, queue, "saturn_ring_alpha.png", (w, h), &rgba, true, true);
    }
    missing_files.push("saturn_ring_alpha.png".to_string());

    // Authentic physical radial zones of Saturn's rings (66,900 km -> 140,220 km)
    let w = 512u32;
    let h = 4u32;
    let mut pixels = vec![0u8; (w * h * 4) as usize];
    for x in 0..w {
        let u = (x as f32) / ((w - 1) as f32);
        let r_km = 66_900.0 + u * (140_220.0 - 66_900.0);
        let (rgb, alpha): ([f32; 3], f32) = if r_km < 74_510.0 {
            ([0.55, 0.50, 0.44], 0.06) // D ring
        } else if r_km < 92_000.0 {
            ([0.62, 0.56, 0.48], 0.24) // C crepe ring
        } else if r_km < 117_580.0 {
            let ripple = 0.85 + 0.15 * ((r_km * 0.012).sin());
            ([0.88 * ripple, 0.81 * ripple, 0.68 * ripple], 0.92) // Dense icy B ring
        } else if r_km < 122_170.0 {
            ([0.35, 0.32, 0.28], 0.04) // Cassini Division
        } else if (133_420.0..133_750.0).contains(&r_km) {
            ([0.30, 0.28, 0.24], 0.02) // Encke Gap
        } else if r_km < 136_775.0 {
            ([0.78, 0.72, 0.62], 0.68) // A ring
        } else if (140_100.0..140_220.0).contains(&r_km) {
            ([0.85, 0.80, 0.72], 0.35) // Narrow F ring
        } else {
            ([0.0, 0.0, 0.0], 0.0)
        };
        for y in 0..h {
            let idx = ((y * w + x) * 4) as usize;
            pixels[idx] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 3] = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    upload_rgba_texture(
        device,
        queue,
        "saturn_ring_fallback",
        (w, h),
        &pixels,
        true,
        false,
    )
}

fn upload_solid_4x4(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: [u8; 4],
    srgb: bool,
) -> GpuTexture {
    let mut data = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        data.extend_from_slice(&rgba);
    }
    upload_rgba_texture(device, queue, label, (4, 4), &data, srgb, false)
}

fn upload_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    (width, height): (u32, u32),
    rgba: &[u8],
    srgb: bool,
    is_real_asset: bool,
) -> GpuTexture {
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTexture {
        _texture: texture,
        view,
        is_real_asset,
    }
}
