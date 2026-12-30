//! Milestone 5.03 — Cross-Platform Spatial XR & Multi-Target Platform HAL Contract.
//!
//! Defines the single shared cross-platform projection, stereoscopic dual-eye off-axis Reverse-Z
//! frustum math, geospatial passthrough anchor alignment (`WGS84 ENU <-> OpenXR XrSpace`),
//! and target platform capabilities across:
//! - Desktop: **macOS Apple Silicon Metal** (Mac-First), **Windows DX12/Vulkan (MSIX)**, **Linux / Omega OS Vulkan**
//! - Mobile: **iOS Metal (ARKit)**, **Android Vulkan (ARCore)**
//! - Spatial XR: **Apple Vision Pro (`visionOS CompositorServices`)**, **Android XR & Google AR Glasses (`OpenXR 1.1` / `Compose Glimmer`)**, **Meta Quest & Meta AR Glasses (`OpenXR Horizon OS`)**.

use crate::coords::LocalEnuAnchor;
use serde::{Deserialize, Serialize};

/// Canonical Innvt cross-platform & Spatial XR runtime target matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlatformTarget {
    MacOsMetal,
    WindowsDx12Msix,
    LinuxOmegaVulkan,
    IosMetalArKit,
    AndroidVulkanArCore,
    AppleVisionProCompositor,
    AndroidXrOpenXr11,
    MetaQuestHorizonOpenXr,
    OpticalArGlassesGlimmer,
}

/// Graphics & XR runtime capability profile for a target platform.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlatformCapabilityProfile {
    pub target: PlatformTarget,
    pub graphics_backend: &'static str,
    pub xr_runtime: &'static str,
    pub target_refresh_hz: u32,
    pub stereo_eyes: u8,
    pub additive_optical_waveguide: bool,
    pub supports_passthrough: bool,
    pub default_ipd_m: f64,
}

impl PlatformTarget {
    /// Retrieve exact verified hardware/runtime capabilities for this target.
    pub const fn profile(self) -> PlatformCapabilityProfile {
        match self {
            Self::MacOsMetal => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Metal (Apple Silicon)",
                xr_runtime: "2D Spatial Desktop",
                target_refresh_hz: 120,
                stereo_eyes: 1,
                additive_optical_waveguide: false,
                supports_passthrough: false,
                default_ipd_m: 0.0,
            },
            Self::WindowsDx12Msix => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-DX12 / Vulkan",
                xr_runtime: "2D Spatial Desktop + PCVR OpenXR",
                target_refresh_hz: 120,
                stereo_eyes: 1,
                additive_optical_waveguide: false,
                supports_passthrough: false,
                default_ipd_m: 0.0,
            },
            Self::LinuxOmegaVulkan => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Vulkan (Wayland / Omega Compositor)",
                xr_runtime: "Omega Native Spatial + Monado OpenXR",
                target_refresh_hz: 120,
                stereo_eyes: 1,
                additive_optical_waveguide: false,
                supports_passthrough: false,
                default_ipd_m: 0.0,
            },
            Self::IosMetalArKit => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Metal",
                xr_runtime: "ARKit WorldTrackingProvider",
                target_refresh_hz: 120,
                stereo_eyes: 1,
                additive_optical_waveguide: false,
                supports_passthrough: true,
                default_ipd_m: 0.0,
            },
            Self::AndroidVulkanArCore => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Vulkan",
                xr_runtime: "ARCore Geospatial API",
                target_refresh_hz: 120,
                stereo_eyes: 1,
                additive_optical_waveguide: false,
                supports_passthrough: true,
                default_ipd_m: 0.0,
            },
            Self::AppleVisionProCompositor => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Metal / visionOS CompositorServices",
                xr_runtime: "ARKit Enterprise + visionOS Spatial",
                target_refresh_hz: 90,
                stereo_eyes: 2,
                additive_optical_waveguide: false,
                supports_passthrough: true,
                default_ipd_m: 0.063,
            },
            Self::AndroidXrOpenXr11 => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Vulkan",
                xr_runtime: "OpenXR 1.1 / Jetpack XR",
                target_refresh_hz: 90,
                stereo_eyes: 2,
                additive_optical_waveguide: false,
                supports_passthrough: true,
                default_ipd_m: 0.063,
            },
            Self::MetaQuestHorizonOpenXr => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Vulkan",
                xr_runtime: "OpenXR 1.1 / Meta Horizon OS",
                target_refresh_hz: 90,
                stereo_eyes: 2,
                additive_optical_waveguide: false,
                supports_passthrough: true,
                default_ipd_m: 0.063,
            },
            Self::OpticalArGlassesGlimmer => PlatformCapabilityProfile {
                target: self,
                graphics_backend: "wgpu-Vulkan / Compose Glimmer",
                xr_runtime: "OpenXR 1.1 Additive Waveguide (#000000 Transparent)",
                target_refresh_hz: 60,
                stereo_eyes: 2,
                additive_optical_waveguide: true,
                supports_passthrough: true,
                default_ipd_m: 0.063,
            },
        }
    }
}

/// Asymmetric OpenXR / visionOS eye tangent angles (radians, signed per OpenXR `XrFovf`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct XrEyeFov {
    pub angle_left_rad: f64,
    pub angle_right_rad: f64,
    pub angle_up_rad: f64,
    pub angle_down_rad: f64,
}

/// Exact **Infinite Reverse-Z Off-Axis Stereoscopic Projection Matrix** (`column-major [f32; 16]`)
/// for `wgpu` Metal/Vulkan/DX12 (`z_ndc = 1` at `near_m`, `z_ndc -> 0` at `infinity`), supporting
/// zero-z-fighting cosmic rendering on Vision Pro, Android XR, and Meta Quest!
pub fn stereo_reverse_z_projection_col_major(fov: XrEyeFov, near_m: f64) -> [f32; 16] {
    let l = fov.angle_left_rad.tan();
    let r = fov.angle_right_rad.tan();
    let u = fov.angle_up_rad.tan();
    let d = fov.angle_down_rad.tan();
    let w = (r - l).max(1e-6);
    let h = (u - d).max(1e-6);

    // Column-major wgpu depth `[0, 1]` with Reverse-Z infinite far plane:
    //   x_clip = (2 / w) * x + ((r + l) / w) * (-z)
    //   y_clip = (2 / h) * y + ((u + d) / h) * (-z)
    //   z_clip = near_m  (so z_ndc = near_m / (-z) -> 1 at -z=near_m, 0 as -z->inf!)
    //   w_clip = -z
    [
        (2.0 / w) as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        (2.0 / h) as f32,
        0.0,
        0.0,
        ((r + l) / w) as f32,
        ((u + d) / h) as f32,
        0.0,
        -1.0,
        0.0,
        0.0,
        near_m as f32,
        0.0,
    ]
}

/// Dual-eye stereoscopic rig pose computed in local meters around the viewer's head origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoEyeRig {
    pub left_eye_offset_m: [f64; 3],
    pub right_eye_offset_m: [f64; 3],
    pub left_proj: [f32; 16],
    pub right_proj: [f32; 16],
}

/// Build symmetric-headset dual-eye rig for any stereo XR target (`AppleVisionPro`, `AndroidXr`, `MetaQuest`, `OpticalArGlasses`).
pub fn build_default_stereo_rig(target: PlatformTarget, near_m: f64) -> StereoEyeRig {
    let prof = target.profile();
    let half_ipd = 0.5 * prof.default_ipd_m;
    let fov_l = XrEyeFov {
        angle_left_rad: -0.82,
        angle_right_rad: 0.74,
        angle_up_rad: 0.78,
        angle_down_rad: -0.82,
    };
    let fov_r = XrEyeFov {
        angle_left_rad: -0.74,
        angle_right_rad: 0.82,
        angle_up_rad: 0.78,
        angle_down_rad: -0.82,
    };
    StereoEyeRig {
        left_eye_offset_m: [-half_ipd, 0.0, 0.0],
        right_eye_offset_m: [half_ipd, 0.0, 0.0],
        left_proj: stereo_reverse_z_projection_col_major(fov_l, near_m),
        right_proj: stereo_reverse_z_projection_col_major(fov_r, near_m),
    }
}

/// Bind an AR/XR Geospatial Anchor (`WGS84` lat/lon/alt) to local `OpenXR XrSpace` ENU meter coordinates.
pub fn xr_geospatial_anchor_enu(
    origin_lat_deg: f64,
    origin_lon_deg: f64,
    origin_alt_m: f64,
    target_lat_deg: f64,
    target_lon_deg: f64,
    target_alt_m: f64,
) -> [f64; 3] {
    let origin = LocalEnuAnchor::earth_wgs84(origin_lat_deg, origin_lon_deg, origin_alt_m);
    let target = LocalEnuAnchor::earth_wgs84(target_lat_deg, target_lon_deg, target_alt_m);
    origin.body_fixed_to_enu_m(target.enu_to_body_fixed_m([0.0, 0.0, 0.0]))
}
