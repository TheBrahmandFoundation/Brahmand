#![forbid(unsafe_code)]

//! 1:1 True-Scale Photorealistic Pure-Rust `wgpu` Renderer for Brahmand.
//!
//! Renders real NASA/JPL `DE440` & live `IAS15 + EIH 1PN` planetary motion at exact 1:1 physical
//! radii and distances (zero cartoon spheres!) on Apple Silicon Metal (and Vulkan/DX12/OpenXR):
//! - Real equirectangular NASA/USGS/Solar System Scope planetary albedo, Earth night lights, clouds,
//!   and Milky Way galactic dome.
//! - Physical Rayleigh + Mie atmospheric rim & sunset terminator scattering.
//! - Analytic 3D Saturn ring shadows on Saturn & oblate Saturn shadow across Cassini rings.
//! - Analytic 3D Lunar umbra/penumbra shadow cast live onto Earth during real solar eclipses.
//! - True 1:1 Live Earth Sky azimuth/altitude dome from any observer lat/lon/elevation.
//! - Dual interactive (`wgpu::Surface`) and deterministic offscreen Metal PNG capture (`--visual-verify`).

pub mod atlas;
pub mod camera;
pub mod craft_meshes;
pub mod mesh;
pub mod renderer;
pub mod textures;

pub use atlas::{TILE_ATLAS_CAPACITY, TILE_ATLAS_DIM, TileAtlasGpu};
pub use camera::{
    CameraMode, CosmicHoverPick, CursorPickContext, CursorZoomPick, TouchGestureController,
    TouchGestureDelta, UniverseCamera, pick_cosmic_target_under_cursor,
    pick_zoom_target_under_cursor,
};
pub use craft_meshes::{CraftInstance, CraftVertex, build_craft_mesh};
pub use renderer::{
    BrahmandRenderer, CosmicSceneMode, ExoplanetPlanetRenderItem, ExoplanetSystemRenderView,
    OrbitPolyline, RenderSceneInput, RenderStats, ResolvedStarRenderItem, ScreenProjection,
};
pub use textures::TextureBank;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("wgpu adapter unavailable: {0}")]
    NoAdapter(String),

    #[error("wgpu device request failed: {0}")]
    DeviceRequest(String),

    #[error("image/texture error: {0}")]
    Texture(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
