# Brahmand — Real-Physics 1:1 True-Scale Spatial Omniverse Engine

**Brahmand** (*ബ്രഹ്മാണ്ഡം* / *ब्रह्माण्ड* — *The Cosmic Sphere / The Omniverse*) is an open-source (`Apache-2.0`), pure-Rust (`#![forbid(unsafe_code)]`) 1:1 true-scale real-physics AR/VR and 2D spatial universe engine targeting macOS, Windows, Linux, iOS, iPadOS, Android, Apple Vision Pro (`visionOS`), Android XR / Google Glasses, and Meta Quest / Horizon OS.

Repository: **`TheBrahmandFoundation/Brahmand`** (`Apache-2.0` forever — zero proprietary server requirement, zero mock orbital data).

---

## Architecture (`7` Pure-Rust `#![forbid(unsafe_code)]` Crates)

| Crate | Responsibility |
| :--- | :--- |
| `brahmand-data` | SHA-256 + NSA CNSA 2.0 PQC (`pqc`: FIPS 203 `ML-KEM-1024`, byte-exact `INNVTKE1` hybrid envelope, FIPS 204 `ML-DSA-87`, Composite `Ed25519 + ML-DSA-87` `INNVT-COMP-SIG-V1` w/ `verify_strict()`) verified NASA/JPL/ESA/IAU/USGS/NIST scientific loaders. |
| `brahmand-ephemeris` | Authoritative NASA/JPL `DE440s` / `DE441` SPK + `pck00011.tpc` + `gm_de440.tpc`, IAU 2006/2000A CIO Earth orientation (`ERA(UT1)` + `Q_GCRS→CIRS`), live topocentric sky & refraction, solar/lunar umbra geometry, and deep-time precession/nutation. |
| `brahmand-physics` | 15th-order Gauss–Radau `IAS15` + symplectic `WHFast` N-body + Einstein–Infeld–Hoffmann `1PN` GR + oblate `J2/J4`, Reid (2019) Milky Way spiral kinematics, BLS exoplanet transit detection, Planck 2018 ΛCDM, S2/OGC 3D Tiles, and NIST Euler–Bernoulli FEM. |
| `brahmand-ai` | 100% standalone Apache-2.0 5-zone `[U] > [T] > [A]` `PortableMemKernel` (`OmniverseMemoryEngine`), open `AiProvider` trait, zero-network `OfflineTelemetryProvider`, secret-safe `ByokEndpointConfig`, and external `ava.h` C-ABI bridge specification. |
| `brahmand-kernel` | Renderer-agnostic `10^26 m → 1 mm` 4-level `i128 + f64` coordinate kernel, cross-platform Live Observer Location HAL, and 9-target cross-platform / XR stereo frustum & geospatial anchor HAL. |
| `brahmand-render` | Dual-Frustum Reverse-Z `wgpu 30` (Metal / Vulkan / DX12 / OpenXR-ready) 1:1 true-scale photorealistic renderer (NASA/USGS maps, Rayleigh/Mie atmosphere, Cassini rings, 40k Gaia DR3 stars, 60k JPL SBDB asteroids). |
| `brahmand-app` | Cross-platform Spatial Glassmorphism v3 desktop/spatial shell (`egui 0.38` + `wgpu 30`, Dark Luminous Sage `#7FD96B` / Light Botanical Grove `#2E6F2B`). |

---

## Fetching Required Official NASA/JPL Ephemeris Kernel (`de440s.bsp`, `31.2 MiB`)

To comply with the public OSS repository `< 25 MB` per-blob policy, large binary NASA/JPL SPK ephemeris kernels (`data/naif/*.bsp`) are excluded from Git via `.gitignore` and fetched directly from NASA/JPL NAIF (or verified official GitHub Release data packs) before building or running tests:

- **File:** `data/naif/de440s.bsp` (`32,726,016` bytes, Public Domain — US Gov / NASA JPL NAIF)
- **Official URL:** `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp`
- **SHA-256:** `c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2`
- **SHA-384 (CNSA 2.0):** `43f5305013c068ad4c2dde5ac85a79aa6b8ec726589efab07d624f99fde485e77121b948e17f6cb88d0d22f8e99cf755`
- **SHA-512 (CNSA 2.0):** `a244335d9eddc1e4fd2f3f8ddabf360020f650bc8fca2c4e7e0f66018db7fd2691dd63f52e3652653e096d97ad74cd48c10b4587a4d5a9bb68dbae5cecf06449`

```bash
mkdir -p data/naif
curl --fail --location --silent --show-error \
  --output data/naif/de440s.bsp \
  "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"

printf '%s  %s\n' \
  "a244335d9eddc1e4fd2f3f8ddabf360020f650bc8fca2c4e7e0f66018db7fd2691dd63f52e3652653e096d97ad74cd48c10b4587a4d5a9bb68dbae5cecf06449" \
  "data/naif/de440s.bsp" | shasum -a 512 --check
```

---

## Standalone Build & Scientific Verification

```bash
# Enable repository pre-push zero-leak hook
git config core.hooksPath .githooks

# Lint with zero warnings
cargo clippy --workspace --all-targets --locked -- -D warnings

# Run CNSA 2.0 PQC, standalone AI & all 17 scientific ground-truth gates
cargo test --workspace --release --locked

# Launch live 1:1 true-scale universe app
cargo run --release -p brahmand-app
```

---

## Security & Licensing

- **License:** [Apache License 2.0](LICENSE) · See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Security Policy (NSA CNSA 2.0):** See [SECURITY.md](SECURITY.md).
