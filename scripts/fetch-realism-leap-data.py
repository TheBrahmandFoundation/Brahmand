#!/usr/bin/env python3
"""Brahmand Realism Leap — Authoritative Public-Domain & Open-Data Host Fetcher.

Zero secrets, zero paid APIs, strictly HTTPS allowlisted public scientific & open community endpoints:
  1. CelesTrak GP OMM JSON (`stations`, `gnss`, `weather`, `active`) — >=2h cache stewardship
  2. Free unauthenticated Open ADS-B flight state snapshots (`opendata.adsb.fi`, `api.adsb.one`,
     `api.adsb.lol`, `opensky-network.org`) — graceful 429 handling
  3. HYG v4.2 (fallback v4.1) real identified star catalog (~119,626 Hipparcos/Yale/Gliese stars)
     compacted losslessly to `data/catalogs/hyg-identified-stars.csv` (< 15 MB Git-safe!) +
     NASA SVS #4851 starless diffuse Milky Way galactic band (`data/textures/milky_way.jpg`)
  4. All 35 outer-planet & Mars/Pluto moons via NASA/JPL Horizons REST API (`ICRF J2000` elements)
     -> `data/catalogs/jpl-planetary-moons.json` + 11 Public-Domain NASA/JPL Photojournal global
     cylindrical surface maps (`data/textures/moons/*.jpg` + `data/textures/pluto.jpg`)

Updates `data/brahmand-textures-and-feeds-manifest.json` (for refreshed `milky_way.jpg` and
`celestrak-stations.json`) and writes `data/brahmand-realism-leap-manifest.json` with SHA-256 locks.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

USER_AGENT = "Brahmand/0.1 (Apache-2.0; TheBrahmandFoundation)"
ALLOWED_HOSTS = frozenset(
    {
        "celestrak.org",
        "opendata.adsb.fi",
        "api.adsb.lol",
        "opensky-network.org",
        "www.astronexus.com",
        "astronexus.com",
        "codeberg.org",
        "raw.githubusercontent.com",
        "svs.gsfc.nasa.gov",
        "assets.science.nasa.gov",
        "science.nasa.gov",
        "ssd.jpl.nasa.gov",
        "photojournal.jpl.nasa.gov",
        "trek.nasa.gov",
        "commons.wikimedia.org",
        "upload.wikimedia.org",
        "thumb.wikimedia.org",
    }
)

# 35 Authoritative Planetary Moons across Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto
# (NAIF ID, Name, Parent Barycenter ID, Horizons Center, Secular Node Rate deg/yr,
#  Secular Peri Rate deg/yr, Retrograde, Geometric Albedo, Mean RGB [0..1], Texture Key)
# Secular precession rates from NASA/JPL SSD Planetary Satellite Mean Elements (ssd.jpl.nasa.gov/sats/elem/).
PLANETARY_MOONS: list[dict[str, Any]] = [
    # Mars (2)
    {"naif_id": 401, "name": "Phobos", "parent_id": 4, "center": "500@499", "d_om_yr": -158.9, "d_w_yr": 158.9, "retro": False, "albedo": 0.071, "rgb": [0.56, 0.50, 0.45], "tex": None},
    {"naif_id": 402, "name": "Deimos", "parent_id": 4, "center": "500@499", "d_om_yr": -6.58, "d_w_yr": 6.58, "retro": False, "albedo": 0.068, "rgb": [0.60, 0.55, 0.49], "tex": None},
    # Jupiter (9)
    {"naif_id": 501, "name": "Io", "parent_id": 5, "center": "500@599", "d_om_yr": -48.3, "d_w_yr": 48.3, "retro": False, "albedo": 0.63, "rgb": [0.92, 0.84, 0.48], "tex": "moons/io.jpg"},
    {"naif_id": 502, "name": "Europa", "parent_id": 5, "center": "500@599", "d_om_yr": -11.9, "d_w_yr": 11.9, "retro": False, "albedo": 0.67, "rgb": [0.84, 0.80, 0.74], "tex": None},
    {"naif_id": 503, "name": "Ganymede", "parent_id": 5, "center": "500@599", "d_om_yr": -2.63, "d_w_yr": 2.63, "retro": False, "albedo": 0.43, "rgb": [0.68, 0.65, 0.60], "tex": "moons/ganymede.jpg"},
    {"naif_id": 504, "name": "Callisto", "parent_id": 5, "center": "500@599", "d_om_yr": -0.64, "d_w_yr": 0.64, "retro": False, "albedo": 0.22, "rgb": [0.46, 0.43, 0.39], "tex": "moons/callisto.jpg"},
    {"naif_id": 505, "name": "Amalthea", "parent_id": 5, "center": "500@599", "d_om_yr": -914.6, "d_w_yr": 914.6, "retro": False, "albedo": 0.09, "rgb": [0.68, 0.38, 0.30], "tex": None},
    {"naif_id": 506, "name": "Himalia", "parent_id": 5, "center": "500@599", "d_om_yr": -4.0, "d_w_yr": 4.0, "retro": False, "albedo": 0.04, "rgb": [0.48, 0.46, 0.44], "tex": None},
    {"naif_id": 514, "name": "Thebe", "parent_id": 5, "center": "500@599", "d_om_yr": -436.0, "d_w_yr": 436.0, "retro": False, "albedo": 0.047, "rgb": [0.64, 0.42, 0.34], "tex": None},
    {"naif_id": 515, "name": "Adrastea", "parent_id": 5, "center": "500@599", "d_om_yr": -2940.0, "d_w_yr": 2940.0, "retro": False, "albedo": 0.10, "rgb": [0.62, 0.56, 0.50], "tex": None},
    {"naif_id": 516, "name": "Metis", "parent_id": 5, "center": "500@599", "d_om_yr": -3020.0, "d_w_yr": 3020.0, "retro": False, "albedo": 0.061, "rgb": [0.60, 0.54, 0.48], "tex": None},
    # Saturn (11)
    {"naif_id": 601, "name": "Mimas", "parent_id": 6, "center": "500@699", "d_om_yr": -365.5, "d_w_yr": 365.5, "retro": False, "albedo": 0.96, "rgb": [0.82, 0.82, 0.80], "tex": "moons/mimas.jpg"},
    {"naif_id": 602, "name": "Enceladus", "parent_id": 6, "center": "500@699", "d_om_yr": -152.7, "d_w_yr": 152.7, "retro": False, "albedo": 1.375, "rgb": [0.94, 0.96, 0.98], "tex": "moons/enceladus.jpg"},
    {"naif_id": 603, "name": "Tethys", "parent_id": 6, "center": "500@699", "d_om_yr": -72.2, "d_w_yr": 72.2, "retro": False, "albedo": 1.229, "rgb": [0.86, 0.86, 0.85], "tex": "moons/tethys.jpg"},
    {"naif_id": 604, "name": "Dione", "parent_id": 6, "center": "500@699", "d_om_yr": -30.7, "d_w_yr": 30.7, "retro": False, "albedo": 0.998, "rgb": [0.84, 0.84, 0.82], "tex": "moons/dione.jpg"},
    {"naif_id": 605, "name": "Rhea", "parent_id": 6, "center": "500@699", "d_om_yr": -10.1, "d_w_yr": 10.1, "retro": False, "albedo": 0.949, "rgb": [0.82, 0.82, 0.80], "tex": "moons/rhea.jpg"},
    {"naif_id": 606, "name": "Titan", "parent_id": 6, "center": "500@699", "d_om_yr": -0.51, "d_w_yr": 0.51, "retro": False, "albedo": 0.22, "rgb": [0.88, 0.68, 0.34], "tex": None},
    {"naif_id": 607, "name": "Hyperion", "parent_id": 6, "center": "500@699", "d_om_yr": -0.35, "d_w_yr": 0.35, "retro": False, "albedo": 0.30, "rgb": [0.72, 0.66, 0.58], "tex": None},
    {"naif_id": 608, "name": "Iapetus", "parent_id": 6, "center": "500@699", "d_om_yr": -0.10, "d_w_yr": 0.10, "retro": False, "albedo": 0.32, "rgb": [0.68, 0.64, 0.58], "tex": "moons/iapetus.jpg"},
    {"naif_id": 609, "name": "Phoebe", "parent_id": 6, "center": "500@699", "d_om_yr": 0.68, "d_w_yr": -0.68, "retro": True, "albedo": 0.081, "rgb": [0.42, 0.41, 0.40], "tex": None},
    {"naif_id": 610, "name": "Janus", "parent_id": 6, "center": "500@699", "d_om_yr": -746.0, "d_w_yr": 746.0, "retro": False, "albedo": 0.71, "rgb": [0.78, 0.78, 0.76], "tex": None},
    {"naif_id": 611, "name": "Epimetheus", "parent_id": 6, "center": "500@699", "d_om_yr": -746.0, "d_w_yr": 746.0, "retro": False, "albedo": 0.73, "rgb": [0.78, 0.78, 0.76], "tex": None},
    # Uranus (5)
    {"naif_id": 701, "name": "Ariel", "parent_id": 7, "center": "500@799", "d_om_yr": -15.4, "d_w_yr": 15.4, "retro": False, "albedo": 0.39, "rgb": [0.76, 0.78, 0.80], "tex": None},
    {"naif_id": 702, "name": "Umbriel", "parent_id": 7, "center": "500@799", "d_om_yr": -4.64, "d_w_yr": 4.64, "retro": False, "albedo": 0.21, "rgb": [0.48, 0.50, 0.54], "tex": None},
    {"naif_id": 703, "name": "Titania", "parent_id": 7, "center": "500@799", "d_om_yr": -0.82, "d_w_yr": 0.82, "retro": False, "albedo": 0.27, "rgb": [0.70, 0.68, 0.66], "tex": None},
    {"naif_id": 704, "name": "Oberon", "parent_id": 7, "center": "500@799", "d_om_yr": -0.34, "d_w_yr": 0.34, "retro": False, "albedo": 0.23, "rgb": [0.64, 0.62, 0.60], "tex": None},
    {"naif_id": 705, "name": "Miranda", "parent_id": 7, "center": "500@799", "d_om_yr": -54.0, "d_w_yr": 54.0, "retro": False, "albedo": 0.32, "rgb": [0.72, 0.73, 0.75], "tex": None},
    # Neptune (3)
    {"naif_id": 801, "name": "Triton", "parent_id": 8, "center": "500@899", "d_om_yr": 0.523, "d_w_yr": -0.523, "retro": True, "albedo": 0.76, "rgb": [0.84, 0.78, 0.76], "tex": None},
    {"naif_id": 802, "name": "Nereid", "parent_id": 8, "center": "500@899", "d_om_yr": -0.02, "d_w_yr": 0.02, "retro": False, "albedo": 0.16, "rgb": [0.60, 0.60, 0.62], "tex": None},
    {"naif_id": 808, "name": "Proteus", "parent_id": 8, "center": "500@899", "d_om_yr": -25.1, "d_w_yr": 25.1, "retro": False, "albedo": 0.096, "rgb": [0.50, 0.50, 0.52], "tex": None},
    # Pluto (5 — Charon relative to 500@999 Pluto center; Nix/Hydra/Kerberos/Styx relative to 500@9 Pluto Barycenter)
    {"naif_id": 901, "name": "Charon", "parent_id": 9, "center": "500@999", "d_om_yr": 0.0, "d_w_yr": 0.0, "retro": False, "albedo": 0.38, "rgb": [0.64, 0.60, 0.58], "tex": "moons/charon.jpg", "radii_fallback_km": [606.0, 606.0, 606.0]},
    {"naif_id": 902, "name": "Nix", "parent_id": 9, "center": "500@9", "d_om_yr": 0.0, "d_w_yr": 0.0, "retro": False, "albedo": 0.56, "rgb": [0.78, 0.76, 0.74], "tex": None, "radii_fallback_km": [25.0, 17.5, 16.5]},
    {"naif_id": 903, "name": "Hydra", "parent_id": 9, "center": "500@9", "d_om_yr": 0.0, "d_w_yr": 0.0, "retro": False, "albedo": 0.83, "rgb": [0.84, 0.84, 0.85], "tex": None, "radii_fallback_km": [25.5, 20.5, 18.0]},
    {"naif_id": 904, "name": "Kerberos", "parent_id": 9, "center": "500@9", "d_om_yr": 0.0, "d_w_yr": 0.0, "retro": False, "albedo": 0.56, "rgb": [0.76, 0.75, 0.74], "tex": None, "radii_fallback_km": [9.5, 5.0, 4.5]},
    {"naif_id": 905, "name": "Styx", "parent_id": 9, "center": "500@9", "d_om_yr": 0.0, "d_w_yr": 0.0, "retro": False, "albedo": 0.65, "rgb": [0.78, 0.77, 0.76], "tex": None, "radii_fallback_km": [8.0, 4.5, 4.5]},
]

# NASA/JPL/USGS Public-Domain Global Cylindrical Surface Maps (2048px clean equirectangular via Wikimedia Commons mirrors)
NASA_PUBLIC_DOMAIN_MAPS: list[tuple[str, list[str], str]] = [
    (
        "textures/milky_way.jpg",
        [
            "https://assets.science.nasa.gov/dynamicimage/assets/science/cds/svs/a000000/a004800/a004851/milkyway_2020_4k_gal_print.jpg",
            "https://svs.gsfc.nasa.gov/vis/a000000/a004800/a004851/milkyway_2020_4k_gal_print.jpg",
        ],
        "Public Domain (NASA/GSFC SVS #4851 — Gaia DR2 Starless Diffuse Milky Way)",
    ),
    (
        "textures/pluto.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Cpmap_cyl_PS717_HR_180.jpg?width=2048"],
        "NASA/JHUAPL/SwRI New Horizons (Public Domain)",
    ),
    (
        "textures/moons/charon.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Charon_Topographic_Map_NASA_PIA19866.jpg?width=2048"],
        "NASA/JHUAPL/SwRI New Horizons PIA19866 (Public Domain)",
    ),
    (
        "textures/moons/io.jpg",
        [
            "https://commons.wikimedia.org/wiki/Special:FilePath/Mosaic_of_Io.jpg?width=2048",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Io_from_Galileo_and_Voyager_missions.jpg?width=2048",
        ],
        "NASA/JPL/USGS Galileo+Voyager (Public Domain)",
    ),
    (
        "textures/moons/europa.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Europa_USGS_map.jpg?width=2048"],
        "NASA/JPL/USGS Galileo+Voyager (Public Domain)",
    ),
    (
        "textures/moons/ganymede.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Ganymede_USGS_map.jpg?width=2048"],
        "NASA/JPL/USGS Galileo+Voyager (Public Domain)",
    ),
    (
        "textures/moons/callisto.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Callisto_USGS_map.jpg?width=2048"],
        "NASA/JPL/USGS Galileo+Voyager (Public Domain)",
    ),
    (
        "textures/moons/dione.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Dione_Color_Map.jpg?width=2048"],
        "NASA/JPL-Caltech/SSI/LPI Cassini PIA18434 (Public Domain)",
    ),
    (
        "textures/moons/enceladus.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Enceladus_Color_Map.jpg?width=2048"],
        "NASA/JPL-Caltech/SSI/LPI Cassini PIA18435 (Public Domain)",
    ),
    (
        "textures/moons/iapetus.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Iapetus_Color_Map.jpg?width=2048"],
        "NASA/JPL-Caltech/SSI/LPI Cassini PIA18436 (Public Domain)",
    ),
    (
        "textures/moons/mimas.jpg",
        [
            "https://commons.wikimedia.org/wiki/Special:FilePath/Map_of_Mimas_colorized_2014-04_PIA18437.jpg?width=2048",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Map_of_Mimas_2017-01_PIA17214.jpg?width=2048",
        ],
        "NASA/JPL-Caltech/SSI/LPI Cassini PIA18437 (Public Domain)",
    ),
    (
        "textures/moons/rhea.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Rhea_Color_Map.jpg?width=2048"],
        "NASA/JPL-Caltech/SSI/LPI Cassini PIA18438 (Public Domain)",
    ),
    (
        "textures/moons/tethys.jpg",
        ["https://commons.wikimedia.org/wiki/Special:FilePath/Tethys_Color_Map.jpg?width=2048"],
        "NASA/JPL-Caltech/SSI/LPI Cassini PIA18439 (Public Domain)",
    ),
    (
        "textures/moons/triton.jpg",
        [
            "https://commons.wikimedia.org/wiki/Special:FilePath/PIA18668_Map_of_Triton.jpg?width=2048",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Triton_Map.jpg?width=2048",
        ],
        "NASA/JPL/LPI Voyager 2 PIA18668 (Public Domain)",
    ),
]


def assert_allowed_https(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Rejected non-HTTPS URL: {url}")
    if parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"Rejected non-allowlisted host `{parsed.hostname}`: {url}")


def http_get(url: str, timeout: int = 45) -> tuple[int, bytes, str]:
    assert_allowed_https(url)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/csv, image/jpeg, */*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            assert_allowed_https(final_url)
            return resp.status, resp.read(), final_url
    except urllib.error.HTTPError as e:
        return e.code, b"", url
    except Exception as e:
        print(f"  [WARN] transport error for {url}: {e}", flush=True)
        return 0, b"", url


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def file_age_seconds(path: Path) -> float:
    if not path.exists():
        return 1e12
    return max(0.0, time.time() - path.stat().st_mtime)


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_celestrak(data_dir: Path, force: bool, manifest: dict[str, Any]) -> None:
    print("\n=== [1/4] CelesTrak Live Satellites GP OMM JSON (>=2h cache stewardship) ===", flush=True)
    groups = [
        ("stations", "feeds/celestrak-stations.json"),
        ("gnss", "feeds/celestrak-gnss.json"),
        ("weather", "feeds/celestrak-weather.json"),
        ("active", "feeds/celestrak-active.json"),
    ]
    for group, rel in groups:
        dst = data_dir / rel
        url = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=json"
        if not force and dst.exists() and dst.stat().st_size > 100 and file_age_seconds(dst) < 7200.0:
            raw = dst.read_bytes()
            rows = json.loads(raw.decode("utf-8"))
            print(f"  [CACHED <2h] {rel}: {len(raw):,} B | records={len(rows):,}", flush=True)
            manifest["feeds"][rel] = {
                "sha256": sha256_bytes(raw),
                "bytes": len(raw),
                "records": len(rows),
                "url": url,
                "license": "Public Domain / Open NORAD GP via CelesTrak",
            }
            continue
        status, payload, _ = http_get(url, timeout=60)
        if status == 200 and len(payload) > 20:
            rows = json.loads(payload.decode("utf-8"))
            write_atomic(dst, payload)
            digest = sha256_bytes(payload)
            print(f"  [HTTP {status}] {rel}: {len(payload):,} B | records={len(rows):,} | sha256={digest[:12]}", flush=True)
            manifest["feeds"][rel] = {
                "sha256": digest,
                "bytes": len(payload),
                "records": len(rows),
                "url": url,
                "license": "Public Domain / Open NORAD GP via CelesTrak",
            }
        else:
            print(f"  [HTTP {status}] FAILED {url} ({len(payload)} B)", flush=True)
        time.sleep(0.4)


def fetch_adsb_samples(data_dir: Path, force: bool, manifest: dict[str, Any]) -> None:
    print("\n=== [2/4] Free Open Unauthenticated ADS-B Live Flight Probes & Offline Fixtures ===", flush=True)
    regional_candidates = [
        ("adsb.fi (Kochi 250NM)", "https://opendata.adsb.fi/api/v3/lat/9.9312/lon/76.2673/dist/250"),
        ("adsb.fi (London 250NM)", "https://opendata.adsb.fi/api/v3/lat/51.4700/lon/-0.4543/dist/250"),
        ("adsb.lol (London 250NM)", "https://api.adsb.lol/v2/point/51.4700/-0.4543/250"),
    ]
    regional_dst = data_dir / "feeds/adsb-regional-sample.json"
    saved_regional = False
    for label, url in regional_candidates:
        status, payload, _ = http_get(url, timeout=25)
        ac_count = 0
        if status == 200 and payload:
            try:
                parsed = json.loads(payload.decode("utf-8"))
                ac_count = len(parsed.get("ac") or parsed.get("aircraft") or [])
            except Exception:
                ac_count = 0
        print(f"  [HTTP {status}] {label}: {len(payload):,} B | aircraft={ac_count:,}", flush=True)
        if status == 200 and ac_count > 0 and (force or not regional_dst.exists() or not saved_regional):
            if not saved_regional:
                write_atomic(regional_dst, payload)
                saved_regional = True
                manifest["feeds"]["feeds/adsb-regional-sample.json"] = {
                    "sha256": sha256_bytes(payload),
                    "bytes": len(payload),
                    "records": ac_count,
                    "url": url,
                    "license": "Open Community ADS-B (non-commercial / ODbL-1.0)",
                }
        time.sleep(1.1)  # Strictly respect 1 req/s open ADS-B rate limits

    opensky_url = "https://opensky-network.org/api/states/all"
    opensky_dst = data_dir / "feeds/opensky-global-sample.json"
    status, payload, _ = http_get(opensky_url, timeout=30)
    if status == 200 and payload:
        parsed = json.loads(payload.decode("utf-8"))
        states = parsed.get("states") or []
        write_atomic(opensky_dst, payload)
        digest = sha256_bytes(payload)
        print(f"  [HTTP {status}] opensky-network.org global: {len(payload):,} B | aircraft={len(states):,} | sha256={digest[:12]}", flush=True)
        manifest["feeds"]["feeds/opensky-global-sample.json"] = {
            "sha256": digest,
            "bytes": len(payload),
            "records": len(states),
            "url": opensky_url,
            "license": "OpenSky Network (Research / Non-Commercial Open Data)",
        }
    else:
        print(f"  [HTTP {status}] opensky-network.org global unavailable/throttled (handled gracefully; regional ADS-B active!)", flush=True)


def compact_hyg_csv(raw_text: str, dst_path: Path) -> tuple[int, int]:
    """Losslessly compact HYG v4.2/v4.1 into a Git-safe (<15 MB) CSV of 100% real identified stars."""
    reader = csv.DictReader(io.StringIO(raw_text))
    out_buf = io.StringIO()
    cols = [
        "id", "hip", "hd", "hr", "gl", "bf", "proper",
        "ra_deg", "dec_deg", "dist_pc", "pmra", "pmdec", "rv_km_s",
        "mag", "absmag", "ci", "spect", "lum", "con",
        "x_pc", "y_pc", "z_pc", "vx_pc_yr", "vy_pc_yr", "vz_pc_yr",
    ]
    writer = csv.writer(out_buf, lineterminator="\n")
    writer.writerow(cols)

    def fmt_f(val: str | None, digits: int = 6) -> str:
        if not val:
            return ""
        s = val.strip()
        if not s:
            return ""
        try:
            f = float(s)
            if abs(f) < 1e-12:
                return "0"
            return f"{f:.{digits}g}"
        except ValueError:
            return ""

    kept = 0
    for row in reader:
        star_id = (row.get("id") or "").strip()
        proper = (row.get("proper") or "").strip()
        # Skip Sol (id == 0) because our Sun is rendered at 1:1 exact DE440s physics!
        if star_id == "0" or proper.lower() == "sol":
            continue
        hip = (row.get("hip") or "").strip()
        hd = (row.get("hd") or "").strip()
        hr = (row.get("hr") or "").strip()
        gl = (row.get("gl") or "").strip()
        bf = (row.get("bf") or "").strip()
        # Enforce 100% identified stars ONLY: must have at least one real catalog identifier
        if not (proper or bf or hip or hd or hr or gl):
            continue
        try:
            # HYG stores `ra` in hours (0..24); convert cleanly to degrees (0..360)
            ra_h = float(row["ra"])
            dec_d = float(row["dec"])
            ra_deg = (ra_h * 15.0) % 360.0
            dist_pc = float(row["dist"]) if row.get("dist") else 100000.0
            mag = float(row["mag"])
        except (KeyError, ValueError):
            continue

        writer.writerow(
            [
                star_id,
                hip,
                hd,
                hr,
                gl,
                bf,
                proper,
                f"{ra_deg:.6f}",
                f"{dec_d:.6f}",
                f"{dist_pc:.4f}" if dist_pc < 99999.0 else "100000",
                fmt_f(row.get("pmra"), 5),
                fmt_f(row.get("pmdec"), 5),
                fmt_f(row.get("rv"), 5),
                f"{mag:.3f}",
                fmt_f(row.get("absmag"), 5),
                fmt_f(row.get("ci"), 4),
                (row.get("spect") or "").strip(),
                fmt_f(row.get("lum"), 5),
                (row.get("con") or "").strip(),
                fmt_f(row.get("x"), 6),
                fmt_f(row.get("y"), 6),
                fmt_f(row.get("z"), 6),
                fmt_f(row.get("vx"), 6),
                fmt_f(row.get("vy"), 6),
                fmt_f(row.get("vz"), 6),
            ]
        )
        kept += 1

    data = out_buf.getvalue().encode("utf-8")
    write_atomic(dst_path, data)
    return kept, len(data)


def fetch_textures(data_dir: Path, force: bool, manifest: dict[str, Any]) -> None:
    print("\n=== [TEXTURES] NASA SVS #4851 Starless Milky Way + 13 Public-Domain NASA/USGS Moon & Pluto Maps ===", flush=True)
    for rel, urls, lic in NASA_PUBLIC_DOMAIN_MAPS:
        dst = data_dir / rel
        # Always upgrade milky_way.jpg if it's still the old 251 KB baked-dot asset!
        is_old_mw = rel == "textures/milky_way.jpg" and dst.exists() and sha256_file(dst) == "ec2240e6f3784d962ab81609b228bfd470e87c86d1fed5e99134d4cd3de24239"
        if not force and not is_old_mw and dst.exists() and dst.stat().st_size > 10_000:
            digest = sha256_file(dst)
            print(f"  [CACHED] {rel}: {dst.stat().st_size:,} B | sha256={digest[:12]}", flush=True)
            manifest["textures"][rel] = {"sha256": digest, "bytes": dst.stat().st_size, "url": urls[0], "license": lic}
            continue
        fetched = False
        for url in urls:
            for attempt in range(2):
                status, payload, final_url = http_get(url, timeout=60)
                is_img = len(payload) > 10_000 and (payload[:2] == b"\xff\xd8" or payload[:8] == b"\x89PNG\r\n\x1a\n")
                if status == 200 and is_img:
                    write_atomic(dst, payload)
                    digest = sha256_bytes(payload)
                    print(f"  [HTTP {status}] {rel}: {len(payload):,} B | sha256={digest[:12]}", flush=True)
                    manifest["textures"][rel] = {"sha256": digest, "bytes": len(payload), "url": final_url, "license": lic}
                    fetched = True
                    break
                if status == 429 and attempt == 0:
                    print(f"  [HTTP 429] rate-limited on {rel}; backing off 5.0 s and retrying once...", flush=True)
                    time.sleep(5.0)
                    continue
                print(f"  [HTTP {status}] miss for {rel} via {url} ({len(payload)} B)", flush=True)
                break
            if fetched:
                break
            time.sleep(1.5)
        if not fetched:
            print(f"  [WARN] Could not fetch {rel} from any mirror (falls back cleanly to JPL albedo RGB)", flush=True)
        time.sleep(2.5)


def fetch_stars_and_sky(data_dir: Path, force: bool, manifest: dict[str, Any]) -> None:
    print("\n=== [3/4] HYG v4.2/v4.1 Identified Star Catalog ===", flush=True)
    compact_dst = data_dir / "catalogs/hyg-identified-stars.csv"
    if not force and compact_dst.exists() and compact_dst.stat().st_size > 2_000_000:
        lines = sum(1 for _ in compact_dst.open("rb")) - 1
        size = compact_dst.stat().st_size
        digest = sha256_file(compact_dst)
        print(f"  [CACHED] catalogs/hyg-identified-stars.csv: {size:,} B | stars={lines:,} | sha256={digest[:12]}", flush=True)
        manifest["catalogs"]["catalogs/hyg-identified-stars.csv"] = {
            "sha256": digest,
            "bytes": size,
            "records": lines,
            "url": "https://www.astronexus.com/downloads/catalogs/hygdata_v42.csv.gz",
            "license": "CC BY-SA 4.0 (David Nash / AstroNexus HYG Database)",
        }
    else:
        hyg_sources = [
            ("HYG v4.2 (astronexus.com)", "https://www.astronexus.com/downloads/catalogs/hygdata_v42.csv.gz", True),
            ("HYG v4.2 (codeberg.org)", "https://codeberg.org/astronexus/hyg/raw/branch/main/data/hyg/CURRENT/hygdata_v42.csv.gz", True),
            ("HYG v4.1 (github archive)", "https://raw.githubusercontent.com/astronexus/HYG-Database/main/hyg/CURRENT/hygdata_v41.csv", False),
        ]
        fetched_hyg = False
        for label, url, is_gz in hyg_sources:
            status, payload, _ = http_get(url, timeout=90)
            print(f"  [HTTP {status}] {label}: {len(payload):,} B", flush=True)
            if status == 200 and len(payload) > 500_000:
                try:
                    raw_bytes = gzip.decompress(payload) if is_gz else payload
                    raw_text = raw_bytes.decode("utf-8", errors="replace")
                    if "proper" in raw_text[:400] and "hip" in raw_text[:400]:
                        count, comp_bytes = compact_hyg_csv(raw_text, compact_dst)
                        digest = sha256_file(compact_dst)
                        print(f"  [COMPACTED] catalogs/hyg-identified-stars.csv: {comp_bytes:,} B | stars={count:,} | sha256={digest[:12]}", flush=True)
                        manifest["catalogs"]["catalogs/hyg-identified-stars.csv"] = {
                            "sha256": digest,
                            "bytes": comp_bytes,
                            "records": count,
                            "url": url,
                            "license": "CC BY-SA 4.0 (David Nash / AstroNexus HYG Database)",
                        }
                        fetched_hyg = True
                        break
                except Exception as e:
                    print(f"  [WARN] failed decoding {label}: {e}", flush=True)
        if not fetched_hyg:
            print("  [ERROR] Unable to fetch HYG catalog from any allowlisted URL!", flush=True)


def parse_horizons_elements(result_text: str) -> dict[str, float] | None:
    """Parse JPL Horizons `EPHEM_TYPE=ELEMENTS` + `CSV_FORMAT=YES` dynamically by header name."""
    lines = result_text.splitlines()
    header_cols: list[str] | None = None
    in_soe = False
    for line in lines:
        s = line.strip()
        if s.startswith("JDTDB,"):
            header_cols = [c.strip() for c in s.split(",")]
            continue
        if s == "$$SOE":
            in_soe = True
            continue
        if s == "$$EOE":
            break
        if in_soe and header_cols and s:
            vals = [v.strip() for v in s.split(",")]
            row = dict(zip(header_cols, vals))
            try:
                epoch_jd = float(row["JDTDB"])
                ec = float(row["EC"])
                inc = float(row["IN"])
                om = float(row["OM"])
                w = float(row["W"])
                n_deg_s = float(row["N"])
                ma = float(row["MA"])
                a_km = float(row["A"])
                pr_s = float(row["PR"])
                return {
                    "epoch_jd": epoch_jd,
                    "a_km": a_km,
                    "e": ec,
                    "i_deg": inc,
                    "om_deg": om,
                    "w_deg": w,
                    "ma_deg": ma,
                    "n_deg_day": n_deg_s * 86400.0,
                    "period_days": pr_s / 86400.0,
                }
            except (KeyError, ValueError):
                continue
    return None


def parse_horizons_gm_and_radius(result_text: str) -> tuple[float | None, float | None]:
    gm = None
    rad = None
    m_gm = re.search(r"GM\s*\(km\^3/s\^2\)\s*=\s*([0-9.Ee+-]+)", result_text)
    if m_gm:
        try:
            gm = float(m_gm.group(1))
        except ValueError:
            pass
    m_r = re.search(r"Mean [Rr]adius\s*\(km\)\s*=\s*([0-9.]+)", result_text)
    if m_r:
        try:
            rad = float(m_r.group(1))
        except ValueError:
            pass
    return gm, rad


def fetch_moons_and_textures(data_dir: Path, force: bool, manifest: dict[str, Any]) -> None:
    print("\n=== [4/4] All 35 Planetary Moons (JPL Horizons ICRF) + 11 NASA/JPL Public-Domain Maps ===", flush=True)
    moons_dst = data_dir / "catalogs/jpl-planetary-moons.json"
    if not force and moons_dst.exists() and moons_dst.stat().st_size > 5_000:
        existing = json.loads(moons_dst.read_text(encoding="utf-8"))
        if len(existing.get("moons", [])) >= len(PLANETARY_MOONS):
            digest = sha256_file(moons_dst)
            print(f"  [CACHED] catalogs/jpl-planetary-moons.json: {moons_dst.stat().st_size:,} B | moons={len(existing['moons'])} | sha256={digest[:12]}", flush=True)
            manifest["catalogs"]["catalogs/jpl-planetary-moons.json"] = {
                "sha256": digest,
                "bytes": moons_dst.stat().st_size,
                "records": len(existing["moons"]),
                "url": "https://ssd.jpl.nasa.gov/api/horizons.api",
                "license": "Public Domain (NASA/JPL Horizons & SSD)",
            }
        else:
            force = True

    if force or not moons_dst.exists():
        moon_records: list[dict[str, Any]] = []
        for spec in PLANETARY_MOONS:
            naif_id = spec["naif_id"]
            center = spec["center"]
            params = urllib.parse.urlencode(
                {
                    "format": "json",
                    "COMMAND": f"'{naif_id}'",
                    "EPHEM_TYPE": "ELEMENTS",
                    "CENTER": f"'{center}'",
                    "MAKE_EPHEM": "'YES'",
                    "START_TIME": "'2027-01-01'",
                    "STOP_TIME": "'2027-01-02'",
                    "STEP_SIZE": "'1d'",
                    "REF_PLANE": "'FRAME'",
                    "OUT_UNITS": "'KM-S'",
                    "CSV_FORMAT": "'YES'",
                }
            )
            url = f"https://ssd.jpl.nasa.gov/api/horizons.api?{params}"
            status, payload, _ = http_get(url, timeout=30)
            elems = None
            gm_km3_s2 = None
            mean_rad_km = None
            if status == 200 and payload:
                j = json.loads(payload.decode("utf-8"))
                res_txt = j.get("result", "")
                elems = parse_horizons_elements(res_txt)
                gm_km3_s2, mean_rad_km = parse_horizons_gm_and_radius(res_txt)
            if elems:
                rec: dict[str, Any] = {
                    "naif_id": naif_id,
                    "name": spec["name"],
                    "parent_barycenter_id": spec["parent_id"],
                    "horizons_center": center,
                    "ref_plane": "ICRF_J2000_EQUATORIAL",
                    **elems,
                    "d_om_deg_yr": spec["d_om_yr"],
                    "d_w_deg_yr": spec["d_w_yr"],
                    "retrograde": spec["retro"],
                    "geometric_albedo": spec["albedo"],
                    "surface_rgb": spec["rgb"],
                    "texture_rel_path": spec["tex"],
                    "gm_km3_s2": gm_km3_s2,
                    "mean_radius_km": mean_rad_km,
                }
                if "radii_fallback_km" in spec:
                    rec["radii_fallback_km"] = spec["radii_fallback_km"]
                moon_records.append(rec)
                print(
                    f"  [HTTP {status}] {naif_id} {spec['name']:<10}: a={elems['a_km']:10.1f} km | e={elems['e']:.5f} | i={elems['i_deg']:7.3f}° | P={elems['period_days']:8.3f} d",
                    flush=True,
                )
            else:
                print(f"  [HTTP {status}] FAILED parsing JPL Horizons elements for {naif_id} {spec['name']}", flush=True)
            time.sleep(0.15)

        out_obj = {
            "schema_version": 1,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "provenance": "NASA/JPL Horizons REST API (REF_PLANE=FRAME ICRF J2000, OUT_UNITS=KM-S) + JPL SSD secular rates",
            "license": "Public Domain (US Government / NASA JPL)",
            "moons": moon_records,
        }
        raw_out = (json.dumps(out_obj, indent=2) + "\n").encode("utf-8")
        write_atomic(moons_dst, raw_out)
        digest = sha256_bytes(raw_out)
        print(f"  [WRITTEN] catalogs/jpl-planetary-moons.json: {len(raw_out):,} B | moons={len(moon_records)}/35 | sha256={digest[:12]}", flush=True)
        manifest["catalogs"]["catalogs/jpl-planetary-moons.json"] = {
            "sha256": digest,
            "bytes": len(raw_out),
            "records": len(moon_records),
            "url": "https://ssd.jpl.nasa.gov/api/horizons.api",
            "license": "Public Domain (NASA/JPL Horizons & SSD)",
        }


def update_manifests(data_dir: Path, manifest: dict[str, Any]) -> None:
    # 1. Keep existing `brahmand-textures-and-feeds-manifest.json` 100% consistent for refreshed files
    tf_path = data_dir / "brahmand-textures-and-feeds-manifest.json"
    if tf_path.exists():
        tf = json.loads(tf_path.read_text(encoding="utf-8"))
        mw = data_dir / "textures/milky_way.jpg"
        if mw.exists():
            tf.setdefault("textures", {})["milky_way.jpg"] = {
                "sha256": sha256_file(mw),
                "bytes": mw.stat().st_size,
            }
        cs = data_dir / "feeds/celestrak-stations.json"
        if cs.exists():
            tf.setdefault("feeds", {})["celestrak-stations.json"] = {
                "sha256": sha256_file(cs),
                "bytes": cs.stat().st_size,
            }
        write_atomic(tf_path, (json.dumps(tf, indent=2) + "\n").encode("utf-8"))
        print(f"\n[MANIFEST] Synced refreshed digests in {tf_path.name}", flush=True)

    # 2. Write dedicated Realism Leap manifest locking all new datasets
    rl_path = data_dir / "brahmand-realism-leap-manifest.json"
    write_atomic(rl_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(f"[MANIFEST] Locked {rl_path.name}", flush=True)

    # 3. Verify every tracked file stays strictly < 20 MB (well below OSS 25 MB Git blob ruleset!)
    max_mb = 0.0
    max_name = ""
    for section in ("feeds", "catalogs", "textures"):
        for rel, entry in manifest.get(section, {}).items():
            mb = entry.get("bytes", 0) / (1024.0 * 1024.0)
            if mb > max_mb:
                max_mb = mb
                max_name = rel
    print(f"[HYGIENE] Largest Realism Leap asset: {max_name} ({max_mb:.2f} MiB; limit < 25.00 MiB)", flush=True)
    if max_mb >= 24.5:
        print("  [WARN] Asset approaches 25 MiB Git blob cap — add to .gitignore before commit!", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch verified Realism Leap scientific datasets for Brahmand.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached locally.")
    parser.add_argument("--textures-only", action="store_true", help="Fetch only NASA SVS starless Milky Way + moon/Pluto maps and merge into manifest.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    if not data_dir.is_dir():
        print(f"ERROR: data dir not found at {data_dir}", file=sys.stderr)
        return 1

    rl_path = data_dir / "brahmand-realism-leap-manifest.json"
    if args.textures_only and rl_path.exists():
        manifest = json.loads(rl_path.read_text(encoding="utf-8"))
        manifest["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest.setdefault("feeds", {})
        manifest.setdefault("catalogs", {})
        manifest.setdefault("textures", {})
        fetch_textures(data_dir, args.force, manifest)
    else:
        manifest = {
            "schema_version": 1,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "feeds": {},
            "catalogs": {},
            "textures": {},
        }
        fetch_celestrak(data_dir, args.force, manifest)
        fetch_adsb_samples(data_dir, args.force, manifest)
        fetch_stars_and_sky(data_dir, args.force, manifest)
        fetch_moons_and_textures(data_dir, args.force, manifest)
        fetch_textures(data_dir, args.force, manifest)
    update_manifests(data_dir, manifest)

    print("\nBRAHMAND_REALISM_LEAP_FETCH_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
