#!/usr/bin/env python3
"""
forest3d Offline Asset Baker (tools/bake_assets.py)
===================================================
Converts EcoViz ModelSpecies (.serialized + textures) plus synthesized standing
snags, lying deadwood logs, and starter 2 m understory PFTs into a compact,
zstd-compressed binary asset pack (trees.pak) matching include/forest3d/PakFormat.h.

Asset categories emitted:
  0. AssetCategory.Tree         : Living trees >= 4.0 m (closed & -o open canopy)
  1. AssetCategory.Sapling      : Living saplings < 4.0 m (from Species.json)
  2. AssetCategory.DeadStanding : Standing snags (conifer & broadleaf, decay classes 1..5)
  3. AssetCategory.DeadLying    : Fallen / lying logs (+X axis, decay 1..5 + windthrow root plate)
  4. AssetCategory.Understory   : 2 m understory PFTs x size states (grass, sedge, forb,
                                  fern, dwarf_shrub, shrub)

4-tier LODs per prototype:
  - LOD 0 (0 - 40 m)    : QEM-decimated wood + stratified intact foliage cards (16 B verts)
  - LOD 1 (40 - 150 m)  : Simplified trunk/limbs + LAI-scaled foliage clusters
  - LOD 2 (150 - 450 m) : Trunk core + volumetric 3D crown slices
  - LOD 3 (450 m+)      : 8x8 hemisphere octahedral impostor atlas
                          (BC7 sRGB Albedo+Alpha + BC7 linear Normal+Depth)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

try:
    import compression.zstd as _zstd_mod

    def zstd_compress(data: bytes, level: int = 6) -> bytes:
        return _zstd_mod.compress(data, level=level)

    def zstd_decompress(data: bytes) -> bytes:
        return _zstd_mod.decompress(data)

except ImportError:
    import zstandard as _zstd_pkg  # type: ignore

    def zstd_compress(data: bytes, level: int = 6) -> bytes:
        return _zstd_pkg.ZstdCompressor(level=level).compress(data)

    def zstd_decompress(data: bytes) -> bytes:
        return _zstd_pkg.ZstdDecompressor().decompress(data)


# =============================================================================
# 1. Binary Format Constants & Exact Structs (Mirror of include/forest3d/PakFormat.h)
# =============================================================================

PAK_MAGIC = 0x50443346  # "F3DP"
PAK_VERSION_MAJOR = 1
PAK_VERSION_MINOR = 0
PAK_MAX_LODS = 4
PAK_MAX_PFT_SIZE_STATES = 8
PAK_INVALID_INDEX_U32 = 0xFFFFFFFF
PAK_INVALID_INDEX_U16 = 0xFFFF

# Header flags
PAK_FLAG_ZSTD_BLOBS = 1 << 0
PAK_FLAG_HAS_DEADWOOD = 1 << 1
PAK_FLAG_HAS_UNDERSTORY = 1 << 2
PAK_FLAG_HAS_SAPLINGS = 1 << 3
PAK_FLAG_BC7_TEXTURES = 1 << 4

# Enums
CAT_TREE = 0
CAT_SAPLING = 1
CAT_DEAD_STANDING = 2
CAT_DEAD_LYING = 3
CAT_UNDERSTORY = 4

ROLE_WOOD_TRUNK = 0
ROLE_WOOD_BRANCH = 1
ROLE_FOLIAGE = 2
ROLE_DEAD_FOLIAGE = 3
ROLE_UNDERSTORY_FOLIAGE = 4
ROLE_UNDERSTORY_WOOD = 5
ROLE_CROWN_SLICE = 6
ROLE_ROOT_PLATE = 7

GF_GRASS = 0
GF_SEDGE = 1
GF_FORB = 2
GF_FERN = 3
GF_DWARF_SHRUB = 4
GF_SHRUB = 5
GF_MOSS = 6
GF_LITTER = 7

TEX_RGBA8_UNORM = 0
TEX_RGBA8_SRGB = 1
TEX_BC7_UNORM = 2
TEX_BC7_SRGB = 3

USAGE_BARK = 0
USAGE_FOLIAGE = 1
USAGE_IMPOSTOR_ALBEDO = 2
USAGE_IMPOSTOR_NORMAL = 3
USAGE_UNDERSTORY = 4

TEX_FLAG_WRAP_REPEAT = 1 << 0
CODEC_NONE = 0
CODEC_ZSTD = 1
IDX_UINT16 = 0
IDX_UINT32 = 1

PROTO_OPEN_CANOPY = 1 << 0
PROTO_CONIFER = 1 << 1
PROTO_BROADLEAF = 1 << 2
PROTO_DECIDUOUS = 1 << 3
PROTO_BROKEN_TOP = 1 << 4
PROTO_ROOT_PLATE = 1 << 5
PROTO_PROCEDURAL = 1 << 6
PROTO_HAS_IMPOSTOR = 1 << 7
PROTO_SHALLOW_CULL = 1 << 8
PROTO_CONFORM_TERRAIN = 1 << 9

MAT_DOUBLE_SIDED = 1 << 0
MAT_ALPHA_TEST = 1 << 1
MAT_IS_WOOD = 1 << 2
MAT_IS_FOLIAGE = 1 << 3
MAT_IS_UNDERSTORY = 1 << 4
MAT_TINTABLE = 1 << 5

IMPOSTOR_HEMI_OCTAHEDRAL = 1 << 0

# Exact struct layouts matching PakFormat.h static_asserts
S_HEADER = struct.Struct("<IHHII8I10Q")
S_SPECIES = struct.Struct("<8s32s8H3B5s")
S_PFT = struct.Struct("<HBB16s32s8H8fff4B4I")
S_MATERIAL = struct.Struct("<II4ffff3I")
S_LOD_RANGE = struct.Struct("<4I")
S_IMPOSTOR = struct.Struct("<IIHH3ffff3I")
S_PROTOTYPE = struct.Struct("<48s8s4H4B14f16I2I2H6f3I5I")
S_SUBMESH = struct.Struct("<6I4fBBHI")
S_TEXTURE = struct.Struct("<IHHBBBBI16s")
S_BLOB = struct.Struct("<QIIBBBB I")
S_VERTEX = struct.Struct("<5H3b3B")

assert S_HEADER.size == 128, S_HEADER.size
assert S_SPECIES.size == 64, S_SPECIES.size
assert S_PFT.size == 128, S_PFT.size
assert S_MATERIAL.size == 48, S_MATERIAL.size
assert S_LOD_RANGE.size == 16, S_LOD_RANGE.size
assert S_IMPOSTOR.size == 48, S_IMPOSTOR.size
assert S_PROTOTYPE.size == 256, S_PROTOTYPE.size
assert S_SUBMESH.size == 48, S_SUBMESH.size
assert S_TEXTURE.size == 32, S_TEXTURE.size
assert S_BLOB.size == 24, S_BLOB.size
assert S_VERTEX.size == 16, S_VERTEX.size

# Canonical species catalog (matches iLand 4-letter species codes)
SPECIES_CATALOG = {
    "AbiesAlba":          ("abal", PROTO_CONIFER,                       (70, 95, 55)),
    "AcerPseudoplatanus": ("acps", PROTO_BROADLEAF | PROTO_DECIDUOUS,   (215, 145, 35)),
    "BetulaPendula":      ("bepe", PROTO_BROADLEAF | PROTO_DECIDUOUS,   (230, 195, 45)),
    "FagusSylvatica":     ("fasy", PROTO_BROADLEAF | PROTO_DECIDUOUS,   (195, 105, 35)),
    "LarixDecidua":       ("lade", PROTO_CONIFER   | PROTO_DECIDUOUS,   (225, 175, 40)),
    "PiceaAbies":         ("piab", PROTO_CONIFER,                       (65, 90, 50)),
    "PinusCembra":        ("pice", PROTO_CONIFER,                       (70, 95, 55)),
    "PinusMugo":          ("pimu", PROTO_CONIFER,                       (65, 90, 50)),
    "PinusSylvestris":    ("pisy", PROTO_CONIFER,                       (75, 100, 55)),
    "QuercusPetrae":      ("qupe", PROTO_BROADLEAF | PROTO_DECIDUOUS,   (165, 100, 40)),
    "SorbusAucuparia":    ("soau", PROTO_BROADLEAF | PROTO_DECIDUOUS,   (205, 65, 40)),
}


def fixed_bytes(s: str, n: int) -> bytes:
    b = s.encode("ascii", errors="replace")[: n - 1]
    return b + b"\x00" * (n - len(b))


def fnv1a64(data: bytes, seed: int = 14695981039346656037) -> int:
    h = seed
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


# =============================================================================
# 2. Native C++ Baker Bridge (tools/_bake_native.so)
# =============================================================================

class BakerSubmeshInput(ctypes.Structure):
    _fields_ = [
        ("verts", ctypes.c_void_p),
        ("norms", ctypes.c_void_p),
        ("uvs", ctypes.c_void_p),
        ("ao", ctypes.c_void_p),
        ("tris", ctypes.c_void_p),
        ("nVerts", ctypes.c_uint32),
        ("nTris", ctypes.c_uint32),
        ("glTex", ctypes.c_uint32),
        ("baseColor", ctypes.c_float * 4),
        ("alphaCutoff", ctypes.c_float),
        ("isFoliage", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 3),
    ]


def load_native_lib() -> ctypes.CDLL:
    tools_dir = Path(__file__).resolve().parent
    repo_root = tools_dir.parent
    src = tools_dir / "bake_native.cpp"
    hdr = repo_root / "include" / "forest3d" / "PakFormat.h"
    so = tools_dir / "_bake_native.so"

    need_build = (
        not so.exists()
        or so.stat().st_mtime < src.stat().st_mtime
        or so.stat().st_mtime < hdr.stat().st_mtime
    )
    if need_build:
        cmd = [
            "g++", "-O3", "-std=c++17", "-Wall", "-Wextra",
            "-shared", "-fPIC", str(src),
            f"-I{repo_root / 'include'}",
            "-lEGL", "-lOpenGL",
            "-o", str(so),
        ]
        print("[bake] Compiling native helper:", " ".join(cmd))
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so))

    c_vp = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_u8 = ctypes.c_uint8
    c_f32 = ctypes.c_float
    c_u32p = ctypes.POINTER(c_u32)
    c_u8p = ctypes.POINTER(c_u8)

    lib.f3d_decimate_wood_qem.argtypes = [
        c_vp, c_vp, c_vp, c_u32, c_vp, c_u32, c_u32,
        c_vp, c_vp, c_vp, c_vp, c_u32p, c_u32p,
    ]
    lib.f3d_decimate_wood_qem.restype = ctypes.c_int

    lib.f3d_decimate_foliage_cards.argtypes = [
        c_vp, c_vp, c_vp, c_u32, c_vp, c_u32, c_u32, c_f32,
        c_vp, c_vp, c_vp, c_vp, c_u32p, c_u32p,
    ]
    lib.f3d_decimate_foliage_cards.restype = ctypes.c_int

    lib.f3d_scale_foliage_cards.argtypes = [
        c_vp, c_vp, c_u32, c_u32, c_f32, c_f32, c_vp,
    ]
    lib.f3d_scale_foliage_cards.restype = ctypes.c_int

    lib.f3d_generate_lod2_crown_slices.argtypes = [
        c_vp, c_u32, c_u32,
        c_vp, c_vp, c_vp, c_vp, c_u32p, c_u32p,
    ]
    lib.f3d_generate_lod2_crown_slices.restype = ctypes.c_int

    lib.f3d_compute_ao_wind.argtypes = [
        c_vp, c_u32, c_vp, c_vp, c_u8, c_u8, c_vp, c_vp,
    ]
    lib.f3d_compute_ao_wind.restype = None

    lib.f3d_gpu_init.argtypes = []
    lib.f3d_gpu_init.restype = ctypes.c_int
    lib.f3d_gpu_shutdown.argtypes = []
    lib.f3d_gpu_shutdown.restype = None

    lib.f3d_gpu_upload_rgba_tex.argtypes = [c_vp, ctypes.c_int, ctypes.c_int, c_u8, c_u8, c_u8, c_f32]
    lib.f3d_gpu_upload_rgba_tex.restype = c_u32
    lib.f3d_gpu_delete_tex.argtypes = [c_u32]
    lib.f3d_gpu_delete_tex.restype = None

    lib.f3d_gpu_bake_impostor.argtypes = [
        ctypes.POINTER(BakerSubmeshInput), ctypes.c_int,
        ctypes.POINTER(c_f32), c_f32,
        ctypes.c_int, ctypes.c_int,
        c_vp, c_vp,
    ]
    lib.f3d_gpu_bake_impostor.restype = ctypes.c_int

    lib.f3d_gpu_bake_crown_slices.argtypes = [
        ctypes.POINTER(BakerSubmeshInput), ctypes.c_int,
        ctypes.POINTER(c_f32), ctypes.POINTER(c_f32),
        c_vp,
    ]
    lib.f3d_gpu_bake_crown_slices.restype = ctypes.c_int

    lib.f3d_gpu_render_preview.argtypes = [
        ctypes.POINTER(BakerSubmeshInput), ctypes.c_int,
        ctypes.POINTER(c_f32), c_f32,
        c_f32, c_f32,
        ctypes.c_int, ctypes.c_int, c_vp,
    ]
    lib.f3d_gpu_render_preview.restype = ctypes.c_int

    lib.f3d_gpu_compress_bc7_mipchain.argtypes = [
        c_vp, ctypes.c_int, ctypes.c_int,
        c_u8, c_u8, c_f32, c_u8,
        c_vp, c_u32, c_u8p, c_u32p,
    ]
    lib.f3d_gpu_compress_bc7_mipchain.restype = ctypes.c_int
    return lib


# =============================================================================
# 3. Mitsuba .serialized Parser
# =============================================================================

def read_serialized(filepath: str) -> Dict[str, np.ndarray]:
    with open(filepath, "rb") as f:
        header = f.read(4)
        if len(header) < 4:
            raise ValueError(f"File too short: {filepath}")
        magic, _version = struct.unpack("<HH", header)
        if magic != 0x041C:
            raise ValueError(f"Invalid magic {hex(magic)} in {filepath}")
        decomp = zlib.decompress(f.read())

    flags = struct.unpack_from("<I", decomp, 0)[0]
    null_idx = decomp.find(b"\x00", 4)
    offset = null_idx + 1
    num_verts, num_tris = struct.unpack_from("<QQ", decomp, offset)
    offset += 16

    has_normals = bool(flags & 0x0001)
    has_uvs = bool(flags & 0x0002)
    has_colors = bool(flags & 0x0008)

    verts = np.ascontiguousarray(
        np.frombuffer(decomp, dtype="<f4", count=num_verts * 3, offset=offset).reshape(num_verts, 3)
    )
    offset += num_verts * 12

    if has_normals:
        normals = np.ascontiguousarray(
            np.frombuffer(decomp, dtype="<f4", count=num_verts * 3, offset=offset).reshape(num_verts, 3)
        )
        offset += num_verts * 12
    else:
        normals = np.zeros((num_verts, 3), dtype=np.float32)
        normals[:, 1] = 1.0

    if has_uvs:
        uvs = np.ascontiguousarray(
            np.frombuffer(decomp, dtype="<f4", count=num_verts * 2, offset=offset).reshape(num_verts, 2)
        )
        offset += num_verts * 8
    else:
        uvs = np.zeros((num_verts, 2), dtype=np.float32)

    if has_colors:
        offset += num_verts * 12

    tris = np.ascontiguousarray(
        np.frombuffer(decomp, dtype="<u4", count=num_tris * 3, offset=offset).reshape(num_tris, 3)
    )
    return {"verts": verts, "normals": normals, "uvs": uvs, "tris": tris}


# =============================================================================
# 4. Mesh Helpers (Native Decimation, Quantization, Snag & Log & Understory Gen)
# =============================================================================

@dataclass
class SubmeshData:
    verts: np.ndarray      # (N, 3) float32
    normals: np.ndarray    # (N, 3) float32
    uvs: np.ndarray        # (N, 2) float32
    tris: np.ndarray       # (T, 3) uint32
    material_id: int
    role: int
    ao: Optional[np.ndarray] = None
    wind: Optional[np.ndarray] = None


def decimate_wood(lib: ctypes.CDLL, sm: SubmeshData, target_tris: int) -> SubmeshData:
    nv = len(sm.verts)
    nt = len(sm.tris)
    if nv == 0 or nt == 0 or nt <= target_tris:
        return SubmeshData(sm.verts.copy(), sm.normals.copy(), sm.uvs.copy(), sm.tris.copy(), sm.material_id, sm.role)

    out_v = np.empty((nv, 3), dtype=np.float32)
    out_n = np.empty((nv, 3), dtype=np.float32)
    out_uv = np.empty((nv, 2), dtype=np.float32)
    out_t = np.empty((nt, 3), dtype=np.uint32)
    onv = ctypes.c_uint32(0)
    ont = ctypes.c_uint32(0)

    rc = lib.f3d_decimate_wood_qem(
        sm.verts.ctypes.data, sm.normals.ctypes.data, sm.uvs.ctypes.data, nv,
        sm.tris.ctypes.data, nt, target_tris,
        out_v.ctypes.data, out_n.ctypes.data, out_uv.ctypes.data, out_t.ctypes.data,
        ctypes.byref(onv), ctypes.byref(ont),
    )
    if rc != 0 or onv.value == 0 or ont.value == 0:
        return SubmeshData(sm.verts[:0].copy(), sm.normals[:0].copy(), sm.uvs[:0].copy(), sm.tris[:0].copy(), sm.material_id, sm.role)
    return SubmeshData(
        np.ascontiguousarray(out_v[: onv.value]),
        np.ascontiguousarray(out_n[: onv.value]),
        np.ascontiguousarray(out_uv[: onv.value]),
        np.ascontiguousarray(out_t[: ont.value]),
        sm.material_id,
        sm.role,
    )


def decimate_foliage(lib: ctypes.CDLL, sm: SubmeshData, target_tris: int, max_scale: float) -> SubmeshData:
    nv = len(sm.verts)
    nt = len(sm.tris)
    if nv == 0 or nt == 0 or nt <= target_tris:
        return SubmeshData(sm.verts.copy(), sm.normals.copy(), sm.uvs.copy(), sm.tris.copy(), sm.material_id, sm.role)

    out_v = np.empty((nv, 3), dtype=np.float32)
    out_n = np.empty((nv, 3), dtype=np.float32)
    out_uv = np.empty((nv, 2), dtype=np.float32)
    out_t = np.empty((nt, 3), dtype=np.uint32)
    onv = ctypes.c_uint32(0)
    ont = ctypes.c_uint32(0)

    lib.f3d_decimate_foliage_cards(
        sm.verts.ctypes.data, sm.normals.ctypes.data, sm.uvs.ctypes.data, nv,
        sm.tris.ctypes.data, nt, target_tris, ctypes.c_float(max_scale),
        out_v.ctypes.data, out_n.ctypes.data, out_uv.ctypes.data, out_t.ctypes.data,
        ctypes.byref(onv), ctypes.byref(ont),
    )
    return SubmeshData(
        np.ascontiguousarray(out_v[: onv.value]),
        np.ascontiguousarray(out_n[: onv.value]),
        np.ascontiguousarray(out_uv[: onv.value]),
        np.ascontiguousarray(out_t[: ont.value]),
        sm.material_id,
        sm.role,
    )


def scale_foliage_cards(lib: ctypes.CDLL, sm: SubmeshData, scale_factor: float, max_card_r: float) -> SubmeshData:
    nv = len(sm.verts)
    nt = len(sm.tris)
    if nv == 0 or nt == 0 or scale_factor <= 1.001:
        return SubmeshData(sm.verts.copy(), sm.normals.copy(), sm.uvs.copy(), sm.tris.copy(), sm.material_id, sm.role,
                           ao=None if sm.ao is None else sm.ao.copy(), wind=None if sm.wind is None else sm.wind.copy())
    out_v = np.empty((nv, 3), dtype=np.float32)
    lib.f3d_scale_foliage_cards(
        sm.verts.ctypes.data, sm.tris.ctypes.data, nv, nt,
        ctypes.c_float(scale_factor), ctypes.c_float(max_card_r), out_v.ctypes.data,
    )
    return SubmeshData(
        np.ascontiguousarray(out_v),
        sm.normals.copy(),
        sm.uvs.copy(),
        sm.tris.copy(),
        sm.material_id,
        sm.role,
        ao=None if sm.ao is None else sm.ao.copy(),
        wind=None if sm.wind is None else sm.wind.copy(),
    )


def generate_crown_slices(lib: ctypes.CDLL, foliage_sms: List[SubmeshData], max_quads: int) -> Optional[SubmeshData]:
    valid = [s for s in foliage_sms if len(s.verts) > 0]
    if not valid:
        return None
    all_v = np.ascontiguousarray(np.vstack([s.verts for s in valid]), dtype=np.float32)
    # Pick dominant foliage material by triangle count
    dom = max(valid, key=lambda s: len(s.tris))
    max_v = max_quads * 4 + 16
    max_t = max_quads * 2 + 8
    out_v = np.empty((max_v, 3), dtype=np.float32)
    out_n = np.empty((max_v, 3), dtype=np.float32)
    out_uv = np.empty((max_v, 2), dtype=np.float32)
    out_t = np.empty((max_t, 3), dtype=np.uint32)
    onv = ctypes.c_uint32(0)
    ont = ctypes.c_uint32(0)

    lib.f3d_generate_lod2_crown_slices(
        all_v.ctypes.data, len(all_v), max_quads,
        out_v.ctypes.data, out_n.ctypes.data, out_uv.ctypes.data, out_t.ctypes.data,
        ctypes.byref(onv), ctypes.byref(ont),
    )
    if onv.value == 0 or ont.value == 0:
        return None
    return SubmeshData(
        np.ascontiguousarray(out_v[: onv.value]),
        np.ascontiguousarray(out_n[: onv.value]),
        np.ascontiguousarray(out_uv[: onv.value]),
        np.ascontiguousarray(out_t[: ont.value]),
        dom.material_id,
        ROLE_CROWN_SLICE,
    )


def compute_ao_wind(lib: ctypes.CDLL, sm: SubmeshData, aabb_min: np.ndarray, aabb_max: np.ndarray, is_lying: bool) -> None:
    nv = len(sm.verts)
    if nv == 0:
        sm.ao = np.zeros(0, dtype=np.uint8)
        sm.wind = np.zeros(0, dtype=np.uint8)
        return
    ao = np.empty(nv, dtype=np.uint8)
    wind = np.empty(nv, dtype=np.uint8)
    is_fol = 1 if sm.role in (ROLE_FOLIAGE, ROLE_DEAD_FOLIAGE, ROLE_UNDERSTORY_FOLIAGE, ROLE_CROWN_SLICE) else 0
    bmin = np.ascontiguousarray(aabb_min, dtype=np.float32)
    bmax = np.ascontiguousarray(aabb_max, dtype=np.float32)
    lib.f3d_compute_ao_wind(
        sm.verts.ctypes.data, nv, bmin.ctypes.data, bmax.ctypes.data,
        1 if is_lying else 0, is_fol, ao.ctypes.data, wind.ctypes.data,
    )
    sm.ao = ao
    sm.wind = wind


def pack_quantized_vertices(sm: SubmeshData, aabb_min: np.ndarray, aabb_max: np.ndarray) -> Tuple[bytes, np.ndarray, np.ndarray]:
    nv = len(sm.verts)
    if nv == 0:
        return b"", np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32)

    span = np.maximum(aabb_max - aabb_min, 1e-5)
    p_norm = np.clip((sm.verts - aabb_min) / span, 0.0, 1.0)
    p_q = np.rint(p_norm * 65535.0).astype("<u2")

    uv_min = sm.uvs.min(axis=0).astype(np.float32)
    uv_max = sm.uvs.max(axis=0).astype(np.float32)
    uv_span = np.where((uv_max - uv_min) > 1e-5, uv_max - uv_min, 1.0)
    uv_q = np.rint(np.clip((sm.uvs - uv_min) / uv_span, 0.0, 1.0) * 65535.0).astype("<u2")

    n_len = np.linalg.norm(sm.normals, axis=1, keepdims=True)
    n_unit = np.where(n_len > 1e-6, sm.normals / np.maximum(n_len, 1e-6), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    n_q = np.rint(np.clip(n_unit, -1.0, 1.0) * 127.0).astype("i1")

    ao = sm.ao if sm.ao is not None else np.full(nv, 255, dtype=np.uint8)
    wind = sm.wind if sm.wind is not None else np.zeros(nv, dtype=np.uint8)
    rflags = np.full(nv, sm.role & 0x0F, dtype=np.uint8)

    dt = np.dtype([
        ("px", "<u2"), ("py", "<u2"), ("pz", "<u2"),
        ("u", "<u2"), ("v", "<u2"),
        ("nx", "i1"), ("ny", "i1"), ("nz", "i1"),
        ("ao", "u1"), ("wind", "u1"), ("rflags", "u1"),
    ])
    assert dt.itemsize == 16
    arr = np.empty(nv, dtype=dt)
    arr["px"] = p_q[:, 0]
    arr["py"] = p_q[:, 1]
    arr["pz"] = p_q[:, 2]
    arr["u"] = uv_q[:, 0]
    arr["v"] = uv_q[:, 1]
    arr["nx"] = n_q[:, 0]
    arr["ny"] = n_q[:, 1]
    arr["nz"] = n_q[:, 2]
    arr["ao"] = ao
    arr["wind"] = wind
    arr["rflags"] = rflags
    return arr.tobytes(), uv_min, uv_max


# =============================================================================
# 5. Procedural Deadwood (Snags & Lying Logs) and Understory Generators
# =============================================================================

def make_broken_snag_from_wood(wood_sm: SubmeshData, snap_frac: float, radial_keep: float,
                               bark_mat_id: int, seed: int = 1) -> SubmeshData:
    """Derives a standing snag from a real ModelSpecies wood mesh by stripping foliage,
    exact-clipping the upper stem along an organic fracture surface, removing severed
    floating branch fragments, and sealing snapped tops with an outward-facing cap."""
    rng = np.random.default_rng(seed)
    v = wood_sm.verts.astype(np.float32, copy=True)
    n = wood_sm.normals.astype(np.float32, copy=True)
    uv = wood_sm.uvs.astype(np.float32, copy=True)
    t = wood_sm.tris.astype(np.uint32, copy=True)

    ymin = float(v[:, 1].min())
    ymax = float(v[:, 1].max())
    h = max(0.2, ymax - ymin)
    snap_y = ymin + snap_frac * h

    r_xz = np.sqrt(v[:, 0] ** 2 + v[:, 2] ** 2)
    base_mask = v[:, 1] <= (ymin + 0.15 * h)
    base_trunk_r = float(np.median(r_xz[base_mask])) if np.any(base_mask) else 0.35

    # Estimate trunk radius & axis center near the fracture height
    band_mask = (v[:, 1] >= (snap_y - 0.12 * h)) & (v[:, 1] <= (snap_y + 0.05 * h))
    if np.count_nonzero(band_mask) >= 6:
        bv = v[band_mask]
        br = r_xz[band_mask]
        core_sel = br <= max(0.85, np.percentile(br, 35))
        if np.count_nonzero(core_sel) >= 4:
            cx = float(np.median(bv[core_sel, 0]))
            cz = float(np.median(bv[core_sel, 2]))
            est_r = float(np.clip(np.median(np.sqrt((bv[core_sel, 0] - cx) ** 2 + (bv[core_sel, 2] - cz) ** 2)), 0.10, 0.80))
        else:
            cx = float(np.median(bv[:, 0]))
            cz = float(np.median(bv[:, 2]))
            est_r = float(np.clip(np.median(br), 0.10, 0.80))
    else:
        cx, cz, est_r = 0.0, 0.0, float(np.clip(base_trunk_r, 0.10, 0.80))

    # 1. Optional radial pruning (skip when radial_keep >= 0.99 so DC1 keeps full skeleton)
    if radial_keep < 0.99:
        max_r = max(0.2, float(np.percentile(r_xz, 98)))
        r_limit = max(0.35, radial_keep * max_r)
        keep_r = r_xz <= r_limit
        keep_t = keep_r[t[:, 0]] & keep_r[t[:, 1]] & keep_r[t[:, 2]]
        if np.any(keep_t):
            t = t[keep_t]

    # 2. Exact triangle clipping at organic fracture surface y_cut(ang)
    def cut_height(px: float, pz: float) -> float:
        a = math.atan2(pz - cz, px - cx)
        return snap_y + jagged_amp * (0.6 * math.sin(3.0 * a + seed) + 0.4 * math.cos(5.0 * a - seed * 0.7))

    jagged_amp = min(0.015 * h, max(0.10, 0.35 * est_r))
    if snap_frac < 0.99 and len(t) > 0:
        ang_all = np.arctan2(v[:, 2] - cz, v[:, 0] - cx)
        y_cut_all = snap_y + jagged_amp * (0.6 * np.sin(3.0 * ang_all + seed) + 0.4 * np.cos(5.0 * ang_all - seed * 0.7))
        f_all = v[:, 1] - y_cut_all

        f0 = f_all[t[:, 0]]
        f1 = f_all[t[:, 1]]
        f2 = f_all[t[:, 2]]
        in_all = (f0 <= 0.0) & (f1 <= 0.0) & (f2 <= 0.0)
        out_all = (f0 > 0.0) & (f1 > 0.0) & (f2 > 0.0)

        kept_tris = t[in_all]
        straddle_tris = t[~in_all & ~out_all]

        extra_v: List[List[float]] = []
        extra_n: List[List[float]] = []
        extra_uv: List[List[float]] = []
        extra_t: List[List[int]] = []
        next_idx = len(v)

        def interp_edge(ia: int, ib: int, fa: float, fb: float) -> int:
            nonlocal next_idx
            denom = fa - fb
            alpha = 0.0 if abs(denom) < 1e-8 else float(np.clip(fa / denom, 0.0, 1.0))
            p = v[ia] + alpha * (v[ib] - v[ia])
            nn = n[ia] + alpha * (n[ib] - n[ia])
            nl = float(np.linalg.norm(nn))
            if nl > 1e-6:
                nn = nn / nl
            else:
                nn = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            uuv = uv[ia] + alpha * (uv[ib] - uv[ia])
            extra_v.append([float(p[0]), float(p[1]), float(p[2])])
            extra_n.append([float(nn[0]), float(nn[1]), float(nn[2])])
            extra_uv.append([float(uuv[0]), float(uuv[1])])
            idx_new = next_idx
            next_idx += 1
            return idx_new

        for tri in straddle_tris:
            ids = [int(tri[0]), int(tri[1]), int(tri[2])]
            fs = [float(f_all[ids[0]]), float(f_all[ids[1]]), float(f_all[ids[2]])]
            ins = [k for k in range(3) if fs[k] <= 0.0]
            if len(ins) == 1:
                k0 = ins[0]
                k1 = (k0 + 1) % 3
                k2 = (k0 + 2) % 3
                i0, i1, i2 = ids[k0], ids[k1], ids[k2]
                e01 = interp_edge(i0, i1, fs[k0], fs[k1])
                e02 = interp_edge(i0, i2, fs[k0], fs[k2])
                extra_t.append([i0, e01, e02])
            elif len(ins) == 2:
                # Find the single outside vertex and rotate cyclically to preserve winding
                k_out = [k for k in range(3) if fs[k] > 0.0][0]
                k0 = (k_out + 1) % 3
                k1 = (k_out + 2) % 3
                i0, i1, io = ids[k0], ids[k1], ids[k_out]
                e1o = interp_edge(i1, io, fs[k1], fs[k_out])
                e0o = interp_edge(i0, io, fs[k0], fs[k_out])
                extra_t.append([i0, i1, e1o])
                extra_t.append([i0, e1o, e0o])

        if extra_v:
            v = np.ascontiguousarray(np.vstack([v, np.array(extra_v, dtype=np.float32)]))
            n = np.ascontiguousarray(np.vstack([n, np.array(extra_n, dtype=np.float32)]))
            uv = np.ascontiguousarray(np.vstack([uv, np.array(extra_uv, dtype=np.float32)]))
        if extra_t:
            ext_arr = np.array(extra_t, dtype=np.uint32)
            t = np.ascontiguousarray(np.vstack([kept_tris, ext_arr])) if len(kept_tris) > 0 else np.ascontiguousarray(ext_arr)
        else:
            t = np.ascontiguousarray(kept_tris)

    if len(t) == 0:
        t = wood_sm.tris.astype(np.uint32, copy=True)

    # 3. Compact to referenced vertices
    uniq, inv = np.unique(t, return_inverse=True)
    sv = np.ascontiguousarray(v[uniq], dtype=np.float32)
    sn = np.ascontiguousarray(n[uniq], dtype=np.float32)
    suv = np.ascontiguousarray(uv[uniq], dtype=np.float32)
    st = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32)

    # 4. Connected-component filter: drop severed floating branch fragments AND
    #    tiny disconnected fine-twig confetti (which starve QEM and leave floating beads)
    if len(st) > 1 and len(sv) > 3:
        parent = list(range(len(sv)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b, c in st:
            ia, ib, ic = int(a), int(b), int(c)
            ra, rb, rc = find(ia), find(ib), find(ic)
            if ra != rb:
                parent[rb] = ra
            if ra != rc:
                parent[rc] = ra

        comp_tris: Dict[int, int] = {}
        for tri in st:
            r = find(int(tri[0]))
            comp_tris[r] = comp_tris.get(r, 0) + 1
        largest_root = max(comp_tris, key=comp_tris.get)

        core_r_thresh = max(0.85, 1.8 * base_trunk_r)
        sv_r = np.sqrt(sv[:, 0] ** 2 + sv[:, 2] ** 2)
        is_core = (sv_r <= core_r_thresh) | (sv[:, 1] <= (ymin + 0.15 * h))
        core_roots = {find(int(i)) for i in np.nonzero(is_core)[0]}
        keep_roots = {r for r in core_roots if comp_tris.get(r, 0) >= 40}
        keep_roots.add(largest_root)

        keep_comp = np.array([find(int(tri[0])) in keep_roots for tri in st], dtype=bool)
        if np.any(keep_comp) and not np.all(keep_comp):
            st = st[keep_comp]
            uniq2, inv2 = np.unique(st, return_inverse=True)
            sv = np.ascontiguousarray(sv[uniq2], dtype=np.float32)
            sn = np.ascontiguousarray(sn[uniq2], dtype=np.float32)
            suv = np.ascontiguousarray(suv[uniq2], dtype=np.float32)
            st = np.ascontiguousarray(inv2.reshape(-1, 3), dtype=np.uint32)

    # 5. Watertight, outward-facing (CCW) fracture cap seated directly onto the clipped rim
    if snap_frac < 0.90 and len(sv) > 10:
        ang_sv = np.arctan2(sv[:, 2] - cz, sv[:, 0] - cx)
        y_cut_sv = snap_y + jagged_amp * (0.6 * np.sin(3.0 * ang_sv + seed) + 0.4 * np.cos(5.0 * ang_sv - seed * 0.7))
        f_sv = sv[:, 1] - y_cut_sv
        d_axis = np.sqrt((sv[:, 0] - cx) ** 2 + (sv[:, 2] - cz) ** 2)
        rim_mask = (np.abs(f_sv) < 0.06) & (d_axis <= max(0.65, 2.2 * est_r))
        if np.count_nonzero(rim_mask) >= 4:
            rv = sv[rim_mask]
            r_cx = float(np.median(rv[:, 0]))
            r_cz = float(np.median(rv[:, 2]))
            r_rad_all = np.sqrt((rv[:, 0] - r_cx) ** 2 + (rv[:, 2] - r_cz) ** 2)
            rad_med = float(np.clip(np.median(r_rad_all), 0.06, 0.75))
            r_ang_all = np.arctan2(rv[:, 2] - r_cz, rv[:, 0] - r_cx)
            r_u = float(np.median(suv[rim_mask, 0]))
            r_v = float(np.median(suv[rim_mask, 1]))
        else:
            r_cx, r_cz = cx, cz
            rad_med = float(np.clip(est_r, 0.06, 0.75))
            r_rad_all = np.empty(0, dtype=np.float32)
            r_ang_all = np.empty(0, dtype=np.float32)
            rv = np.empty((0, 3), dtype=np.float32)
            r_u, r_v = 0.5, 0.5

        n_ring = 16
        sector_w = (2.0 * math.pi) / n_ring
        ring_r = []
        ring_y = []
        ring_a = []
        for k in range(n_ring):
            ak = -math.pi + (k + 0.5) * sector_w
            ring_a.append(ak)
            if len(rv) >= 4:
                da = np.abs(np.arctan2(np.sin(r_ang_all - ak), np.cos(r_ang_all - ak)))
                sec = da <= (sector_w * 0.75)
                if np.any(sec):
                    rk = float(np.clip(np.percentile(r_rad_all[sec], 65), rad_med * 0.65, rad_med * 1.35))
                    yk = float(np.median(rv[sec, 1]))
                else:
                    rk = rad_med
                    yk = cut_height(r_cx + rk * math.cos(ak), r_cz + rk * math.sin(ak))
            else:
                rk = rad_med
                yk = cut_height(r_cx + rk * math.cos(ak), r_cz + rk * math.sin(ak))
            ring_r.append(rk)
            ring_y.append(yk)

        # Build closed 2-ring collar + splinter apex with CCW outward winding
        base_idx = len(sv)
        cap_v: List[List[float]] = []
        cap_n: List[List[float]] = []
        cap_uv: List[List[float]] = []
        cap_t: List[List[int]] = []

        collar_drop = 0.12 * rad_med
        for k in range(n_ring):
            ak = ring_a[k]
            ca, sa = math.cos(ak), math.sin(ak)
            rk = ring_r[k]
            yk = ring_y[k]
            # Lower collar vertex (tucked inside clipped trunk rim)
            cap_v.append([r_cx + rk * 0.94 * ca, yk - collar_drop, r_cz + rk * 0.94 * sa])
            cap_n.append([ca * 0.92, 0.39, sa * 0.92])
            cap_uv.append([r_u + (k / n_ring - 0.5) * 0.25, r_v])
            # Upper rim vertex (just meeting clipped rim)
            cap_v.append([r_cx + rk * 1.01 * ca, yk, r_cz + rk * 1.01 * sa])
            cap_n.append([ca * 0.65, 0.76, sa * 0.65])
            cap_uv.append([r_u + (k / n_ring - 0.5) * 0.25, r_v + 0.05])

        apex_y = float(np.median(ring_y)) + 0.25 * rad_med * (0.85 + 0.3 * rng.random())
        apex_idx = base_idx + 2 * n_ring
        cap_v.append([r_cx, apex_y, r_cz])
        cap_n.append([0.0, 0.98, 0.20])
        cap_uv.append([r_u, r_v + 0.10])

        for k in range(n_ring):
            k1 = (k + 1) % n_ring
            bot_k = base_idx + 2 * k
            top_k = bot_k + 1
            bot_k1 = base_idx + 2 * k1
            top_k1 = bot_k1 + 1
            # Outward-facing CCW collar quads (normal = +cos(a), 0, +sin(a))
            cap_t.append([bot_k, top_k, top_k1])
            cap_t.append([bot_k, top_k1, bot_k1])
            # Outward-facing CCW apex fan (normal = +dy*cos(a), +r, +dy*sin(a))
            cap_t.append([top_k, apex_idx, top_k1])

        sv = np.ascontiguousarray(np.vstack([sv, np.array(cap_v, dtype=np.float32)]))
        sn = np.ascontiguousarray(np.vstack([sn, np.array(cap_n, dtype=np.float32)]))
        suv = np.ascontiguousarray(np.vstack([suv, np.array(cap_uv, dtype=np.float32)]))
        st = np.ascontiguousarray(np.vstack([st, np.array(cap_t, dtype=np.uint32)]))

    # Ground base at Y = 0
    sv[:, 1] -= float(sv[:, 1].min())
    return SubmeshData(sv, sn, suv, st, bark_mat_id, ROLE_WOOD_TRUNK)


def build_lying_log_mesh(length: float, butt_radius: float, decay_class: int,
                         bark_mat_id: int, with_root_plate: bool, seed: int) -> List[SubmeshData]:
    """Builds a canonical lying deadwood log along +X from x=0..length, resting on Y=0."""
    rng = np.random.default_rng(seed)
    n_len = 28
    n_rad = 14

    # Higher decay classes flatten vertically and settle into the forest floor
    squash_y = {1: 1.0, 2: 0.96, 3: 0.88, 4: 0.72, 5: 0.52}[decay_class]
    taper_end = {1: 0.25, 2: 0.30, 3: 0.38, 4: 0.48, 5: 0.60}[decay_class]
    bow_z = length * (0.015 + 0.012 * (rng.random() - 0.5))

    xs = np.linspace(0.0, length, n_len)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_rad + 1)

    verts = []
    norms = []
    uvs = []
    tris = []

    for i, x in enumerate(xs):
        t = x / max(length, 1e-4)
        # Butt flare near x=0, smooth taper along stem
        flare = 1.0 + 0.22 * math.exp(-t * 14.0) if decay_class <= 3 else 1.0
        r = butt_radius * ((1.0 - t) + t * taper_end) * flare
        cz = bow_z * math.sin(math.pi * t)
        # Center Y so bottom of log rests cleanly on Y = 0
        cy = r * squash_y * (1.0 if decay_class <= 3 else 0.90)
        for j, th in enumerate(thetas):
            # Organic bark fluting / decay unevenness
            bump = 1.0 + 0.05 * math.sin(4.0 * th + 6.0 * t + seed) + 0.03 * math.cos(7.0 * th - 10.0 * t)
            ry = r * squash_y * bump
            rz = r * bump
            px = x
            if i == n_len - 1:
                px += 0.12 * butt_radius * math.sin(3.0 * th + seed)
            py = max(0.0, cy + ry * math.sin(th))
            pz = cz + rz * math.cos(th)
            ny = math.sin(th) / max(squash_y, 0.3)
            nz = math.cos(th)
            nl = math.sqrt(ny * ny + nz * nz) + 1e-6
            verts.append([px, py, pz])
            norms.append([0.0, ny / nl, nz / nl])
            uvs.append([j / n_rad, t * (length / max(butt_radius * 6.0, 0.5))])

    stride = n_rad + 1
    for i in range(n_len - 1):
        for j in range(n_rad):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + j + 1
            d = i * stride + j + 1
            tris.append([a, b, c])
            tris.append([a, c, d])

    # End caps at x=0 and x=length
    def add_cap(ring_row: int, nx_dir: float, x_pos: float, cy_cap: float, cz_cap: float):
        c_idx = len(verts)
        verts.append([x_pos, cy_cap, cz_cap])
        norms.append([nx_dir, 0.0, 0.0])
        uvs.append([0.5, 0.5])
        for j in range(n_rad):
            a = ring_row * stride + j
            b = ring_row * stride + j + 1
            if nx_dir < 0:
                tris.append([c_idx, a, b])
            else:
                tris.append([c_idx, b, a])

    add_cap(0, -1.0, 0.0, butt_radius * squash_y, 0.0)
    add_cap(n_len - 1, 1.0, length, butt_radius * taper_end * squash_y, 0.0)

    # Add broken branch stubs on fresh logs (decay classes 1 & 2)
    if decay_class <= 2:
        n_stubs = 8 if decay_class == 1 else 4
        for s_idx in range(n_stubs):
            t = 0.28 + 0.65 * (s_idx / max(1, n_stubs))
            sx = t * length
            sr_base = butt_radius * ((1.0 - t) + t * taper_end)
            stub_r = sr_base * (0.28 if decay_class == 1 else 0.22)
            stub_len = (0.85 if decay_class == 1 else 0.40) * (1.2 - 0.5 * t)
            az = 0.3 + 2.3 * s_idx + seed
            # Keep stubs angled upward/sideways so they don't poke straight underground
            elev = 0.25 + 0.55 * abs(math.sin(az))
            dx = 0.35
            dy = math.sin(elev)
            dz = math.cos(elev) * math.cos(az)
            dl = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx, dy, dz = dx / dl, dy / dl, dz / dl
            # Orthonormal basis around stub axis
            u1x, u1y, u1z = -dz, 0.0, dx
            u1l = math.sqrt(u1x * u1x + u1z * u1z) + 1e-6
            u1x, u1z = u1x / u1l, u1z / u1l
            u2x = dy * u1z - dz * u1y
            u2y = dz * u1x - dx * u1z
            u2z = dx * u1y - dy * u1x
            cy = sr_base * squash_y * 0.95
            cz = bow_z * math.sin(math.pi * t)
            base_v = len(verts)
            n_sr = 6
            for ring in range(2):
                dist = ring * stub_len
                rr = stub_r * (1.0 - 0.55 * ring)
                for j in range(n_sr + 1):
                    th = 2.0 * math.pi * j / n_sr
                    ca, sa = math.cos(th), math.sin(th)
                    nx = u1x * ca + u2x * sa
                    ny = u1y * ca + u2y * sa
                    nz = u1z * ca + u2z * sa
                    verts.append([sx + dx * dist + nx * rr, max(0.02, cy + dy * dist + ny * rr), cz + dz * dist + nz * rr])
                    norms.append([nx, ny, nz])
                    uvs.append([j / n_sr, ring * 0.6])
            st_stride = n_sr + 1
            for j in range(n_sr):
                a = base_v + j
                b = base_v + st_stride + j
                c = base_v + st_stride + j + 1
                d = base_v + j + 1
                tris.append([a, b, c])
                tris.append([a, c, d])

    submeshes = [
        SubmeshData(
            np.ascontiguousarray(verts, dtype=np.float32),
            np.ascontiguousarray(norms, dtype=np.float32),
            np.ascontiguousarray(uvs, dtype=np.float32),
            np.ascontiguousarray(tris, dtype=np.uint32),
            bark_mat_id,
            ROLE_WOOD_TRUNK,
        )
    ]

    # Optional windthrow upturned root plate at x = 0
    if with_root_plate:
        rp_v, rp_n, rp_uv, rp_t = [], [], [], []
        plate_r = butt_radius * 3.4
        plate_thick = butt_radius * 0.9
        n_rp = 16
        # Center front & back
        rp_v.append([0.05 * butt_radius, plate_r * 0.55, 0.0]); rp_n.append([1.0, 0.0, 0.0]); rp_uv.append([0.5, 0.5])
        rp_v.append([-plate_thick, plate_r * 0.55, 0.0]); rp_n.append([-1.0, 0.0, 0.0]); rp_uv.append([0.5, 0.5])
        for j in range(n_rp):
            th = 2.0 * math.pi * j / n_rp
            rr = plate_r * (0.78 + 0.25 * math.sin(5.0 * th + seed))
            py = max(0.0, plate_r * 0.55 + rr * math.sin(th) * 0.72)
            pz = rr * math.cos(th)
            # Front & back rim
            rp_v.append([0.0, py, pz]); rp_n.append([0.7, math.sin(th) * 0.5, math.cos(th) * 0.5]); rp_uv.append([0.5 + 0.45 * math.cos(th), 0.5 + 0.45 * math.sin(th)])
            rp_v.append([-plate_thick * (0.5 + 0.5 * abs(math.cos(th))), py, pz]); rp_n.append([-0.8, math.sin(th) * 0.4, math.cos(th) * 0.4]); rp_uv.append([0.5 + 0.45 * math.cos(th), 0.5 + 0.45 * math.sin(th)])
        for j in range(n_rp):
            jn = (j + 1) % n_rp
            f0, b0 = 2 + j * 2, 2 + j * 2 + 1
            f1, b1 = 2 + jn * 2, 2 + jn * 2 + 1
            rp_t.append([0, f0, f1])
            rp_t.append([1, b1, b0])
            rp_t.append([f0, b0, b1])
            rp_t.append([f0, b1, f1])
        submeshes.append(
            SubmeshData(
                np.ascontiguousarray(rp_v, dtype=np.float32),
                np.ascontiguousarray(rp_n, dtype=np.float32),
                np.ascontiguousarray(rp_uv, dtype=np.float32),
                np.ascontiguousarray(rp_t, dtype=np.uint32),
                bark_mat_id,
                ROLE_ROOT_PLATE,
            )
        )
    return submeshes


def make_understory_texture(pft_code: str, size: int = 512) -> np.ndarray:
    """Synthesizes clean alpha-cutout RGBA botanical textures for starter understory PFTs."""
    rng = np.random.default_rng(zlib.crc32(pft_code.encode("ascii")) & 0xFFFFFFFF)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if pft_code in ("grass", "sedge"):
        n_blades = 26 if pft_code == "grass" else 34
        for i in range(n_blades):
            x0 = size * (0.15 + 0.70 * (i / max(1, n_blades - 1)) + 0.03 * (rng.random() - 0.5))
            lean = size * (0.28 * ((i / max(1, n_blades - 1)) - 0.5) + 0.08 * (rng.random() - 0.5))
            top_y = size * (0.04 + 0.28 * rng.random())
            w_base = size * (0.022 if pft_code == "grass" else 0.015)
            # Segmented curved grass blade
            pts_l, pts_r = [], []
            for s in range(7):
                t = s / 6.0
                cx = x0 + lean * (t ** 1.5)
                cy = size * (1.0 - t) + top_y * t
                hw = w_base * (1.0 - 0.92 * t)
                pts_l.append((cx - hw, cy))
                pts_r.append((cx + hw, cy))
            poly = pts_l + pts_r[::-1]
            if pft_code == "grass":
                col = (int(78 + 38 * rng.random()), int(122 + 46 * rng.random()), int(42 + 24 * rng.random()), 255)
            else:
                col = (int(62 + 28 * rng.random()), int(105 + 36 * rng.random()), int(46 + 22 * rng.random()), 255)
            draw.polygon(poly, fill=col)

    elif pft_code == "forb":
        # Central branching herb stems + broad oval leaves + subtle pale blossom tips
        for s_i in range(5):
            bx = size * (0.5 + 0.14 * (s_i - 2) / 2.0)
            tx = size * (0.5 + 0.34 * (s_i - 2) / 2.0)
            ty = size * (0.14 + 0.12 * abs(s_i - 2))
            draw.line([(bx, size * 0.98), (tx, ty)], fill=(70, 110, 42, 255), width=max(3, size // 75))
            for lv in range(4):
                t = 0.25 + 0.22 * lv
                lx = bx + (tx - bx) * t
                ly = size * 0.98 + (ty - size * 0.98) * t
                for side in (-1, 1):
                    rx = size * (0.08 + 0.03 * rng.random())
                    ry = size * (0.045 + 0.02 * rng.random())
                    cx = lx + side * rx * 0.8
                    cy = ly - ry * 0.3
                    col = (int(68 + 30 * rng.random()), int(126 + 38 * rng.random()), int(44 + 20 * rng.random()), 255)
                    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
            # Small wildflower cluster at tip
            r_fl = size * 0.028
            draw.ellipse([tx - r_fl, ty - r_fl, tx + r_fl, ty + r_fl], fill=(228, 224, 175, 255))

    elif pft_code == "fern":
        # Single crisp pinnate fern frond running vertically from bottom to top
        draw.line([(size * 0.5, size * 0.99), (size * 0.5, size * 0.05)], fill=(64, 108, 38, 255), width=max(4, size // 70))
        n_pinnae = 18
        for i in range(n_pinnae):
            t = 0.10 + 0.84 * (i / (n_pinnae - 1))
            y = size * (1.0 - t)
            span = size * 0.42 * math.sin(math.pi * (t ** 0.72))
            pw = size * 0.028 * (1.1 - 0.5 * t)
            for side in (-1, 1):
                x_tip = size * 0.5 + side * span
                y_tip = y - size * 0.035
                col = (int(58 + 24 * rng.random()), int(116 + 34 * rng.random()), int(38 + 18 * rng.random()), 255)
                draw.polygon([
                    (size * 0.5, y + pw * 0.6),
                    (size * 0.5 + side * span * 0.55, y - pw * 0.9),
                    (x_tip, y_tip),
                    (size * 0.5 + side * span * 0.55, y + pw * 0.5),
                ], fill=col)

    elif pft_code == "dwarf_shrub":
        # Bilberry / Vaccinium branched woody twigs covered in dense small oval leaves
        for b in range(7):
            x0 = size * (0.35 + 0.30 * b / 6.0)
            x1 = size * (0.10 + 0.80 * b / 6.0)
            y1 = size * (0.10 + 0.18 * rng.random())
            draw.line([(x0, size * 0.98), (x1, y1)], fill=(86, 78, 48, 255), width=max(4, size // 85))
            for k in range(14):
                t = 0.12 + 0.85 * (k / 13.0)
                px = x0 + (x1 - x0) * t + size * 0.05 * (rng.random() - 0.5)
                py = size * 0.98 + (y1 - size * 0.98) * t + size * 0.03 * (rng.random() - 0.5)
                rx = size * (0.032 + 0.014 * rng.random())
                ry = size * (0.020 + 0.010 * rng.random())
                col = (int(64 + 34 * rng.random()), int(118 + 42 * rng.random()), int(38 + 20 * rng.random()), 255)
                draw.ellipse([px - rx, py - ry, px + rx, py + ry], fill=col)

    else:  # shrub
        # Deciduous understory bush branchlet with fine layered ovate broadleaf leaves
        draw.line([(size * 0.5, size * 0.99), (size * 0.5, size * 0.10)], fill=(92, 74, 52, 255), width=max(4, size // 80))
        for b in range(10):
            side = -1 if b % 2 == 0 else 1
            by = size * (0.90 - 0.08 * b)
            ex = size * (0.5 + side * (0.24 + 0.16 * rng.random()))
            ey = by - size * (0.10 + 0.06 * rng.random())
            draw.line([(size * 0.5, by), (ex, ey)], fill=(92, 74, 52, 255), width=max(2, size // 140))
            for k in range(9):
                t = 0.18 + 0.82 * (k / 8.0)
                lx = size * 0.5 + (ex - size * 0.5) * t + size * 0.03 * (rng.random() - 0.5)
                ly = by + (ey - by) * t + size * 0.03 * (rng.random() - 0.5)
                rx = size * (0.026 + 0.010 * rng.random())
                ry = size * (0.016 + 0.007 * rng.random())
                col = (int(56 + 32 * rng.random()), int(112 + 40 * rng.random()), int(38 + 20 * rng.random()), 255)
                draw.ellipse([lx - rx, ly - ry, lx + rx, ly + ry], fill=col)

    # Slight smooth anti-aliasing on edges while keeping crisp alpha
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def build_understory_mesh(pft_code: str, height: float, radius: float,
                          fol_mat_id: int, wood_mat_id: int, detail_level: int, seed: int) -> List[SubmeshData]:
    """Builds 3D botanical meshes for understory PFTs at LOD0 (detail=2), LOD1 (detail=1), LOD2 (detail=0)."""
    rng = np.random.default_rng(seed)
    verts, norms, uvs, tris = [], [], [], []

    def add_arched_card(cx, cz, yaw, card_w, card_h, arch_out, segs_y):
        ca, sa = math.cos(yaw), math.sin(yaw)
        base = len(verts)
        for i in range(segs_y + 1):
            t = i / segs_y
            out = arch_out * (t * t)
            y = card_h * (t - 0.18 * (t ** 3))
            hw = 0.5 * card_w * (1.0 - 0.15 * t)
            for s_idx, sx in enumerate((-hw, hw)):
                px = cx + (-sa) * sx + ca * out
                pz = cz + ca * sx + sa * out
                nx = ca * 0.45 + (-sa) * (0.2 if s_idx == 1 else -0.2)
                ny = 0.85
                nz = sa * 0.45 + ca * (0.2 if s_idx == 1 else -0.2)
                nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
                verts.append([px, max(0.0, y), pz])
                norms.append([nx / nl, ny / nl, nz / nl])
                uvs.append([float(s_idx), 1.0 - t])
        for i in range(segs_y):
            a = base + i * 2
            b = a + 1
            c = a + 2
            d = a + 3
            tris.append([a, b, d])
            tris.append([a, d, c])

    if pft_code == "fern":
        n_fronds = {2: 11, 1: 6, 0: 3}[detail_level]
        segs = {2: 5, 1: 3, 0: 2}[detail_level]
        for k in range(n_fronds):
            ang = 2.0 * math.pi * k / n_fronds + 0.25 * (rng.random() - 0.5)
            h_f = height * (0.78 + 0.26 * rng.random())
            r_f = radius * (0.85 + 0.25 * rng.random())
            add_arched_card(0.0, 0.0, ang, r_f * 0.65, h_f, r_f * 0.95, segs)

    elif pft_code in ("grass", "sedge"):
        n_tufts = {2: 10, 1: 5, 0: 3}[detail_level]
        segs = {2: 4, 1: 2, 0: 1}[detail_level]
        for k in range(n_tufts):
            ang = 2.0 * math.pi * k / n_tufts + 0.3 * rng.random()
            rad_off = radius * 0.32 * math.sqrt(rng.random())
            cx = rad_off * math.cos(ang + 0.7)
            cz = rad_off * math.sin(ang + 0.7)
            add_arched_card(cx, cz, ang, radius * 0.95, height * (0.80 + 0.25 * rng.random()), radius * 0.38, segs)

    elif pft_code in ("forb", "dwarf_shrub"):
        n_cards = {2: 12, 1: 6, 0: 3}[detail_level]
        segs = {2: 3, 1: 2, 0: 1}[detail_level]
        for k in range(n_cards):
            ang = 2.0 * math.pi * k / n_cards + 0.35 * rng.random()
            rad_off = (radius * 0.12 * rng.random()) if (k % 2 == 0) else (radius * (0.16 + 0.20 * math.sqrt(rng.random())))
            cx = rad_off * math.cos(ang)
            cz = rad_off * math.sin(ang)
            add_arched_card(cx, cz, ang, radius * 0.90, height * (0.72 + 0.32 * rng.random()), radius * 0.16, segs)

    else:  # shrub (multi-stem woody bush + layered foliage cards)
        n_cards = {2: 24, 1: 10, 0: 4}[detail_level]
        segs = {2: 3, 1: 2, 0: 1}[detail_level]
        for k in range(n_cards):
            ang = 2.0 * math.pi * k / n_cards + 0.4 * rng.random()
            tier = (k % 3) / 2.0
            rad_off = radius * (0.20 + 0.45 * (1.0 - 0.35 * tier)) * rng.random()
            cx = rad_off * math.cos(ang)
            cz = rad_off * math.sin(ang)
            y_lift = height * 0.18 * tier
            base_before = len(verts)
            add_arched_card(cx, cz, ang, radius * (0.75 + 0.25 * rng.random()),
                            height * (0.65 + 0.35 * (1.0 - 0.3 * tier)), radius * 0.35, segs)
            for vi in range(base_before, len(verts)):
                verts[vi][1] += y_lift

        # Add woody stems inside shrub for LOD0 & LOD1
        if detail_level >= 1:
            wv, wn, wuv, wt = [], [], [], []
            n_stems = 6 if detail_level == 2 else 3
            for s in range(n_stems):
                ang = 2.0 * math.pi * s / n_stems + 0.2 * seed
                top_r = radius * 0.55
                tx, ty, tz = top_r * math.cos(ang), height * 0.78, top_r * math.sin(ang)
                sr0 = max(0.012, height * 0.022)
                sr1 = sr0 * 0.30
                b = len(wv)
                for ring in range(2):
                    rr = sr0 if ring == 0 else sr1
                    cx = 0.0 if ring == 0 else tx
                    cy = 0.0 if ring == 0 else ty
                    cz = 0.0 if ring == 0 else tz
                    for j in range(5):
                        th = 2.0 * math.pi * j / 4.0
                        wv.append([cx + rr * math.cos(th), cy, cz + rr * math.sin(th)])
                        wn.append([math.cos(th), 0.2, math.sin(th)])
                        wuv.append([j / 4.0, float(ring)])
                for j in range(4):
                    wt.append([b + j, b + 5 + j, b + 5 + j + 1])
                    wt.append([b + j, b + 5 + j + 1, b + j + 1])
            return [
                SubmeshData(
                    np.ascontiguousarray(wv, dtype=np.float32),
                    np.ascontiguousarray(wn, dtype=np.float32),
                    np.ascontiguousarray(wuv, dtype=np.float32),
                    np.ascontiguousarray(wt, dtype=np.uint32),
                    wood_mat_id,
                    ROLE_UNDERSTORY_WOOD,
                ),
                SubmeshData(
                    np.ascontiguousarray(verts, dtype=np.float32),
                    np.ascontiguousarray(norms, dtype=np.float32),
                    np.ascontiguousarray(uvs, dtype=np.float32),
                    np.ascontiguousarray(tris, dtype=np.uint32),
                    fol_mat_id,
                    ROLE_UNDERSTORY_FOLIAGE,
                ),
            ]

    return [
        SubmeshData(
            np.ascontiguousarray(verts, dtype=np.float32),
            np.ascontiguousarray(norms, dtype=np.float32),
            np.ascontiguousarray(uvs, dtype=np.float32),
            np.ascontiguousarray(tris, dtype=np.uint32),
            fol_mat_id,
            ROLE_UNDERSTORY_FOLIAGE,
        )
    ]


# =============================================================================
# 6. Pak Builder & Asset Pipeline
# =============================================================================

def nearest_pot_capped(val: int, max_dim: int = 1024) -> int:
    p = 1
    while p < val and p < max_dim:
        p <<= 1
    if p > max_dim:
        p = max_dim
    # If closer to half, prefer half for very slight overshoots (e.g. 1030 -> 1024)
    if p > 4 and (val - (p >> 1)) < (p - val) * 0.25:
        p >>= 1
    return max(4, min(max_dim, p))


def load_rgba_texture(color_path: str, opacity_path: Optional[str], max_dim: int = 1024) -> np.ndarray:
    im_c = Image.open(color_path).convert("RGB")
    tw = nearest_pot_capped(im_c.width, max_dim)
    th = nearest_pot_capped(im_c.height, max_dim)
    if (im_c.width, im_c.height) != (tw, th):
        im_c = im_c.resize((tw, th), Image.Resampling.LANCZOS)

    rgb = np.asarray(im_c, dtype=np.uint8)
    if opacity_path and os.path.exists(opacity_path):
        im_o = Image.open(opacity_path).convert("L")
        if (im_o.width, im_o.height) != (tw, th):
            im_o = im_o.resize((tw, th), Image.Resampling.LANCZOS)
        alpha = np.asarray(im_o, dtype=np.uint8)
    else:
        alpha = np.full((th, tw), 255, dtype=np.uint8)

    rgba = np.empty((th, tw, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha
    return np.ascontiguousarray(rgba)


def make_weathered_bark_rgba(bark_rgba: np.ndarray, decay_tier: str) -> np.ndarray:
    """Derives weathered snag/log bark textures from real species bark."""
    im = Image.fromarray(bark_rgba[..., :3], mode="RGB")
    if decay_tier == "grey":
        # Desaturated silver-grey sun-bleached standing snag bark (DC 2-3)
        im = ImageEnhance.Color(im).enhance(0.18)
        im = ImageEnhance.Brightness(im).enhance(1.18)
        im = ImageEnhance.Contrast(im).enhance(1.12)
        arr = np.asarray(im, dtype=np.float32)
        arr[..., 0] *= 0.96
        arr[..., 1] *= 0.97
        arr[..., 2] *= 1.02
    else:
        # Darkened decaying mossy wood for DC 4-5 snags & fallen logs
        im = ImageEnhance.Color(im).enhance(0.35)
        im = ImageEnhance.Brightness(im).enhance(0.74)
        arr = np.asarray(im, dtype=np.float32)
        # Subtle moss green blotches in crevices
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        moss = 0.5 + 0.5 * np.sin(xx * 0.045) * np.cos(yy * 0.035 + np.sin(xx * 0.015) * 3.0)
        moss = np.clip((moss - 0.55) * 2.2, 0.0, 0.55)
        arr[..., 0] = arr[..., 0] * (1.0 - moss) + 62.0 * moss
        arr[..., 1] = arr[..., 1] * (1.0 - moss) + 92.0 * moss
        arr[..., 2] = arr[..., 2] * (1.0 - moss) + 42.0 * moss

    out = np.empty_like(bark_rgba)
    out[..., :3] = np.clip(arr, 0, 255).astype(np.uint8)
    out[..., 3] = 255
    return np.ascontiguousarray(out)


class PakBuilder:
    def __init__(self, lib: ctypes.CDLL, zstd_level: int = 6):
        self.lib = lib
        self.zstd_level = zstd_level
        self.species_list: List[dict] = []
        self.pft_list: List[dict] = []
        self.prototypes: List[dict] = []
        self.submeshes: List[dict] = []
        self.materials: List[dict] = []
        self.textures: List[dict] = []
        self.blobs: List[dict] = []
        self.blob_payloads: List[bytes] = []

        # GPU texture handles for impostor baking (kept alive until bake completes)
        self.tex_gl_handles: Dict[int, int] = {}

    def add_blob(self, raw_bytes: bytes, compress: bool = True) -> int:
        crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
        if compress and len(raw_bytes) > 64:
            comp = zstd_compress(raw_bytes, level=self.zstd_level)
            if len(comp) < len(raw_bytes):
                codec = CODEC_ZSTD
                payload = comp
            else:
                codec = CODEC_NONE
                payload = raw_bytes
        else:
            codec = CODEC_NONE
            payload = raw_bytes
        bid = len(self.blobs)
        self.blobs.append({
            "compressed_size": len(payload),
            "uncompressed_size": len(raw_bytes),
            "codec": codec,
            "crc32": crc,
        })
        self.blob_payloads.append(payload)
        return bid

    def add_bc7_texture(self, name: str, rgba: np.ndarray, is_srgb: bool, usage: int,
                        is_alpha_cutout: bool, alpha_cutoff: float,
                        wrap_repeat: bool, dilate_edges: bool,
                        upload_for_baking: bool = True) -> int:
        h, w = rgba.shape[0], rgba.shape[1]
        assert rgba.shape == (h, w, 4) and rgba.dtype == np.uint8
        # Upper bound for BC7 mipchain (~1.35 * w * h bytes)
        cap = int(w * h * 2 + 4096)
        out_buf = np.empty(cap, dtype=np.uint8)
        mip_cnt = ctypes.c_uint8(0)
        tot_bytes = ctypes.c_uint32(0)

        dilate_mode = (2 if wrap_repeat else 1) if dilate_edges else 0
        rc = self.lib.f3d_gpu_compress_bc7_mipchain(
            rgba.ctypes.data, w, h,
            1 if is_srgb else 0,
            1 if is_alpha_cutout else 0,
            ctypes.c_float(alpha_cutoff),
            dilate_mode,
            out_buf.ctypes.data, cap,
            ctypes.byref(mip_cnt), ctypes.byref(tot_bytes),
        )
        if rc != 0:
            raise RuntimeError(f"BC7 compression failed for {name} ({w}x{h}): rc={rc}")

        raw_mips = bytes(out_buf[: tot_bytes.value])
        bid = self.add_blob(raw_mips, compress=True)
        tid = len(self.textures)
        self.textures.append({
            "blob_id": bid,
            "width": w,
            "height": h,
            "format": TEX_BC7_SRGB if is_srgb else TEX_BC7_UNORM,
            "mip_count": int(mip_cnt.value),
            "usage": usage,
            "flags": TEX_FLAG_WRAP_REPEAT if wrap_repeat else 0,
            "uncompressed_size": int(tot_bytes.value),
            "name": name[:15],
        })
        if upload_for_baking:
            gl_h = self.lib.f3d_gpu_upload_rgba_tex(
                rgba.ctypes.data, w, h, 1 if is_srgb else 0, 1 if wrap_repeat else 0,
                1 if is_alpha_cutout else 0, ctypes.c_float(alpha_cutoff),
            )
            self.tex_gl_handles[tid] = int(gl_h)
        return tid

    def add_material(self, albedo_tex_id: int, base_color=(1.0, 1.0, 1.0, 1.0),
                     alpha_cutoff: float = 0.0, roughness: float = 0.85,
                     translucency: float = 0.0, flags: int = 0) -> int:
        mid = len(self.materials)
        self.materials.append({
            "albedo_tex_id": albedo_tex_id,
            "normal_tex_id": PAK_INVALID_INDEX_U32,
            "base_color": tuple(float(c) for c in base_color),
            "alpha_cutoff": float(alpha_cutoff),
            "roughness": float(roughness),
            "translucency": float(translucency),
            "flags": int(flags),
        })
        return mid

    def pack_lod_submeshes(self, lod_sms: List[SubmeshData], aabb_min: np.ndarray, aabb_max: np.ndarray) -> Tuple[int, int, int, int]:
        sub_start = len(self.submeshes)
        non_empty = [s for s in lod_sms if len(s.verts) > 0 and len(s.tris) > 0]
        if not non_empty:
            return sub_start, 0, 0, 0

        blob_chunks = bytearray()
        pending = []
        tot_v = 0
        tot_t = 0
        for s in non_empty:
            # Align vertex offset to 16 B
            while len(blob_chunks) % 16 != 0:
                blob_chunks.append(0)
            v_off = len(blob_chunks)
            v_bytes, uv_min, uv_max = pack_quantized_vertices(s, aabb_min, aabb_max)
            blob_chunks.extend(v_bytes)

            # Align index offset to 4 B
            while len(blob_chunks) % 4 != 0:
                blob_chunks.append(0)
            i_off = len(blob_chunks)
            nv = len(s.verts)
            nt = len(s.tris)
            if nv <= 65535:
                idx_fmt = IDX_UINT16
                blob_chunks.extend(s.tris.astype("<u2").tobytes())
            else:
                idx_fmt = IDX_UINT32
                blob_chunks.extend(s.tris.astype("<u4").tobytes())

            pending.append((s, v_off, i_off, nv, nt * 3, uv_min, uv_max, idx_fmt))
            tot_v += nv
            tot_t += nt

        bid = self.add_blob(bytes(blob_chunks), compress=True)
        for s, v_off, i_off, nv, ni, uv_min, uv_max, idx_fmt in pending:
            self.submeshes.append({
                "material_id": s.material_id,
                "blob_id": bid,
                "vertex_byte_offset": v_off,
                "index_byte_offset": i_off,
                "vertex_count": nv,
                "index_count": ni,
                "uv_min": (float(uv_min[0]), float(uv_min[1])),
                "uv_max": (float(uv_max[0]), float(uv_max[1])),
                "role": s.role,
                "index_format": idx_fmt,
                "flags": 0,
            })
        return sub_start, len(pending), tot_v, tot_t

    def _make_baker_inputs(self, sms: List[SubmeshData]):
        arr = (BakerSubmeshInput * len(sms))()
        keepalive = []
        for idx, sm in enumerate(sms):
            mat = self.materials[sm.material_id]
            gl_tex = self.tex_gl_handles.get(mat["albedo_tex_id"], 0)
            v = np.ascontiguousarray(sm.verts, dtype=np.float32)
            n = np.ascontiguousarray(sm.normals, dtype=np.float32)
            uv = np.ascontiguousarray(sm.uvs, dtype=np.float32)
            ao = np.ascontiguousarray(sm.ao if sm.ao is not None else np.full(len(v), 255, dtype=np.uint8), dtype=np.uint8)
            t = np.ascontiguousarray(sm.tris, dtype=np.uint32)
            keepalive.extend([v, n, uv, ao, t])

            inp = arr[idx]
            inp.verts = v.ctypes.data
            inp.norms = n.ctypes.data
            inp.uvs = uv.ctypes.data
            inp.ao = ao.ctypes.data
            inp.tris = t.ctypes.data
            inp.nVerts = len(v)
            inp.nTris = len(t)
            inp.glTex = gl_tex
            for c in range(4):
                inp.baseColor[c] = mat["base_color"][c]
            inp.alphaCutoff = mat["alpha_cutoff"]
            inp.isFoliage = 1 if (mat["flags"] & (MAT_IS_FOLIAGE | MAT_IS_UNDERSTORY)) else 0
        return arr, keepalive

    def bake_impostor_for_prototype(self, name: str, lod0_sms: List[SubmeshData],
                                    aabb_min: np.ndarray, aabb_max: np.ndarray,
                                    atlas_size: int, grid_size: int = 8) -> Tuple[dict, np.ndarray, np.ndarray]:
        center = 0.5 * (aabb_min + aabb_max)
        # Compute tight bounding sphere around center
        max_r2 = 0.0
        for sm in lod0_sms:
            if len(sm.verts) > 0:
                d = sm.verts - center
                r2 = float(np.max(np.sum(d * d, axis=1)))
                if r2 > max_r2:
                    max_r2 = r2
        radius = max(0.05, math.sqrt(max_r2) * 1.04)

        arr, _ka = self._make_baker_inputs(lod0_sms)
        sc = (ctypes.c_float * 3)(float(center[0]), float(center[1]), float(center[2]))
        alb = np.empty((atlas_size, atlas_size, 4), dtype=np.uint8)
        nrm = np.empty((atlas_size, atlas_size, 4), dtype=np.uint8)

        rc = self.lib.f3d_gpu_bake_impostor(
            arr, len(lod0_sms), sc, ctypes.c_float(radius),
            atlas_size, grid_size, alb.ctypes.data, nrm.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"Impostor bake failed for {name}: rc={rc}")

        alb_tid = self.add_bc7_texture(
            f"impA_{name[:10]}", alb, is_srgb=True, usage=USAGE_IMPOSTOR_ALBEDO,
            is_alpha_cutout=True, alpha_cutoff=0.45, wrap_repeat=False, dilate_edges=False,
            upload_for_baking=False,
        )
        nrm_tid = self.add_bc7_texture(
            f"impN_{name[:10]}", nrm, is_srgb=False, usage=USAGE_IMPOSTOR_NORMAL,
            is_alpha_cutout=False, alpha_cutoff=0.0, wrap_repeat=False, dilate_edges=False,
            upload_for_baking=False,
        )
        desc = {
            "albedo_alpha_tex_id": alb_tid,
            "normal_depth_tex_id": nrm_tid,
            "grid_size": grid_size,
            "flags": IMPOSTOR_HEMI_OCTAHEDRAL,
            "sphere_center": (float(center[0]), float(center[1]), float(center[2])),
            "sphere_radius": float(radius),
            "depth_range": float(2.0 * radius),
            "alpha_cutoff": 0.45,
        }
        return desc, alb, nrm

    def build_lod2_crown_slices(self, name: str, sp_flags: int,
                                high_res_sms: List[SubmeshData],
                                crown_min: np.ndarray, crown_max: np.ndarray) -> Optional[SubmeshData]:
        if not high_res_sms:
            return None
        arr, _ka = self._make_baker_inputs(high_res_sms)
        cmin_c = (ctypes.c_float * 3)(float(crown_min[0]), float(crown_min[1]), float(crown_min[2]))
        cmax_c = (ctypes.c_float * 3)(float(crown_max[0]), float(crown_max[1]), float(crown_max[2]))
        atlas = np.empty((512, 512, 4), dtype=np.uint8)
        rc = self.lib.f3d_gpu_bake_crown_slices(arr, len(high_res_sms), cmin_c, cmax_c, atlas.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"Crown slice bake failed for {name}: rc={rc}")

        tid = self.add_bc7_texture(
            f"slc_{name[:11]}", atlas, is_srgb=True, usage=USAGE_FOLIAGE,
            is_alpha_cutout=True, alpha_cutoff=0.42, wrap_repeat=False, dilate_edges=False,
            upload_for_baking=False,
        )
        mflags = MAT_IS_FOLIAGE | MAT_ALPHA_TEST | MAT_DOUBLE_SIDED
        if sp_flags & PROTO_DECIDUOUS:
            mflags |= MAT_TINTABLE
        mid = self.add_material(
            albedo_tex_id=tid,
            base_color=(1.0, 1.0, 1.0, 1.0),
            alpha_cutoff=0.42,
            roughness=0.58,
            translucency=0.35,
            flags=mflags,
        )

        cx = 0.5 * float(crown_min[0] + crown_max[0])
        cy = 0.5 * float(crown_min[1] + crown_max[1])
        cz = 0.5 * float(crown_min[2] + crown_max[2])
        crown_h = max(0.2, float(crown_max[1] - crown_min[1]))
        half_w = max(0.1, 0.5 * max(float(crown_max[0] - crown_min[0]), float(crown_max[2] - crown_min[2]))) * 1.03
        half_h = max(0.1, 0.5 * crown_h) * 1.03
        crown_ctr = np.array([cx, cy, cz], dtype=np.float32)

        verts, norms, uvs, tris = [], [], [], []
        def emit_quad(center, right, up, hw, hh, ox, oy, tw, th):
            base = len(verts)
            c_arr = np.asarray(center, dtype=np.float32)
            r_arr = np.asarray(right, dtype=np.float32) * float(hw)
            u_arr = np.asarray(up, dtype=np.float32) * float(hh)
            u0 = (ox + 1.5) / 512.0
            u1 = (ox + tw - 1.5) / 512.0
            v0 = (oy + 1.5) / 512.0
            v1 = (oy + th - 1.5) / 512.0
            corners = [
                c_arr - r_arr - u_arr,
                c_arr + r_arr - u_arr,
                c_arr + r_arr + u_arr,
                c_arr - r_arr + u_arr,
            ]
            c_uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for cp, uv in zip(corners, c_uvs):
                n = cp - crown_ctr
                nl = float(np.linalg.norm(n))
                n = (n / nl) if nl > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                verts.append(cp)
                norms.append(n)
                uvs.append(uv)
            tris.append([base + 0, base + 1, base + 2])
            tris.append([base + 0, base + 2, base + 3])

        # 4 vertical axial slices matching f3d_gpu_bake_crown_slices
        for i in range(4):
            th = i * 0.7853981633974483
            emit_quad(
                (cx, cy, cz),
                (math.cos(th), 0.0, -math.sin(th)),
                (0.0, 1.0, 0.0),
                half_w, half_h,
                i * 128, 0, 128, 256,
            )
        # 2 crossed tilted crown-volume slices matching f3d_gpu_bake_crown_slices
        beta = math.radians(34.0)
        cb = math.cos(beta)
        sb = math.sin(beta)
        tilted_hh = math.sqrt((half_w * cb) ** 2 + (half_h * sb) ** 2) * 1.03
        for k, phi in ((0, math.radians(22.5)), (1, math.radians(112.5))):
            right = (math.cos(phi), 0.0, -math.sin(phi))
            up = (cb * math.sin(phi), sb, cb * math.cos(phi))
            emit_quad((cx, cy, cz), right, up, half_w, tilted_hh, k * 256, 256, 256, 256)

        return SubmeshData(
            np.ascontiguousarray(verts, dtype=np.float32),
            np.ascontiguousarray(norms, dtype=np.float32),
            np.ascontiguousarray(uvs, dtype=np.float32),
            np.ascontiguousarray(tris, dtype=np.uint32),
            material_id=mid,
            role=ROLE_CROWN_SLICE,
        )

    def render_preview_rgb(self, sms: List[SubmeshData], aabb_min: np.ndarray, aabb_max: np.ndarray,
                           size: int = 256, az_deg: float = 35.0, el_deg: float = 12.0) -> np.ndarray:
        center = 0.5 * (aabb_min + aabb_max)
        half = 0.5 * (aabb_max - aabb_min)
        radius = max(0.05, float(np.linalg.norm(half)))
        arr, _ka = self._make_baker_inputs(sms)
        sc = (ctypes.c_float * 3)(float(center[0]), float(center[1]), float(center[2]))
        rgb = np.empty((size, size, 3), dtype=np.uint8)
        self.lib.f3d_gpu_render_preview(
            arr, len(sms), sc, ctypes.c_float(radius),
            ctypes.c_float(az_deg), ctypes.c_float(el_deg),
            size, size, rgb.ctypes.data,
        )
        # OpenGL ReadPixels is bottom-up -> flip vertically for PIL
        return np.ascontiguousarray(rgb[::-1])

    def write_pak(self, out_path: Path) -> dict:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Serialize all metadata tables first
        sp_buf = bytearray()
        for sp in self.species_list:
            sp_buf.extend(S_SPECIES.pack(
                fixed_bytes(sp["code"], 8),
                fixed_bytes(sp["name"], 32),
                sp["species_id"], sp["flags"],
                sp["living_proto_start"], sp["living_proto_count"],
                sp["dead_standing_proto_start"], sp["dead_standing_proto_count"],
                sp["dead_lying_proto_start"], sp["dead_lying_proto_count"],
                sp["autumn_tint_rgb"][0], sp["autumn_tint_rgb"][1], sp["autumn_tint_rgb"][2],
                b"\x00" * 5,
            ))

        pft_buf = bytearray()
        for pft in self.pft_list:
            pids = list(pft["prototype_ids"]) + [PAK_INVALID_INDEX_U16] * (PAK_MAX_PFT_SIZE_STATES - len(pft["prototype_ids"]))
            hts = list(pft["size_state_heights"]) + [0.0] * (PAK_MAX_PFT_SIZE_STATES - len(pft["size_state_heights"]))
            gt = pft["ground_tint_rgba"]
            pft_buf.extend(S_PFT.pack(
                pft["pft_id"], pft["growth_form"], pft["num_size_states"],
                fixed_bytes(pft["code"], 16), fixed_bytes(pft["name"], 32),
                *pids[:8], *hts[:8],
                float(pft["density_per_m2"]), float(pft["max_render_dist"]),
                gt[0], gt[1], gt[2], gt[3],
                int(pft["flags"]), 0, 0, 0,
            ))

        proto_buf = bytearray()
        for pr in self.prototypes:
            lods_flat = []
            for lr in pr["lods"]:
                lods_flat.extend([lr[0], lr[1], lr[2], lr[3]])
            imp = pr["impostor"]
            proto_buf.extend(S_PROTOTYPE.pack(
                fixed_bytes(pr["name"], 48),
                fixed_bytes(pr["species_code"], 8),
                pr["prototype_id"], pr["species_id"], pr["pft_id"], pr["variant_flags"],
                pr["category"], pr["decay_class"], pr["size_state"], pr["lod_count"],
                float(pr["nominal_height"]), float(pr["crown_radius"]),
                float(pr["crown_base_height"]), float(pr["dbh_cm"]),
                float(pr["aabb_min"][0]), float(pr["aabb_min"][1]), float(pr["aabb_min"][2]),
                float(pr["aabb_max"][0]), float(pr["aabb_max"][1]), float(pr["aabb_max"][2]),
                float(pr["lod_distances"][0]), float(pr["lod_distances"][1]),
                float(pr["lod_distances"][2]), float(pr["lod_distances"][3]),
                *lods_flat,
                imp["albedo_alpha_tex_id"], imp["normal_depth_tex_id"],
                imp["grid_size"], imp["flags"],
                imp["sphere_center"][0], imp["sphere_center"][1], imp["sphere_center"][2],
                imp["sphere_radius"], imp["depth_range"], imp["alpha_cutoff"],
                0, 0, 0,
                0, 0, 0, 0, 0,
            ))

        sub_buf = bytearray()
        for sm in self.submeshes:
            sub_buf.extend(S_SUBMESH.pack(
                sm["material_id"], sm["blob_id"],
                sm["vertex_byte_offset"], sm["index_byte_offset"],
                sm["vertex_count"], sm["index_count"],
                sm["uv_min"][0], sm["uv_min"][1], sm["uv_max"][0], sm["uv_max"][1],
                sm["role"], sm["index_format"], sm["flags"], 0,
            ))

        mat_buf = bytearray()
        for m in self.materials:
            bc = m["base_color"]
            mat_buf.extend(S_MATERIAL.pack(
                m["albedo_tex_id"], m["normal_tex_id"],
                bc[0], bc[1], bc[2], bc[3],
                m["alpha_cutoff"], m["roughness"], m["translucency"],
                m["flags"], 0, 0,
            ))

        tex_buf = bytearray()
        for tx in self.textures:
            tex_buf.extend(S_TEXTURE.pack(
                tx["blob_id"], tx["width"], tx["height"],
                tx["format"], tx["mip_count"], tx["usage"], tx["flags"],
                tx["uncompressed_size"], fixed_bytes(tx["name"], 16),
            ))

        # Compute table offsets (each aligned to 16 bytes)
        def align16(x: int) -> int:
            return (x + 15) & ~15

        off = align16(S_HEADER.size)
        species_offset = off; off = align16(off + len(sp_buf))
        pft_offset = off; off = align16(off + len(pft_buf))
        prototype_offset = off; off = align16(off + len(proto_buf))
        submesh_offset = off; off = align16(off + len(sub_buf))
        material_offset = off; off = align16(off + len(mat_buf))
        texture_offset = off; off = align16(off + len(tex_buf))
        blob_offset = off; off = align16(off + len(self.blobs) * S_BLOB.size)
        data_offset = off

        # Assign exact file offsets to blobs (aligned to 16 B for fast mmap/SIMD reads)
        blob_buf = bytearray()
        cur = data_offset
        for b in self.blobs:
            cur = align16(cur)
            b["file_offset"] = cur
            blob_buf.extend(S_BLOB.pack(
                cur, b["compressed_size"], b["uncompressed_size"],
                b["codec"], 0, 0, 0, b["crc32"],
            ))
            cur += b["compressed_size"]
        total_size = cur

        # Checksum over concatenated metadata tables in canonical order
        h = fnv1a64(bytes(sp_buf))
        h = fnv1a64(bytes(pft_buf), h)
        h = fnv1a64(bytes(proto_buf), h)
        h = fnv1a64(bytes(sub_buf), h)
        h = fnv1a64(bytes(mat_buf), h)
        h = fnv1a64(bytes(tex_buf), h)
        h = fnv1a64(bytes(blob_buf), h)

        hdr_flags = (
            PAK_FLAG_ZSTD_BLOBS
            | PAK_FLAG_HAS_DEADWOOD
            | PAK_FLAG_HAS_UNDERSTORY
            | PAK_FLAG_HAS_SAPLINGS
            | PAK_FLAG_BC7_TEXTURES
        )
        header_bytes = S_HEADER.pack(
            PAK_MAGIC, PAK_VERSION_MAJOR, PAK_VERSION_MINOR, S_HEADER.size, hdr_flags,
            len(self.species_list), len(self.pft_list), len(self.prototypes), len(self.submeshes),
            len(self.materials), len(self.textures), len(self.blobs), 0,
            species_offset, pft_offset, prototype_offset, submesh_offset,
            material_offset, texture_offset, blob_offset, data_offset,
            total_size, h,
        )

        with open(out_path, "wb") as f:
            def write_at(offset: int, data: bytes):
                pos = f.tell()
                if offset > pos:
                    f.write(b"\x00" * (offset - pos))
                f.write(data)

            write_at(0, header_bytes)
            write_at(species_offset, sp_buf)
            write_at(pft_offset, pft_buf)
            write_at(prototype_offset, proto_buf)
            write_at(submesh_offset, sub_buf)
            write_at(material_offset, mat_buf)
            write_at(texture_offset, tex_buf)
            write_at(blob_offset, blob_buf)
            for b, payload in zip(self.blobs, self.blob_payloads):
                write_at(b["file_offset"], payload)

        actual_size = out_path.stat().st_size
        assert actual_size == total_size, f"Size mismatch: {actual_size} != {total_size}"
        return {
            "path": str(out_path),
            "total_bytes": actual_size,
            "species": len(self.species_list),
            "pfts": len(self.pft_list),
            "prototypes": len(self.prototypes),
            "submeshes": len(self.submeshes),
            "materials": len(self.materials),
            "textures": len(self.textures),
            "blobs": len(self.blobs),
        }

    def cleanup_gpu_textures(self):
        for gl_h in self.tex_gl_handles.values():
            self.lib.f3d_gpu_delete_tex(gl_h)
        self.tex_gl_handles.clear()


# =============================================================================
# 7. Main Baking Orchestrator
# =============================================================================

def bake_all(species_dir: Path, output_path: Path, preview_dir: Optional[Path],
             limit: int = 0, zstd_level: int = 6, impostor_size: int = 1024,
             sapling_impostor_size: int = 512) -> dict:
    t_start = time.perf_counter()
    lib = load_native_lib()
    if lib.f3d_gpu_init() != 0:
        raise RuntimeError("Failed to initialize headless OpenGL 4.5 EGL context")

    builder = PakBuilder(lib, zstd_level=zstd_level)
    try:
        species_json_path = species_dir / "Species.json"
        with open(species_json_path, "r", encoding="utf-8") as f:
            imports: List[str] = json.load(f)["Import"]
        if limit > 0:
            imports = imports[:limit]

        # 1. Material & texture cache keyed by (abs_color_path, abs_opacity_path, is_wood, wrap_repeat)
        mat_cache: Dict[Tuple[str, str, bool, bool], int] = {}
        mat_op45: Dict[int, float] = {}
        bark_rgba_by_species: Dict[str, np.ndarray] = {}
        bark_tex_id_by_species: Dict[str, int] = {}

        def get_or_create_material(sp_dir: Path, sp_name: str, mat_dict: dict, is_wood: bool,
                                   wrap_repeat: bool) -> int:
            cm = mat_dict.get("ColorMap", "")
            om = mat_dict.get("OpacityMap", "")
            c_path = str((sp_dir / cm).resolve()) if cm else ""
            o_path = str((sp_dir / om).resolve()) if om else ""
            key = (c_path, o_path, is_wood, wrap_repeat)
            if key in mat_cache:
                return mat_cache[key]

            rgba = load_rgba_texture(c_path, o_path if o_path else None, max_dim=1024)
            if is_wood and sp_name not in bark_rgba_by_species:
                bark_rgba_by_species[sp_name] = rgba

            sp_flags = SPECIES_CATALOG.get(sp_name, ("unkn", 0, (128, 128, 128)))[1]
            tname = Path(cm).stem[:15] if cm else f"mat_{len(mat_cache)}"
            tid = builder.add_bc7_texture(
                tname, rgba, is_srgb=True,
                usage=USAGE_BARK if is_wood else USAGE_FOLIAGE,
                is_alpha_cutout=not is_wood, alpha_cutoff=0.0 if is_wood else 0.45,
                wrap_repeat=wrap_repeat, dilate_edges=not is_wood,
                upload_for_baking=True,
            )
            if is_wood and sp_name not in bark_tex_id_by_species:
                bark_tex_id_by_species[sp_name] = tid
            mflags = MAT_IS_WOOD if is_wood else (MAT_IS_FOLIAGE | MAT_ALPHA_TEST | MAT_DOUBLE_SIDED)
            if not is_wood and (sp_flags & PROTO_DECIDUOUS):
                mflags |= MAT_TINTABLE
            mid = builder.add_material(
                albedo_tex_id=tid,
                base_color=(1.0, 1.0, 1.0, 1.0),
                alpha_cutoff=0.0 if is_wood else 0.45,
                roughness=0.88 if is_wood else 0.55,
                translucency=0.0 if is_wood else 0.42,
                flags=mflags,
            )
            mat_cache[key] = mid
            mat_op45[mid] = 1.0 if is_wood else float((rgba[:, :, 3] > 115).mean())
            return mid

        # 2. Group imports by species in canonical order
        species_names_present = []
        for rel in imports:
            sp = rel.split("/")[0]
            if sp not in species_names_present:
                species_names_present.append(sp)
        species_name_to_id = {name: idx for idx, name in enumerate(species_names_present)}

        for sp_name in species_names_present:
            code, sp_flags, autumn_rgb = SPECIES_CATALOG.get(sp_name, (sp_name[:4].lower(), PROTO_BROADLEAF, (190, 140, 45)))
            builder.species_list.append({
                "code": code,
                "name": sp_name,
                "species_id": species_name_to_id[sp_name],
                "flags": sp_flags,
                "living_proto_start": 0,
                "living_proto_count": 0,
                "dead_standing_proto_start": 0,
                "dead_standing_proto_count": 0,
                "dead_lying_proto_start": 0,
                "dead_lying_proto_count": 0,
                "autumn_tint_rgb": autumn_rgb,
            })

        # Keep donor wood submeshes for generating real standing snag archetypes
        donor_wood: Dict[str, SubmeshData] = {}
        preview_rows = []
        preview_targets = {
            "PiceaAbies_25_0m", "PinusSylvestris_23_4m", "FagusSylvatica_28_9m",
            "LarixDecidua_30_1m", "LarixDecidua_29_3m-o", "PiceaAbies_1_6m", "FagusSylvatica_1_3m",
        }

        raw_tris_total = 0
        dedup_removed_total = 0
        lod_tris_totals = [0, 0, 0]

        # 3. Bake all living prototypes (Trees >= 4 m and Saplings < 4 m)
        print(f"[bake] Processing {len(imports)} ModelSpecies prototypes...")
        for idx_imp, rel in enumerate(imports):
            json_path = species_dir / rel
            sp_dir = json_path.parent
            sp_name = rel.split("/")[0]
            sp_id = species_name_to_id[sp_name]
            sp_code, sp_flags, _ = SPECIES_CATALOG.get(sp_name, (sp_name[:4].lower(), PROTO_BROADLEAF, (190, 140, 45)))

            with open(json_path, "r", encoding="utf-8") as f:
                obj = json.load(f)["Objects"][0]
            proto_name = obj["Name"]
            is_open = proto_name.endswith("-o")

            # Deduplicate coplanar repeated .serialized files (exact match with tree_viewer.py)
            seen_files = set()
            raw_wood: List[SubmeshData] = []
            raw_foliage: List[SubmeshData] = []
            for d in obj["Definition"]:
                sf = d["File"]
                if sf in seen_files:
                    dedup_removed_total += 1
                    continue
                seen_files.add(sf)
                ser_path = sp_dir / sf
                if not ser_path.exists():
                    continue
                md = read_serialized(str(ser_path))
                if len(md["verts"]) == 0 or len(md["tris"]) == 0:
                    continue
                raw_tris_total += len(md["tris"])
                mat_d = d.get("Material", {})
                is_wood = not mat_d.get("OpacityMap")
                uv = md["uvs"]
                # Skip microscopic constant-UV Blender emitter-marker submeshes (TheGrove*Twigs)
                if not is_wood and float(uv.max() - uv.min()) < 1e-4:
                    v_arr, t_arr = md["verts"], md["tris"]
                    sample_t = t_arr[: min(len(t_arr), 1024)]
                    areas = 0.5 * np.linalg.norm(
                        np.cross(v_arr[sample_t[:, 1]] - v_arr[sample_t[:, 0]],
                                 v_arr[sample_t[:, 2]] - v_arr[sample_t[:, 0]]), axis=1
                    )
                    if float(np.median(areas)) < 1e-4:
                        continue
                # Conifer .serialized foliage cards use wrapped UVs (e.g. u in [-0.45, 0.45],
                # v in [-1, 0.47] or [1, 2]) requiring GL_REPEAT; broadleaf cards in [0, 1] clamp.
                needs_repeat = is_wood or (float(uv.min()) < -0.005) or (float(uv.max()) > 1.005)
                mid = get_or_create_material(sp_dir, sp_name, mat_d, is_wood, wrap_repeat=needs_repeat)
                sm = SubmeshData(
                    md["verts"], md["normals"], md["uvs"], md["tris"],
                    material_id=mid,
                    role=ROLE_WOOD_TRUNK if is_wood else ROLE_FOLIAGE,
                )
                if is_wood:
                    raw_wood.append(sm)
                else:
                    raw_foliage.append(sm)

            # Merge raw submeshes sharing the exact same (material_id, role) to minimize
            # runtime draw calls and improve crown-wide foliage stratification.
            def merge_by_material(sms: List[SubmeshData]) -> List[SubmeshData]:
                groups: Dict[Tuple[int, int], List[SubmeshData]] = {}
                for s in sms:
                    groups.setdefault((s.material_id, s.role), []).append(s)
                merged = []
                for (mid, role), lst in groups.items():
                    if len(lst) == 1:
                        merged.append(lst[0])
                        continue
                    vs, ns, uvs_l, ts = [], [], [], []
                    voff = 0
                    for s in lst:
                        vs.append(s.verts); ns.append(s.normals); uvs_l.append(s.uvs)
                        ts.append(s.tris + voff)
                        voff += len(s.verts)
                    merged.append(SubmeshData(
                        np.ascontiguousarray(np.vstack(vs), dtype=np.float32),
                        np.ascontiguousarray(np.vstack(ns), dtype=np.float32),
                        np.ascontiguousarray(np.vstack(uvs_l), dtype=np.float32),
                        np.ascontiguousarray(np.vstack(ts), dtype=np.uint32),
                        mid, role,
                    ))
                return merged

            raw_wood = merge_by_material(raw_wood)
            raw_foliage = merge_by_material(raw_foliage)

            all_raw = raw_wood + raw_foliage
            if not all_raw:
                continue

            # Shift base to Y = 0 and measure real tree metrics
            all_v = np.vstack([s.verts for s in all_raw])
            y_min_raw = float(all_v[:, 1].min())
            if abs(y_min_raw) > 1e-4:
                for s in all_raw:
                    s.verts = np.ascontiguousarray(s.verts.copy())
                    s.verts[:, 1] -= y_min_raw
                all_v = np.vstack([s.verts for s in all_raw])

            aabb_min = all_v.min(axis=0).astype(np.float32)
            aabb_max = all_v.max(axis=0).astype(np.float32)
            height = float(max(0.05, aabb_max[1] - aabb_min[1]))

            if raw_foliage:
                fol_v = np.vstack([s.verts for s in raw_foliage])
                crown_r = float(np.percentile(np.sqrt(fol_v[:, 0] ** 2 + fol_v[:, 2] ** 2), 95))
                crown_base = float(np.percentile(fol_v[:, 1], 5))
            else:
                crown_r = float(np.percentile(np.sqrt(all_v[:, 0] ** 2 + all_v[:, 2] ** 2), 95))
                crown_base = height * 0.25

            # Measure DBH at 1.3 m (or 20% height for small saplings)
            dbh_cm = max(0.5, height * 1.4)
            if raw_wood:
                wv = np.vstack([s.verts for s in raw_wood])
                bh = 1.3 if height >= 2.0 else max(0.05, 0.2 * height)
                band = np.abs(wv[:, 1] - bh) <= max(0.08, 0.04 * height)
                if np.count_nonzero(band) >= 6:
                    bv = wv[band]
                    cx, cz = float(np.median(bv[:, 0])), float(np.median(bv[:, 2]))
                    rr = np.sqrt((bv[:, 0] - cx) ** 2 + (bv[:, 2] - cz) ** 2)
                    # Filter to core stem radius (lower half of distances avoids nearby branches)
                    dbh_cm = float(np.clip(2.0 * np.percentile(rr, 45) * 100.0, 0.5, 160.0))

            # Stash donor wood meshes for standing snag generation
            if proto_name in ("PiceaAbies_25_0m", "PiceaAbies_12_4m", "FagusSylvatica_28_9m", "QuercusPetrae_15_0m"):
                if raw_wood:
                    donor_wood[proto_name] = raw_wood[0]

            is_sapling = height < 4.0
            cat = CAT_SAPLING if is_sapling else CAT_TREE

            # Adaptive triangle budgets per LOD
            if is_sapling:
                wood_b0, fol_b0 = 7500, 8000
                wood_b1, fol_b1 = 800, 1400
                wood_b2 = 65
                imp_sz = sapling_impostor_size
                cull_d = max(180.0, height * 280.0)
                lod_dists = (max(14.0, height * 8.0), max(45.0, height * 26.0), max(110.0, height * 70.0), cull_d)
            else:
                wood_b0, fol_b0 = 26000, 21000
                wood_b1, fol_b1 = 2400, 4800
                wood_b2 = 140
                imp_sz = impostor_size
                lod_dists = (40.0, 150.0, 450.0, 25000.0)

            # Build LOD 0, LOD 1 (both directly from raw_foliage — no triple-chained card scaling!),
            # and GPU-baked 6-slice 3D crown billboard cloud for LOD 2.
            def split_budget(sms: List[SubmeshData], total_budget: int) -> List[int]:
                tot = sum(len(s.tris) for s in sms)
                if tot == 0:
                    return [0] * len(sms)
                return [max(24, int(round(total_budget * len(s.tris) / tot))) for s in sms]

            lod0_wood = [decimate_wood(lib, sm, bud) for sm, bud in zip(raw_wood, split_budget(raw_wood, wood_b0))]
            lod0_fol = [decimate_foliage(lib, sm, bud, max_scale=3.2) for sm, bud in zip(raw_foliage, split_budget(raw_foliage, fol_b0))]
            lod0: List[SubmeshData] = lod0_wood + lod0_fol

            lod1_wood = [decimate_wood(lib, sm, bud) for sm, bud in zip(raw_wood, split_budget(raw_wood, wood_b1))]
            lod1_fol = [decimate_foliage(lib, sm, bud, max_scale=2.85) for sm, bud in zip(raw_foliage, split_budget(raw_foliage, fol_b1))]
            lod1: List[SubmeshData] = lod1_wood + lod1_fol

            # Measure raw wood vs effective (alpha-weighted) foliage surface area
            def submesh_area(sm: SubmeshData) -> float:
                if len(sm.tris) == 0:
                    return 0.0
                v, t = sm.verts, sm.tris
                return float(0.5 * np.linalg.norm(
                    np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1
                ).sum())

            raw_wood_area = sum(submesh_area(s) for s in raw_wood)
            eff_fol_area = sum(submesh_area(s) * mat_op45.get(s.material_id, 0.35) for s in raw_foliage)

            # Build foliage-only high-detail source (shared by LOD 2 crown slices and LOD 3 impostors)
            raw_fol_t = sum(len(s.tris) for s in raw_foliage)
            if raw_fol_t <= 180000:
                imp_fol_src: List[SubmeshData] = [
                    SubmeshData(s.verts.copy(), s.normals.copy(), s.uvs.copy(), s.tris.copy(), s.material_id, s.role)
                    for s in raw_foliage
                ]
            else:
                imp_fol_src = [
                    decimate_foliage(lib, sm, bud, max_scale=3.0)
                    for sm, bud in zip(raw_foliage, split_budget(raw_foliage, 160000))
                ]

            if (not is_sapling) and raw_wood_area > 1.0 and eff_fol_area < 0.55 * raw_wood_area and imp_fol_src:
                boost = min(1.85, max(1.0, math.sqrt(0.65 * raw_wood_area / max(eff_fol_area, 1e-3))))
                max_card_r = min(0.55, max(0.18, height * 0.025))
                imp_fol_src = [scale_foliage_cards(lib, s, boost, max_card_r) for s in imp_fol_src]

            # LOD 3 impostor uses clean lod1_wood scaffold + full foliage (never 145k opaque grey twigs)
            imp_src: List[SubmeshData] = list(lod1_wood) + list(imp_fol_src)
            for s in imp_src:
                if s.ao is None:
                    compute_ao_wind(lib, s, aabb_min, aabb_max, is_lying=False)

            lod2_wood = [decimate_wood(lib, sm, bud) for sm, bud in zip(raw_wood, split_budget(raw_wood, wood_b2))]
            lod2: List[SubmeshData] = list(lod2_wood)
            if raw_foliage and imp_fol_src:
                fol_all = np.vstack([s.verts for s in raw_foliage if len(s.verts) > 0])
                y0 = float(fol_all[:, 1].min())
                y_p5 = float(np.percentile(fol_all[:, 1], 5))
                y_hi = float(fol_all[:, 1].max())
                if (y_p5 - y0) > 0.15 * height:
                    y_lo = max(y0, y_p5 - 0.08 * max(0.5, y_hi - y_p5))
                else:
                    y_lo = float(np.percentile(fol_all[:, 1], 1))
                crown_v = fol_all[fol_all[:, 1] >= y_lo - 0.05]
                if len(crown_v) < 12:
                    crown_v = fol_all
                crown_min = np.array([np.percentile(crown_v[:, 0], 0.5), y_lo, np.percentile(crown_v[:, 2], 0.5)], dtype=np.float32)
                crown_max = np.array([np.percentile(crown_v[:, 0], 99.5), y_hi, np.percentile(crown_v[:, 2], 99.5)], dtype=np.float32)
                slice_sm = builder.build_lod2_crown_slices(proto_name, sp_flags, imp_fol_src, crown_min, crown_max)
                if slice_sm is not None:
                    lod2.append(slice_sm)

            # Expand prototype AABB slightly to encompass scaled LOD0/1/2 vertices cleanly
            all_lod_v = [s.verts for lst in (lod0, lod1, lod2) for s in lst if len(s.verts) > 0]
            if all_lod_v:
                merged_v = np.vstack(all_lod_v)
                aabb_min = np.minimum(aabb_min, merged_v.min(axis=0).astype(np.float32))
                aabb_max = np.maximum(aabb_max, merged_v.max(axis=0).astype(np.float32))

            for lst in (lod0, lod1, lod2):
                for s in lst:
                    compute_ao_wind(lib, s, aabb_min, aabb_max, is_lying=False)
                    # Crown slice textures already bake kImpostorFS aoShade; keep vertex AO = 1.0 to avoid double-darkening
                    if s.role == ROLE_CROWN_SLICE and s.ao is not None:
                        s.ao[:] = 255

            r0 = builder.pack_lod_submeshes(lod0, aabb_min, aabb_max)
            r1 = builder.pack_lod_submeshes(lod1, aabb_min, aabb_max)
            r2 = builder.pack_lod_submeshes(lod2, aabb_min, aabb_max)
            lod_tris_totals[0] += r0[3]
            lod_tris_totals[1] += r1[3]
            lod_tris_totals[2] += r2[3]

            # Bake LOD 3 8x8 hemisphere octahedral impostor from the same high-detail source
            imp_desc, alb_img, nrm_img = builder.bake_impostor_for_prototype(
                proto_name, imp_src, aabb_min, aabb_max, atlas_size=imp_sz, grid_size=8
            )

            vflags = sp_flags | PROTO_HAS_IMPOSTOR
            if is_open:
                vflags |= PROTO_OPEN_CANOPY
            if is_sapling:
                vflags |= PROTO_SHALLOW_CULL

            pid = len(builder.prototypes)
            sp_rec = builder.species_list[sp_id]
            if sp_rec["living_proto_count"] == 0:
                sp_rec["living_proto_start"] = pid
            sp_rec["living_proto_count"] += 1

            builder.prototypes.append({
                "name": proto_name,
                "species_code": sp_code,
                "prototype_id": pid,
                "species_id": sp_id,
                "pft_id": PAK_INVALID_INDEX_U16,
                "variant_flags": vflags,
                "category": cat,
                "decay_class": 0,
                "size_state": 0,
                "lod_count": 4,
                "nominal_height": height,
                "crown_radius": crown_r,
                "crown_base_height": crown_base,
                "dbh_cm": dbh_cm,
                "aabb_min": aabb_min,
                "aabb_max": aabb_max,
                "lod_distances": lod_dists,
                "lods": [r0, r1, r2, (0, 0, 4, 2)],
                "impostor": imp_desc,
            })

            if preview_dir is not None and proto_name in preview_targets:
                p0 = builder.render_preview_rgb(lod0, aabb_min, aabb_max, 256)
                p1 = builder.render_preview_rgb(lod1, aabb_min, aabb_max, 256)
                p2 = builder.render_preview_rgb(lod2, aabb_min, aabb_max, 256)
                # Resize impostor albedo & normal atlases to 256x256 for contact sheet
                pa = np.asarray(Image.fromarray(alb_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                pn = np.asarray(Image.fromarray(nrm_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                preview_rows.append((f"{proto_name} (L0:{r0[3]}t L1:{r1[3]}t L2:{r2[3]}t)", [p0, p1, p2, pa, pn]))

            if (idx_imp + 1) % 15 == 0 or (idx_imp + 1) == len(imports):
                print(
                    f"  [{idx_imp + 1:3d}/{len(imports)}] {proto_name:28s} "
                    f"cat={'SAP' if is_sapling else 'TRE'} h={height:5.1f}m "
                    f"L0={r0[3]:5d}t L1={r1[3]:4d}t L2={r2[3]:3d}t imp={imp_sz}"
                )

        # 4. Create weathered deadwood bark materials (Conifer & Broadleaf x Fresh / Grey / Mossy)
        print("[bake] Synthesizing standing snags & lying deadwood logs (decay classes 1..5)...")
        fallback_bark = next(iter(bark_rgba_by_species.values()))
        fallback_bark_tid = next(iter(bark_tex_id_by_species.values()))
        conif_bark_src = bark_rgba_by_species.get("PiceaAbies", fallback_bark)
        broad_bark_src = bark_rgba_by_species.get("FagusSylvatica", fallback_bark)
        conif_bark_tid = bark_tex_id_by_species.get("PiceaAbies", fallback_bark_tid)
        broad_bark_tid = bark_tex_id_by_species.get("FagusSylvatica", fallback_bark_tid)

        dead_mats: Dict[Tuple[str, str], int] = {}
        for clade, src_rgba, fresh_tid in (("conif", conif_bark_src, conif_bark_tid), ("broad", broad_bark_src, broad_bark_tid)):
            for tier in ("fresh", "grey", "mossy"):
                if tier == "fresh":
                    tid = fresh_tid
                else:
                    rgba = make_weathered_bark_rgba(src_rgba, tier)
                    tid = builder.add_bc7_texture(
                        f"dw_{clade}_{tier}"[:15], rgba, is_srgb=True, usage=USAGE_BARK,
                        is_alpha_cutout=False, alpha_cutoff=0.0, wrap_repeat=True, dilate_edges=False,
                        upload_for_baking=True,
                    )
                dead_mats[(clade, tier)] = builder.add_material(
                    albedo_tex_id=tid, base_color=(1.0, 1.0, 1.0, 1.0),
                    alpha_cutoff=0.0, roughness=0.92, translucency=0.0, flags=MAT_IS_WOOD,
                )

        def pick_donor(preferred_keys: List[str]) -> Optional[SubmeshData]:
            for k in preferred_keys:
                if k in donor_wood:
                    return donor_wood[k]
            return next(iter(donor_wood.values()), None)

        conif_donor_tall = pick_donor(["PiceaAbies_25_0m", "PiceaAbies_12_4m"])
        conif_donor_mid = pick_donor(["PiceaAbies_12_4m", "PiceaAbies_25_0m"])
        broad_donor_tall = pick_donor(["FagusSylvatica_28_9m", "QuercusPetrae_15_0m"])
        broad_donor_mid = pick_donor(["QuercusPetrae_15_0m", "FagusSylvatica_28_9m"])

        # Fallback procedural standing trunk if --limit skipped donor trees
        def make_fallback_trunk(h_m: float, r_m: float, mat_id: int) -> SubmeshData:
            log_sm = build_lying_log_mesh(h_m, r_m, 2, mat_id, False, 101)[0]
            # Rotate +X -> +Y
            v = log_sm.verts.copy()
            v[:, 0], v[:, 1] = -v[:, 1] + r_m, v[:, 0]
            n = log_sm.normals.copy()
            n[:, 0], n[:, 1] = -n[:, 1], n[:, 0]
            return SubmeshData(np.ascontiguousarray(v), np.ascontiguousarray(n), log_sm.uvs, log_sm.tris, mat_id, ROLE_WOOD_TRUNK)

        # Standing snag definitions: (name, clade, dc, snap_frac, radial_keep, donor_kind)
        snag_specs = [
            ("Snag_Conifer_DC1_25m",   "conif", 1, 1.00, 1.00, "tall"),
            ("Snag_Conifer_DC2_25m",   "conif", 2, 0.96, 0.65, "tall"),
            ("Snag_Conifer_DC3_16m",   "conif", 3, 0.66, 0.42, "tall"),
            ("Snag_Conifer_DC4_10m",   "conif", 4, 0.42, 0.28, "tall"),
            ("Snag_Conifer_DC5_4m",    "conif", 5, 0.14, 0.22, "tall"),
            ("Snag_Conifer_DC2_12m",   "conif", 2, 0.95, 0.70, "mid"),
            ("Snag_Broadleaf_DC1_28m", "broad", 1, 1.00, 1.00, "tall"),
            ("Snag_Broadleaf_DC2_24m", "broad", 2, 0.92, 0.72, "tall"),
            ("Snag_Broadleaf_DC3_15m", "broad", 3, 0.62, 0.48, "tall"),
            ("Snag_Broadleaf_DC4_9m",  "broad", 4, 0.38, 0.30, "tall"),
            ("Snag_Broadleaf_DC5_3m",  "broad", 5, 0.09, 0.22, "tall"),
            ("Snag_Broadleaf_DC2_15m", "broad", 2, 0.92, 0.72, "mid"),
        ]

        conif_snag_start = len(builder.prototypes)
        conif_snag_cnt = 0
        broad_snag_start = 0
        broad_snag_cnt = 0

        for s_idx, (sname, clade, dc, snap_f, rad_k, dkind) in enumerate(snag_specs):
            tier = "fresh" if dc == 1 else ("grey" if dc <= 3 else "mossy")
            mat_id = dead_mats[(clade, tier)]
            donor = (conif_donor_tall if dkind == "tall" else conif_donor_mid) if clade == "conif" else (broad_donor_tall if dkind == "tall" else broad_donor_mid)
            if donor is None:
                donor = make_fallback_trunk(22.0 if dkind == "tall" else 12.0, 0.24, mat_id)

            raw_snag = make_broken_snag_from_wood(donor, snap_f, rad_k, mat_id, seed=700 + s_idx)
            aabb_min = raw_snag.verts.min(axis=0).astype(np.float32)
            aabb_max = raw_snag.verts.max(axis=0).astype(np.float32)
            h_snag = float(max(0.5, aabb_max[1] - aabb_min[1]))
            r_snag = float(np.percentile(np.sqrt(raw_snag.verts[:, 0] ** 2 + raw_snag.verts[:, 2] ** 2), 95))

            lod0 = [decimate_wood(lib, raw_snag, 14000 if h_snag >= 6.0 else 3000)]
            lod1 = [decimate_wood(lib, raw_snag, 2200 if h_snag >= 6.0 else 500)]
            lod2 = [decimate_wood(lib, raw_snag, 120 if h_snag >= 6.0 else 64)]

            all_v = np.vstack([s.verts for lst in (lod0, lod1, lod2) for s in lst if len(s.verts) > 0])
            aabb_min = np.minimum(aabb_min, all_v.min(axis=0).astype(np.float32))
            aabb_max = np.maximum(aabb_max, all_v.max(axis=0).astype(np.float32))
            for lst in (lod0, lod1, lod2):
                for s in lst:
                    compute_ao_wind(lib, s, aabb_min, aabb_max, is_lying=False)

            r0 = builder.pack_lod_submeshes(lod0, aabb_min, aabb_max)
            r1 = builder.pack_lod_submeshes(lod1, aabb_min, aabb_max)
            r2 = builder.pack_lod_submeshes(lod2, aabb_min, aabb_max)
            lod_tris_totals[0] += r0[3]; lod_tris_totals[1] += r1[3]; lod_tris_totals[2] += r2[3]

            imp_sz = impostor_size if h_snag >= 8.0 else sapling_impostor_size
            imp_desc, alb_img, nrm_img = builder.bake_impostor_for_prototype(sname, lod0, aabb_min, aabb_max, atlas_size=imp_sz, grid_size=8)

            vflags = (PROTO_CONIFER if clade == "conif" else PROTO_BROADLEAF) | PROTO_HAS_IMPOSTOR
            if snap_f < 0.90:
                vflags |= PROTO_BROKEN_TOP
            if h_snag < 5.0:
                vflags |= PROTO_SHALLOW_CULL

            pid = len(builder.prototypes)
            if clade == "conif":
                conif_snag_cnt += 1
            else:
                if broad_snag_cnt == 0:
                    broad_snag_start = pid
                broad_snag_cnt += 1

            builder.prototypes.append({
                "name": sname,
                "species_code": "conif" if clade == "conif" else "broad",
                "prototype_id": pid,
                "species_id": PAK_INVALID_INDEX_U16,
                "pft_id": PAK_INVALID_INDEX_U16,
                "variant_flags": vflags,
                "category": CAT_DEAD_STANDING,
                "decay_class": dc,
                "size_state": 0,
                "lod_count": 4,
                "nominal_height": h_snag,
                "crown_radius": r_snag,
                "crown_base_height": 0.0,
                "dbh_cm": max(10.0, h_snag * 1.6),
                "aabb_min": aabb_min,
                "aabb_max": aabb_max,
                "lod_distances": (40.0, 150.0, 450.0, 25000.0 if h_snag >= 5.0 else 800.0),
                "lods": [r0, r1, r2, (0, 0, 4, 2)],
                "impostor": imp_desc,
            })

            if preview_dir is not None and sname in ("Snag_Conifer_DC3_16m", "Snag_Broadleaf_DC2_24m"):
                p0 = builder.render_preview_rgb(lod0, aabb_min, aabb_max, 256)
                p1 = builder.render_preview_rgb(lod1, aabb_min, aabb_max, 256)
                p2 = builder.render_preview_rgb(lod2, aabb_min, aabb_max, 256)
                pa = np.asarray(Image.fromarray(alb_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                pn = np.asarray(Image.fromarray(nrm_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                preview_rows.append((f"{sname} (L0:{r0[3]}t L1:{r1[3]}t L2:{r2[3]}t)", [p0, p1, p2, pa, pn]))

        # Lying / downed deadwood logs (canonical +X axis, decay classes 1..5 + windthrow root-plate)
        log_specs = [
            ("Log_Conifer_DC1_Windthrow",   "conif", 1, True,  16.0, 0.24),
            ("Log_Conifer_DC1",             "conif", 1, False, 15.0, 0.22),
            ("Log_Conifer_DC2",             "conif", 2, False, 14.0, 0.22),
            ("Log_Conifer_DC3",             "conif", 3, False, 12.0, 0.21),
            ("Log_Conifer_DC4",             "conif", 4, False, 10.0, 0.20),
            ("Log_Conifer_DC5",             "conif", 5, False,  8.0, 0.19),
            ("Log_Broadleaf_DC1_Windthrow", "broad", 1, True,  16.0, 0.26),
            ("Log_Broadleaf_DC1",           "broad", 1, False, 15.0, 0.25),
            ("Log_Broadleaf_DC2",           "broad", 2, False, 14.0, 0.24),
            ("Log_Broadleaf_DC3",           "broad", 3, False, 12.0, 0.23),
            ("Log_Broadleaf_DC4",           "broad", 4, False, 10.0, 0.22),
            ("Log_Broadleaf_DC5",           "broad", 5, False,  8.0, 0.20),
        ]

        conif_log_start = len(builder.prototypes)
        conif_log_cnt = 0
        broad_log_start = 0
        broad_log_cnt = 0

        for l_idx, (lname, clade, dc, root_plate, length_m, butt_r) in enumerate(log_specs):
            tier = "fresh" if dc == 1 else ("grey" if dc <= 3 else "mossy")
            mat_id = dead_mats[(clade, tier)]
            raw_log = build_lying_log_mesh(length_m, butt_r, dc, mat_id, root_plate, seed=900 + l_idx)

            lod0 = [decimate_wood(lib, s, 2000) for s in raw_log]
            lod1 = [decimate_wood(lib, s, 450) for s in raw_log]
            lod2 = [decimate_wood(lib, s, 96) for s in raw_log]

            all_v = np.vstack([s.verts for lst in (lod0, lod1, lod2) for s in lst if len(s.verts) > 0])
            aabb_min = all_v.min(axis=0).astype(np.float32)
            aabb_max = all_v.max(axis=0).astype(np.float32)
            for lst in (lod0, lod1, lod2):
                for s in lst:
                    compute_ao_wind(lib, s, aabb_min, aabb_max, is_lying=True)

            r0 = builder.pack_lod_submeshes(lod0, aabb_min, aabb_max)
            r1 = builder.pack_lod_submeshes(lod1, aabb_min, aabb_max)
            r2 = builder.pack_lod_submeshes(lod2, aabb_min, aabb_max)
            lod_tris_totals[0] += r0[3]; lod_tris_totals[1] += r1[3]; lod_tris_totals[2] += r2[3]

            imp_desc, alb_img, nrm_img = builder.bake_impostor_for_prototype(
                lname, lod0, aabb_min, aabb_max, atlas_size=sapling_impostor_size, grid_size=8
            )

            vflags = (
                (PROTO_CONIFER if clade == "conif" else PROTO_BROADLEAF)
                | PROTO_PROCEDURAL | PROTO_HAS_IMPOSTOR | PROTO_SHALLOW_CULL | PROTO_CONFORM_TERRAIN
            )
            if root_plate:
                vflags |= PROTO_ROOT_PLATE

            pid = len(builder.prototypes)
            if clade == "conif":
                conif_log_cnt += 1
            else:
                if broad_log_cnt == 0:
                    broad_log_start = pid
                broad_log_cnt += 1

            builder.prototypes.append({
                "name": lname,
                "species_code": "conif" if clade == "conif" else "broad",
                "prototype_id": pid,
                "species_id": PAK_INVALID_INDEX_U16,
                "pft_id": PAK_INVALID_INDEX_U16,
                "variant_flags": vflags,
                "category": CAT_DEAD_LYING,
                "decay_class": dc,
                "size_state": 0,
                "lod_count": 4,
                "nominal_height": length_m,
                "crown_radius": butt_r,
                "crown_base_height": 0.0,
                "dbh_cm": butt_r * 200.0,
                "aabb_min": aabb_min,
                "aabb_max": aabb_max,
                "lod_distances": (28.0, 90.0, 240.0, 650.0),
                "lods": [r0, r1, r2, (0, 0, 4, 2)],
                "impostor": imp_desc,
            })

            if preview_dir is not None and lname in ("Log_Conifer_DC1_Windthrow", "Log_Broadleaf_DC4"):
                p0 = builder.render_preview_rgb(lod0, aabb_min, aabb_max, 256, az_deg=35.0, el_deg=24.0)
                p1 = builder.render_preview_rgb(lod1, aabb_min, aabb_max, 256, az_deg=35.0, el_deg=24.0)
                p2 = builder.render_preview_rgb(lod2, aabb_min, aabb_max, 256, az_deg=35.0, el_deg=24.0)
                pa = np.asarray(Image.fromarray(alb_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                pn = np.asarray(Image.fromarray(nrm_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                preview_rows.append((f"{lname} (L0:{r0[3]}t L1:{r1[3]}t L2:{r2[3]}t)", [p0, p1, p2, pa, pn]))

        # Link each species to its clade's deadwood prototype ranges
        for sp in builder.species_list:
            if sp["flags"] & PROTO_CONIFER:
                sp["dead_standing_proto_start"] = conif_snag_start
                sp["dead_standing_proto_count"] = conif_snag_cnt
                sp["dead_lying_proto_start"] = conif_log_start
                sp["dead_lying_proto_count"] = conif_log_cnt
            else:
                sp["dead_standing_proto_start"] = broad_snag_start
                sp["dead_standing_proto_count"] = broad_snag_cnt
                sp["dead_lying_proto_start"] = broad_log_start
                sp["dead_lying_proto_count"] = broad_log_cnt

        # 5. Synthesize starter 2 m Understory PFTs x Size States
        print("[bake] Synthesizing 2 m understory PFTs x size states (6 PFTs x 3 states)...")
        understory_specs = [
            # (pft_id, code, name, growth_form, heights, radii, density_m2, max_dist, ground_tint)
            (1, "grass",       "Forest Grass",        GF_GRASS,       [0.20, 0.45, 0.85], [0.22, 0.34, 0.48], 6.0,  90.0, (92, 122, 52, 255)),
            (2, "sedge",       "Forest Sedge",        GF_SEDGE,       [0.18, 0.38, 0.65], [0.20, 0.32, 0.44], 5.0,  85.0, (76, 108, 48, 255)),
            (3, "forb",        "Forest Forbs & Herbs",GF_FORB,        [0.16, 0.36, 0.72], [0.22, 0.36, 0.50], 4.5,  80.0, (88, 128, 54, 255)),
            (4, "fern",        "Woodland Fern",       GF_FERN,        [0.28, 0.58, 1.15], [0.32, 0.58, 0.92], 2.2, 120.0, (66, 108, 42, 255)),
            (5, "dwarf_shrub", "Bilberry Dwarf Shrub",GF_DWARF_SHRUB, [0.16, 0.34, 0.56], [0.26, 0.42, 0.58], 3.8, 110.0, (72, 110, 44, 255)),
            (6, "shrub",       "Understory Bush",     GF_SHRUB,       [0.65, 1.45, 2.60], [0.55, 1.05, 1.65], 0.8, 280.0, (68, 102, 44, 255)),
        ]

        shrub_wood_mat = dead_mats[("broad", "fresh")]
        for pft_id, code, label, gf, heights, radii, dens, max_d, gtint in understory_specs:
            tex_rgba = make_understory_texture(code, size=512)
            tid = builder.add_bc7_texture(
                f"us_{code[:11]}", tex_rgba, is_srgb=True, usage=USAGE_UNDERSTORY,
                is_alpha_cutout=True, alpha_cutoff=0.40, wrap_repeat=False, dilate_edges=True,
                upload_for_baking=True,
            )
            fol_mat = builder.add_material(
                albedo_tex_id=tid, base_color=(1.0, 1.0, 1.0, 1.0),
                alpha_cutoff=0.40, roughness=0.58, translucency=0.55,
                flags=MAT_IS_UNDERSTORY | MAT_ALPHA_TEST | MAT_DOUBLE_SIDED | MAT_TINTABLE,
            )

            pft_proto_ids = []
            for st_idx, (h_m, r_m) in enumerate(zip(heights, radii)):
                pname = f"Understory_{code}_S{st_idx}"
                lod0 = build_understory_mesh(code, h_m, r_m, fol_mat, shrub_wood_mat, 2, seed=1200 + pft_id * 10 + st_idx)
                lod1 = build_understory_mesh(code, h_m, r_m, fol_mat, shrub_wood_mat, 1, seed=1200 + pft_id * 10 + st_idx)
                lod2 = build_understory_mesh(code, h_m, r_m, fol_mat, shrub_wood_mat, 0, seed=1200 + pft_id * 10 + st_idx)

                all_v = np.vstack([s.verts for lst in (lod0, lod1, lod2) for s in lst if len(s.verts) > 0])
                aabb_min = all_v.min(axis=0).astype(np.float32)
                aabb_max = all_v.max(axis=0).astype(np.float32)
                for lst in (lod0, lod1, lod2):
                    for s in lst:
                        compute_ao_wind(lib, s, aabb_min, aabb_max, is_lying=False)

                r0 = builder.pack_lod_submeshes(lod0, aabb_min, aabb_max)
                r1 = builder.pack_lod_submeshes(lod1, aabb_min, aabb_max)
                r2 = builder.pack_lod_submeshes(lod2, aabb_min, aabb_max)
                lod_tris_totals[0] += r0[3]; lod_tris_totals[1] += r1[3]; lod_tris_totals[2] += r2[3]

                # Tall shrubs get LOD3 impostors; low groundcover culls into terrain ground_tint_rgba
                has_imp = (gf == GF_SHRUB and st_idx >= 1)
                if has_imp:
                    imp_desc, alb_img, nrm_img = builder.bake_impostor_for_prototype(
                        pname, lod0, aabb_min, aabb_max, atlas_size=sapling_impostor_size, grid_size=8
                    )
                    lod_cnt = 4
                    vflags = PROTO_PROCEDURAL | PROTO_HAS_IMPOSTOR | PROTO_SHALLOW_CULL
                else:
                    imp_desc = {
                        "albedo_alpha_tex_id": PAK_INVALID_INDEX_U32,
                        "normal_depth_tex_id": PAK_INVALID_INDEX_U32,
                        "grid_size": 0,
                        "flags": 0,
                        "sphere_center": (0.0, 0.5 * h_m, 0.0),
                        "sphere_radius": max(h_m, r_m),
                        "depth_range": 2.0 * max(h_m, r_m),
                        "alpha_cutoff": 0.40,
                    }
                    lod_cnt = 3
                    vflags = PROTO_PROCEDURAL | PROTO_SHALLOW_CULL

                pid = len(builder.prototypes)
                pft_proto_ids.append(pid)
                builder.prototypes.append({
                    "name": pname,
                    "species_code": code[:7],
                    "prototype_id": pid,
                    "species_id": PAK_INVALID_INDEX_U16,
                    "pft_id": pft_id,
                    "variant_flags": vflags,
                    "category": CAT_UNDERSTORY,
                    "decay_class": 0,
                    "size_state": st_idx,
                    "lod_count": lod_cnt,
                    "nominal_height": h_m,
                    "crown_radius": r_m,
                    "crown_base_height": 0.0,
                    "dbh_cm": 0.0,
                    "aabb_min": aabb_min,
                    "aabb_max": aabb_max,
                    "lod_distances": (max_d * 0.22, max_d * 0.55, max_d * 0.85, max_d),
                    "lods": [r0, r1, r2, (0, 0, 4, 2) if has_imp else (0, 0, 0, 0)],
                    "impostor": imp_desc,
                })

                if preview_dir is not None and (
                    (code == "fern" and st_idx == 2) or (code == "shrub" and st_idx == 2)
                ):
                    p0 = builder.render_preview_rgb(lod0, aabb_min, aabb_max, 256, az_deg=35.0, el_deg=18.0)
                    p1 = builder.render_preview_rgb(lod1, aabb_min, aabb_max, 256, az_deg=35.0, el_deg=18.0)
                    p2 = builder.render_preview_rgb(lod2, aabb_min, aabb_max, 256, az_deg=35.0, el_deg=18.0)
                    if has_imp:
                        pa = np.asarray(Image.fromarray(alb_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                        pn = np.asarray(Image.fromarray(nrm_img[::-1]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                    else:
                        pa = np.asarray(Image.fromarray(tex_rgba).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
                        pn = np.full((256, 256, 3), gtint[:3], dtype=np.uint8)
                    preview_rows.append((f"{pname} (L0:{r0[3]}t L1:{r1[3]}t L2:{r2[3]}t)", [p0, p1, p2, pa, pn]))

            builder.pft_list.append({
                "pft_id": pft_id,
                "growth_form": gf,
                "num_size_states": len(heights),
                "code": code,
                "name": label,
                "prototype_ids": pft_proto_ids,
                "size_state_heights": heights,
                "density_per_m2": dens,
                "max_render_dist": max_d,
                "ground_tint_rgba": gtint,
                "flags": MAT_IS_UNDERSTORY | MAT_TINTABLE,
            })

        # 6. Write binary trees.pak
        stats = builder.write_pak(output_path)

        # 7. Save inspection preview contact sheet
        if preview_dir is not None and preview_rows:
            preview_dir.mkdir(parents=True, exist_ok=True)
            cell = 256
            hdr_h = 28
            cols = 5
            sheet_w = cols * cell
            sheet_h = len(preview_rows) * (cell + hdr_h) + 28
            sheet = Image.new("RGB", (sheet_w, sheet_h), (28, 32, 38))
            draw = ImageDraw.Draw(sheet)
            col_titles = ["LOD 0", "LOD 1", "LOD 2", "LOD 3 Impostor Albedo (8x8)", "LOD 3 Normal+Depth (8x8)"]
            for c_i, title in enumerate(col_titles):
                draw.text((c_i * cell + 8, 6), title, fill=(235, 240, 245))
            for r_i, (label, imgs) in enumerate(preview_rows):
                y0 = 28 + r_i * (cell + hdr_h)
                draw.text((8, y0 + 6), label, fill=(220, 230, 175))
                for c_i, arr_img in enumerate(imgs):
                    sheet.paste(Image.fromarray(arr_img), (c_i * cell, y0 + hdr_h))
            sheet_path = preview_dir / "lod_inspection_sheet.png"
            sheet.save(sheet_path)
            stats["preview_sheet"] = str(sheet_path)

        elapsed = time.perf_counter() - t_start
        # Compute compressed size breakdown by category (geometry vs shared textures vs impostors)
        geo_comp = 0
        shared_tex_comp = 0
        imp_tex_comp = 0
        tex_by_blob = {t["blob_id"]: t for t in builder.textures}
        for bid, b in enumerate(builder.blobs):
            if bid in tex_by_blob:
                u = tex_by_blob[bid]["usage"]
                if u in (USAGE_IMPOSTOR_ALBEDO, USAGE_IMPOSTOR_NORMAL):
                    imp_tex_comp += b["compressed_size"]
                else:
                    shared_tex_comp += b["compressed_size"]
            else:
                geo_comp += b["compressed_size"]

        stats.update({
            "elapsed_sec": round(elapsed, 2),
            "raw_tris_total": raw_tris_total,
            "dedup_removed": dedup_removed_total,
            "lod0_tris": lod_tris_totals[0],
            "lod1_tris": lod_tris_totals[1],
            "lod2_tris": lod_tris_totals[2],
            "geometry_mb": round(geo_comp / (1024 * 1024), 2),
            "shared_textures_mb": round(shared_tex_comp / (1024 * 1024), 2),
            "impostors_mb": round(imp_tex_comp / (1024 * 1024), 2),
            "total_mb": round(stats["total_bytes"] / (1024 * 1024), 2),
        })
        print("\n=== forest3d Asset Bake Summary ===")
        print(f"  Output           : {stats['path']} ({stats['total_mb']:.2f} MB)")
        print(f"  Breakdown        : Geo={stats['geometry_mb']:.2f} MB | SharedTex={stats['shared_textures_mb']:.2f} MB | Impostors={stats['impostors_mb']:.2f} MB")
        print(f"  Prototypes       : {stats['prototypes']} (Species={stats['species']}, PFTs={stats['pfts']}, Mats={stats['materials']}, Tex={stats['textures']})")
        print(f"  Raw Tris (dedup) : {raw_tris_total:,} (removed {dedup_removed_total} duplicate submesh refs)")
        print(f"  Baked Tris       : LOD0={lod_tris_totals[0]:,} | LOD1={lod_tris_totals[1]:,} | LOD2={lod_tris_totals[2]:,}")
        print(f"  Elapsed          : {elapsed:.2f} s")
        return stats
    finally:
        builder.cleanup_gpu_textures()
        lib.f3d_gpu_shutdown()


def main():
    parser = argparse.ArgumentParser(description="Bake ModelSpecies + deadwood + understory into forest3d trees.pak")
    parser.add_argument("--species-dir", type=Path, default=Path("/home/werner/dev/EcoViz/resources/mitsuba/ModelSpecies"))
    parser.add_argument("--output", type=Path, default=Path("/home/werner/dev/forest3d/testdata/trees.pak"))
    parser.add_argument("--preview-dir", type=Path, default=Path("/home/werner/dev/forest3d/testdata/previews"))
    parser.add_argument("--no-previews", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of Species.json prototypes (0 = all 109)")
    parser.add_argument("--zstd-level", type=int, default=6)
    parser.add_argument("--impostor-size", type=int, default=1024)
    parser.add_argument("--sapling-impostor-size", type=int, default=512)
    args = parser.parse_args()

    bake_all(
        species_dir=args.species_dir,
        output_path=args.output,
        preview_dir=None if args.no_previews else args.preview_dir,
        limit=args.limit,
        zstd_level=args.zstd_level,
        impostor_size=args.impostor_size,
        sapling_impostor_size=args.sapling_impostor_size,
    )


if __name__ == "__main__":
    main()
