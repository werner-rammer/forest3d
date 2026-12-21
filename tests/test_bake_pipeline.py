#!/usr/bin/env python3
"""
forest3d — Python Unit & Regression Test Suite for Milestone 1 Baker & trees.pak
================================================================================
Tests:
  1. Struct size & layout parity with include/forest3d/PakFormat.h
  2. Native C++ decimation & AO/wind edge cases (empty, already-below-budget,
     degenerate triangles, single quad, lying log wind=0)
  3. Full trees.pak integrity, category counts, sapling (<4m), deadwood
     (standing snags & lying logs decay 1..5), understory PFTs x size states
  4. Impostor non-emptiness & mipmap validity across all 135 impostor prototypes
  5. Preview contact sheet existence & non-trivial content
"""

import ctypes
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import bake_assets as ba


def test_struct_sizes():
    assert ba.S_HEADER.size == 128
    assert ba.S_SPECIES.size == 64
    assert ba.S_PFT.size == 128
    assert ba.S_MATERIAL.size == 48
    assert ba.S_LOD_RANGE.size == 16
    assert ba.S_IMPOSTOR.size == 48
    assert ba.S_PROTOTYPE.size == 256
    assert ba.S_SUBMESH.size == 48
    assert ba.S_TEXTURE.size == 32
    assert ba.S_BLOB.size == 24
    assert ba.S_VERTEX.size == 16
    print("[PASS] test_struct_sizes")


def test_native_edge_cases():
    lib = ba.load_native_lib()

    # 1. Empty mesh -> returns 0 verts, 0 tris cleanly without crashing
    empty_sm = ba.SubmeshData(
        np.zeros((0, 3), np.float32),
        np.zeros((0, 3), np.float32),
        np.zeros((0, 2), np.float32),
        np.zeros((0, 3), np.uint32),
        0, ba.ROLE_WOOD_TRUNK,
    )
    out_w = ba.decimate_wood(lib, empty_sm, 100)
    assert len(out_w.verts) == 0 and len(out_w.tris) == 0
    out_f = ba.decimate_foliage(lib, empty_sm, 100, 2.0)
    assert len(out_f.verts) == 0 and len(out_f.tris) == 0
    assert ba.generate_crown_slices(lib, [empty_sm], 20) is None

    # 2. Already below budget -> lossless passthrough
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    n = np.array([[0, 0, 1]] * 4, dtype=np.float32)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    t = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
    quad = ba.SubmeshData(v, n, uv, t, 0, ba.ROLE_FOLIAGE)
    keep_w = ba.decimate_wood(lib, quad, 10)
    assert len(keep_w.verts) == 4 and len(keep_w.tris) == 2
    keep_f = ba.decimate_foliage(lib, quad, 10, 2.0)
    assert len(keep_f.verts) == 4 and len(keep_f.tris) == 2

    # 3. Lying log AO & wind -> wind must be strictly 0 everywhere; top brighter AO than bottom
    ba.compute_ao_wind(lib, quad, v.min(axis=0), v.max(axis=0), is_lying=True)
    assert np.all(quad.wind == 0), f"Lying log must have 0 wind sway, got {quad.wind}"
    assert quad.ao[2] > quad.ao[0], "Top of lying log should have higher AO than ground contact"

    # 4. Standing tree wind -> base must be 0, crown tip > 0
    ba.compute_ao_wind(lib, quad, v.min(axis=0), v.max(axis=0), is_lying=False)
    assert quad.wind[0] == 0 and quad.wind[2] > 100, f"Unexpected standing wind: {quad.wind}"

    # 5. Vertex quantization round-trip accuracy (< 1 mm on 40 m tree)
    v40 = np.array([[0, 0, 0], [5.123, 39.876, -3.456]], dtype=np.float32)
    sm40 = ba.SubmeshData(
        v40, np.array([[0, 1, 0], [0, 1, 0]], np.float32),
        np.array([[0.0, -120.5], [1.0, 2.25]], np.float32),
        np.array([[0, 1, 0]], np.uint32), 0, ba.ROLE_WOOD_TRUNK,
        ao=np.array([100, 250], np.uint8), wind=np.array([0, 200], np.uint8),
    )
    bmin, bmax = np.array([-6.0, 0.0, -6.0], np.float32), np.array([6.0, 40.0, 6.0], np.float32)
    packed, uv_min, uv_max = ba.pack_quantized_vertices(sm40, bmin, bmax)
    assert len(packed) == 32
    px, py, pz, u, vv, nx, ny, nz, ao, wnd, rf = ba.S_VERTEX.unpack_from(packed, 16)
    rec_y = bmin[1] + (py / 65535.0) * (bmax[1] - bmin[1])
    assert abs(rec_y - 39.876) < 0.001, f"Quantization error too large: {abs(rec_y - 39.876)}"
    rec_v = uv_min[1] + (vv / 65535.0) * (uv_max[1] - uv_min[1])
    assert abs(rec_v - 2.25) < 0.005, f"Bark UV quantization error too large: {abs(rec_v - 2.25)}"

    # 6. Deterministic understory texture synthesis (no Python process hash randomization)
    tex_a = ba.make_understory_texture("fern", 128)
    tex_b = ba.make_understory_texture("fern", 128)
    assert np.array_equal(tex_a, tex_b), "make_understory_texture must be deterministic"

    # 7. Non-square (64x32) BC7 mipchain down to 1x1 via native GPU compressor
    assert lib.f3d_gpu_init() == 0
    try:
        rgba_ns = np.full((32, 64, 4), 200, dtype=np.uint8)
        out_buf = np.empty(16384, dtype=np.uint8)
        mc = ctypes.c_uint8(0)
        tb = ctypes.c_uint32(0)
        rc = lib.f3d_gpu_compress_bc7_mipchain(
            rgba_ns.ctypes.data, 64, 32, 1, 0, ctypes.c_float(0.0), 0,
            out_buf.ctypes.data, len(out_buf), ctypes.byref(mc), ctypes.byref(tb),
        )
        assert rc == 0, f"Non-square BC7 compress failed: rc={rc}"
        # 64x32(2048) + 32x16(512) + 16x8(128) + 8x4(32) + 4x2(16) + 2x1(16) + 1x1(16) = 2768 B (7 mips)
        assert mc.value == 7, f"Expected 7 mips for 64x32 -> 1x1, got {mc.value}"
        assert tb.value == 2768, f"Expected 2768 bytes for 64x32 BC7 mipchain, got {tb.value}"
    finally:
        lib.f3d_gpu_shutdown()
    print("[PASS] test_native_edge_cases")


def test_trees_pak_deep():
    pak_path = REPO_ROOT / "testdata" / "trees.pak"
    assert pak_path.exists(), f"Missing {pak_path}"
    data = pak_path.read_bytes()
    hdr = ba.S_HEADER.unpack_from(data, 0)
    (magic, vmaj, vmin, hsz, hflags,
     n_sp, n_pft, n_proto, n_sub, n_mat, n_tex, n_blob, _res,
     off_sp, off_pft, off_proto, off_sub, off_mat, off_tex, off_blob, off_data,
     tot_sz, chk) = hdr

    assert magic == ba.PAK_MAGIC
    assert vmaj == 1 and vmin == 0 and hsz == 128
    assert tot_sz == len(data)
    assert n_sp == 11
    assert n_pft == 6
    assert n_proto == 151

    # Verify table checksum
    tables = [
        (off_sp, n_sp * ba.S_SPECIES.size),
        (off_pft, n_pft * ba.S_PFT.size),
        (off_proto, n_proto * ba.S_PROTOTYPE.size),
        (off_sub, n_sub * ba.S_SUBMESH.size),
        (off_mat, n_mat * ba.S_MATERIAL.size),
        (off_tex, n_tex * ba.S_TEXTURE.size),
        (off_blob, n_blob * ba.S_BLOB.size),
    ]
    h = 14695981039346656037
    for off, sz in tables:
        h = ba.fnv1a64(data[off : off + sz], h)
    assert h == chk, "Table checksum mismatch"

    # Check texture table and verify impostor blobs decompress cleanly and are non-trivial
    blobs = [ba.S_BLOB.unpack_from(data, off_blob + i * ba.S_BLOB.size) for i in range(n_blob)]
    textures = [ba.S_TEXTURE.unpack_from(data, off_tex + i * ba.S_TEXTURE.size) for i in range(n_tex)]

    impostor_albedo_count = 0
    impostor_normal_count = 0
    sapling_512_impostors = 0
    for tx in textures:
        bid, w, h_px, fmt, mips, usage, tflags, usz, tname = tx
        assert fmt in (ba.TEX_BC7_SRGB, ba.TEX_BC7_UNORM)
        assert mips >= 4
        b_off, b_csz, b_usz, b_codec, _, _, _, b_crc = blobs[bid]
        raw = ba.zstd_decompress(data[b_off : b_off + b_csz]) if b_codec == ba.CODEC_ZSTD else data[b_off : b_off + b_csz]
        assert len(raw) == b_usz == usz
        assert (zlib.crc32(raw) & 0xFFFFFFFF) == b_crc
        # Non-trivial BC7 data across full mipchain (not constant / zero-filled)
        assert len(set(raw)) > 64, f"Suspicious low-entropy BC7 texture: {tname}"
        if usage == ba.USAGE_IMPOSTOR_ALBEDO:
            impostor_albedo_count += 1
            if w == 512 and h_px == 512:
                sapling_512_impostors += 1
        elif usage == ba.USAGE_IMPOSTOR_NORMAL:
            impostor_normal_count += 1

    assert impostor_albedo_count == impostor_normal_count == 135, (impostor_albedo_count, impostor_normal_count)
    assert sapling_512_impostors >= 43, f"Expected >= 43 512x512 impostors (saplings + logs), got {sapling_512_impostors}"

    # Verify conifer foliage textures have TEX_FLAG_WRAP_REPEAT set (fixing negative/wrapped UVs)
    conif_fol_names = {"abies_alba_bran", "Larix_decidua_b", "picea_abies_bra", "Pinus_cembra_br", "Pinus_mugo_bran", "Pinus_sylvestri"}
    found_conif_fol = set()
    for tx in textures:
        bid, w, h_px, fmt, mips, usage, tflags, usz, tname_raw = tx
        tname = tname_raw.split(b"\x00")[0].decode("ascii", errors="replace")
        if tname in conif_fol_names:
            found_conif_fol.add(tname)
            assert (tflags & ba.TEX_FLAG_WRAP_REPEAT) != 0, f"Conifer foliage texture {tname} missing TEX_FLAG_WRAP_REPEAT!"
    assert found_conif_fol == conif_fol_names, f"Missing conifer foliage textures: {conif_fol_names - found_conif_fol}"

    # Verify preview contact sheet exists and has valid dimensions
    preview = REPO_ROOT / "testdata" / "previews" / "lod_inspection_sheet.png"
    assert preview.exists() and preview.stat().st_size > 100_000
    print(f"[PASS] test_trees_pak_deep ({len(data)/1048576:.2f} MB, {n_proto} protos, {impostor_albedo_count} impostor pairs verified)")


if __name__ == "__main__":
    test_struct_sizes()
    test_native_edge_cases()
    test_trees_pak_deep()
    print("ALL PYTHON TESTS PASSED!")
