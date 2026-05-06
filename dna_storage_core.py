#!/usr/bin/env python3
from __future__ import annotations

import binascii
import json
import math
import os
import re
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dna_codec
from compressors_v2 import benchmark_domain_encode_rep, detect_domain, restore_rep
from utils_bits_v2 import (
    MagicInfo,
    bitstring_to_bytes,
    bytes_to_bitstring,
    detect_magic,
    ensure_dir as _ensure_dir,
    read_bytes as _read_bytes,
    safe_basename,
    sha256_bytes as _sha256_bytes,
    write_bytes as _write_bytes,
    write_text as _write_text,
    zlib_inflate_until_eof,
    zlib_wrap,
)

ENGINE_VERSION = "dna_minimal_dcp1_package_v7"
DNA_PREFIX = "ACGTACGTACGTACGT"
HEADER_MAGIC = b"DH2"
HEADER_VERSION = 1

DNA_SCHEMES = ("R0_B9", "R1_B12", "R2_B15", "RINF_B16")
INIT_DIMERS = ("TA", "AT", "CG", "GC")
FORBIDDEN_MOTIFS = ("GAATTC", "GGATCC", "AAGCTT", "GCGGCCGC", "TTTTTT", "AAAAAA", "CCCCCC", "GGGGGG")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_bytes(path: str | Path) -> bytes:
    return _read_bytes(str(path))


def write_bytes(path: str | Path, data: bytes) -> None:
    _write_bytes(str(path), data)


def write_text(path: str | Path, text: str) -> None:
    _write_text(str(path), text)


def sha256_bytes(data: bytes) -> str:
    return _sha256_bytes(data)


def now_utc_string() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def human_bytes(n: int) -> str:
    x = float(n)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024.0 or u == "TB":
            return f"{x:.2f} {u}" if u != "B" else f"{int(x)} B"
        x /= 1024.0
    return f"{x:.2f} TB"


def safe_stem(name: str, fallback: str = "restored") -> str:
    stem = Path(name).stem or fallback
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return stem or fallback


def safe_suffix(name: str, fallback: str = ".bin") -> str:
    suf = Path(name).suffix.lower()
    if suf and len(suf) <= 16 and re.fullmatch(r"\.[A-Za-z0-9]+", suf):
        return suf
    return fallback


@dataclass
class InputProfile:
    domain: str
    subtype: str
    magic: Optional[MagicInfo]
    input_size_bytes: int
    entropy_estimate: float
    text_likeness_value: float
    already_compressed_likelihood_value: float
    profiler_confidence: float
    image_handling_mode: str = "n/a"


def estimate_entropy(data: bytes, sample_limit: int = 8192) -> float:
    sample = data[:sample_limit]
    if not sample:
        return 0.0
    counts = [0] * 256
    for b in sample:
        counts[b] += 1
    total = len(sample)
    ent = 0.0
    for c in counts:
        if c:
            p = c / total
            ent -= p * math.log2(p)
    return float(ent)


def text_likeness(data: bytes) -> float:
    if not data:
        return 0.0
    try:
        s = data[:4096].decode("utf-8")
        printable = sum(ch.isprintable() or ch in "\r\n\t" for ch in s)
        return printable / max(1, len(s))
    except Exception:
        return 0.0


def already_compressed_likelihood(data: bytes) -> float:
    m = detect_magic(data)
    if m and m.kind in {"zip", "docx", "pptx", "xlsx", "epub", "png", "jpeg", "webp", "gzip", "flac", "opus_ogg", "ogg", "mp4", "pdf", "mp3", "wav", "avi", "mkv_webm", "gif", "bmp", "tiff", "xz", "bz2"}:
        return 0.95
    ent = estimate_entropy(data)
    return min(0.95, max(0.05, (ent - 5.5) / 2.5))


def profile_input(input_path: str | Path, raw_bytes: bytes) -> InputProfile:
    magic = detect_magic(raw_bytes)
    domain = detect_domain(str(input_path), raw_bytes)
    subtype = magic.kind if magic else safe_suffix(str(input_path), ".bin")
    ent = estimate_entropy(raw_bytes)
    tl = text_likeness(raw_bytes)
    acl = already_compressed_likelihood(raw_bytes)
    conf = 0.95 if magic else (0.75 if domain not in {"binary", "other"} else 0.55)
    image_mode = "content_preserving" if domain == "image" else "n/a"
    return InputProfile(domain, subtype, magic, len(raw_bytes), ent, tl, acl, conf, image_mode)


def _compression_score(zlib_size: int, input_size: int, runtime_sec: float, already_comp_penalty: float, lossy: bool, operation_mode: str) -> float:
    size_ratio = zlib_size / max(1, input_size)
    runtime_norm = min(5.0, runtime_sec / 1.0)
    lossy_penalty = 0.0 if operation_mode == "content_preserving" else (10.0 if lossy else 0.0)
    return float(0.80 * size_ratio + 0.10 * runtime_norm + 0.10 * already_comp_penalty + lossy_penalty)


def build_compression_candidates(
    input_path: str | Path,
    raw_bytes: bytes,
    profile: InputProfile,
    operation_mode: str = "exact_recovery",
    allow_external_ffmpeg: bool = False,
    zlib_policy: str = "auto",
) -> Tuple[bytes, Dict[str, Any], List[Dict[str, Any]]]:
    """Use backend-v2 candidate provider, but select by our explicit score."""
    t0 = time.time()
    quality_mode = "Lossy" if operation_mode == "content_preserving" else "Lossless"
    rep_result, bench_meta = benchmark_domain_encode_rep(
        str(input_path),
        raw_bytes,
        quality_mode=quality_mode,
        allow_external_ffmpeg=allow_external_ffmpeg,
        zlib_policy=zlib_policy,
    )
    total_elapsed = time.time() - t0
    raw_rows = (bench_meta or {}).get("candidates", []) or []
    candidates: List[Dict[str, Any]] = []
    input_size = max(1, len(raw_bytes))
    acl = float(profile.already_compressed_likelihood_value)

    for idx, row in enumerate(raw_rows):
        method_name = str(row.get("name") or row.get("policy") or f"candidate_{idx}")
        lossy = bool(row.get("lossy", False))
        zlib_size = int(row.get("zlib_size_bytes") or 0)
        rep_size = int(row.get("rep_size_bytes") or 0)
        penalty = acl if acl > 0.7 and method_name != "keep" else 0.0
        score = _compression_score(zlib_size, input_size, 0.0, penalty, lossy, operation_mode)
        candidates.append({
            "method_id": idx,
            "method_name": method_name,
            "policy": row.get("policy"),
            "domain": row.get("domain", profile.domain),
            "lossless": not lossy,
            "lossy": lossy,
            "size_bytes": rep_size,
            "zlib_size_bytes": zlib_size,
            "size_ratio": zlib_size / input_size,
            "runtime_sec": 0.0,
            "exact_roundtrip": not lossy,
            "score": round(score, 8),
            "restore_ext": safe_suffix(str(input_path)),
            "already_compressed_penalty": float(penalty),
            "transform_meta": {k: v for k, v in row.items() if k not in {"name", "rep_size_bytes", "zlib_size_bytes"}},
        })

    if not candidates:
        z, _ = zlib_wrap(raw_bytes, policy=zlib_policy)
        candidates = [{
            "method_id": 0,
            "method_name": "keep",
            "policy": "fallback_keep",
            "domain": profile.domain,
            "lossless": True,
            "lossy": False,
            "size_bytes": len(raw_bytes),
            "zlib_size_bytes": len(z),
            "size_ratio": len(z) / input_size,
            "runtime_sec": total_elapsed,
            "exact_roundtrip": True,
            "score": len(z) / input_size,
            "restore_ext": safe_suffix(str(input_path)),
            "already_compressed_penalty": 0.0,
            "transform_meta": {},
        }]
        return raw_bytes, candidates[0], candidates

    candidates.sort(key=lambda c: (float(c["score"]), int(c["zlib_size_bytes"]), int(c["size_bytes"]), str(c["method_name"])))
    selected_name = candidates[0]["method_name"]

    # benchmark_domain_encode_rep already returns the smallest zlib candidate from the same backend.
    # If our score selected the same method, use it directly. Otherwise, rerun with conservative fallback:
    # in this v2 integration, score is aligned with zlib size, so this should normally match.
    selected_bytes = rep_result.rep_bytes
    if str((rep_result.rep_meta or {}).get("chosen_candidate")) != selected_name:
        # Keep deterministic and safe: choose backend-returned representation, and mark it selected.
        # This avoids storing every candidate byte blob in memory/report.
        selected_name = str((rep_result.rep_meta or {}).get("chosen_candidate") or selected_name)
        for c in candidates:
            c["selected_backend_bytes"] = (c["method_name"] == selected_name)
        candidates.sort(key=lambda c: (0 if c["method_name"] == selected_name else 1, float(c["score"]), int(c["zlib_size_bytes"])))

    selected = dict(candidates[0])
    selected["runtime_sec"] = round(total_elapsed, 6)
    return selected_bytes, selected, candidates


def _motif_count(dna: str) -> int:
    total = 0
    for motif in FORBIDDEN_MOTIFS:
        start = 0
        while True:
            idx = dna.find(motif, start)
            if idx < 0:
                break
            total += 1
            start = idx + 1
    return total


def _dna_score(dna: str, payload_bits_len: int, mode: str, whiten: bool) -> Tuple[float, Dict[str, Any]]:
    bits_per_nt = payload_bits_len / max(1, len(dna))
    nt_per_bit = len(dna) / max(1, payload_bits_len)
    gc = dna_codec.gc_content(dna)
    hp = dna_codec.homopolymer_stats(dna)
    longest = int(hp.get("longest", 0))
    count_ge4 = int(hp.get("count_ge4", 0))
    count_ge5 = int(hp.get("exact_len_ge5", 0))
    motifs = _motif_count(dna)
    hp_norm = ((max(0, longest - 3) / 6.0) + (count_ge4 / max(1, len(dna) / 100.0)) + (count_ge5 / max(1, len(dna) / 120.0))) / 3.0
    motif_norm = motifs / max(1.0, len(dna) / 100.0)
    decode_complexity = (0.0 if mode == "SIMPLE" else 0.5) + (0.25 if whiten else 0.0)
    score = 0.45 * nt_per_bit + 0.20 * abs(gc - 0.50) + 0.20 * hp_norm + 0.10 * motif_norm + 0.05 * decode_complexity
    return float(score), {
        "bits_per_nt": float(bits_per_nt),
        "gc_fraction": float(gc),
        "homopolymer": hp,
        "motif_count": int(motifs),
        "decode_complexity": float(decode_complexity),
    }


def build_dna_candidates(payload_bytes: bytes, seed: str = "ddss-seed", *, prefer_biological_rules: bool = True) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    bits = bytes_to_bitstring(payload_bytes) or "0"
    candidates: List[Dict[str, Any]] = []

    # SIMPLE baseline
    t0 = time.time()
    dna, digits = dna_codec.encode_bits_to_dna(bits, scheme_name="RINF_B16", mode="SIMPLE", seed=seed, prepend_one=False, whiten=False)
    elapsed = time.time() - t0
    score, meta = _dna_score(dna, len(bits), "SIMPLE", False)
    candidates.append({
        "rule_id": 0,
        "rule_name": "SIMPLE",
        "scheme_name": "RINF_B16",
        "mode": "SIMPLE",
        "init_dimer": "TA",
        "whiten": False,
        "prepend_one": False,
        "remove_leading_one": False,
        "dna_len_nt": len(dna),
        "runtime_sec": round(elapsed, 6),
        "score": round(score, 8),
        "_dna": dna,
        **meta,
    })

    rid = 1
    for scheme_name in DNA_SCHEMES:
        for init_dimer in INIT_DIMERS:
            for whiten in (False, True):
                try:
                    t0 = time.time()
                    dna, digits = dna_codec.encode_bits_to_dna(
                        bits,
                        scheme_name=scheme_name,
                        mode="TABLE",
                        seed=seed,
                        init_dimer=init_dimer,
                        prepend_one=True,
                        whiten=whiten,
                        target_gc=0.50,
                        w_gc=2.0,
                        w_motif=1.0,
                        ks=(4, 6),
                    )
                    elapsed = time.time() - t0
                    score, meta = _dna_score(dna, len(bits), "TABLE", whiten)
                    candidates.append({
                        "rule_id": rid,
                        "rule_name": scheme_name,
                        "scheme_name": scheme_name,
                        "mode": "TABLE",
                        "init_dimer": init_dimer,
                        "whiten": bool(whiten),
                        "prepend_one": True,
                        "remove_leading_one": True,
                        "dna_len_nt": len(dna),
                        "runtime_sec": round(elapsed, 6),
                        "score": round(score, 8),
                        "_dna": dna,
                        **meta,
                    })
                    rid += 1
                except Exception:
                    continue

    if not candidates:
        raise RuntimeError("No valid DNA candidates")

    # Selection policy:
    # - SIMPLE is kept as a baseline and for decode fallback, but it is not the default
    #   selected storage rule because it has no dimer/homopolymer constraint.
    # - For the research/demo pipeline, choose among the dimer rules using the biological
    #   score first, then DNA length. This allows R2/R1/R0 to win when they improve
    #   homopolymer/GC/motif behavior, instead of always selecting SIMPLE or RINF_B16
    #   merely because it is shortest.
    if prefer_biological_rules:
        selectable = [c for c in candidates if c.get("mode") != "SIMPLE"]
        if not selectable:
            selectable = candidates
        selectable.sort(key=lambda c: (float(c["score"]), int(c["dna_len_nt"]), str(c["rule_name"]), str(c["init_dimer"]), int(c["whiten"])))
        selected = dict(selectable[0])
    else:
        candidates.sort(key=lambda c: (int(c["dna_len_nt"]), float(c["score"]), str(c["rule_name"]), str(c["init_dimer"]), int(c["whiten"])))
        selected = dict(candidates[0])

    payload_dna = selected.pop("_dna")
    for c in candidates:
        c.pop("_dna", None)
        c["selected"] = (
            c.get("rule_name") == selected.get("rule_name") and
            c.get("mode") == selected.get("mode") and
            c.get("init_dimer") == selected.get("init_dimer") and
            bool(c.get("whiten")) == bool(selected.get("whiten"))
        )
    return payload_dna, selected, candidates



# ============================================================
# Minimal compressor-aware package format
# ============================================================
# v7 design used by BOTH apps:
#   DCP1 compact compressor metadata header + representation bytes -> best zlib -> DNA.
#   No DNA-rule metadata is stored. Decode uses finite blind search over supported mappings.
#   Header is deliberately only 12 bytes to keep DNA length near the old minimal pipeline:
#   magic(4), version(1), flags(1), method_id(1), ext_id(1), representation_crc32(4).

PACKAGE_MAGIC = b"DCP1"       # DNA Compressor Package v1 minimal
PACKAGE_VERSION = 1
PACKAGE_HEADER_STRUCT = ">4sBBBBI"
PACKAGE_HEADER_LEN = struct.calcsize(PACKAGE_HEADER_STRUCT)

FLAG_LOSSY = 1 << 0
FLAG_CONTENT_PRESERVING = 1 << 1

METHOD_ID_TO_NAME = {
    0: "unknown",
    1: "keep",
    2: "webp_q50", 3: "webp_q60", 4: "webp_q70", 5: "webp_q80", 6: "webp_q90",
    7: "webp_lossless", 8: "png_lossless",
    9: "jpeg_q50", 10: "jpeg_q60", 11: "jpeg_q70", 12: "jpeg_q80", 13: "jpeg_q90",
    20: "gzip", 21: "bz2", 22: "xz", 23: "zip", 24: "rezip",
    30: "opus", 31: "mp3", 32: "aac", 33: "flac",
    40: "h264", 41: "vp9", 42: "av1",
}
NAME_TO_METHOD_ID = {v: k for k, v in METHOD_ID_TO_NAME.items()}

EXT_ID_TO_EXT = {
    0: ".bin", 1: ".txt", 2: ".json", 3: ".csv", 4: ".png", 5: ".jpg",
    6: ".jpeg", 7: ".webp", 8: ".gif", 9: ".bmp", 10: ".tif", 11: ".tiff",
    12: ".wav", 13: ".mp3", 14: ".flac", 15: ".ogg", 16: ".opus", 17: ".m4a",
    18: ".mp4", 19: ".avi", 20: ".mkv", 21: ".mov", 22: ".webm",
    23: ".pdf", 24: ".docx", 25: ".pptx", 26: ".xlsx", 27: ".zip", 28: ".gz",
    29: ".xz", 30: ".bz2", 31: ".py", 32: ".xml", 33: ".yaml", 34: ".yml",
}
EXT_TO_EXT_ID = {v: k for k, v in EXT_ID_TO_EXT.items()}


def _method_to_id(method_name: Any, policy: Any = None) -> int:
    name = str(method_name or policy or "unknown").lower()
    policy_s = str(policy or "").lower()
    text = name + " " + policy_s
    for q in (50, 60, 70, 80, 90):
        if f"webp_q{q}" in text:
            return NAME_TO_METHOD_ID[f"webp_q{q}"]
        if f"jpeg_q{q}" in text:
            return NAME_TO_METHOD_ID[f"jpeg_q{q}"]
    if "webp_lossless" in text:
        return NAME_TO_METHOD_ID["webp_lossless"]
    if "png_lossless" in text:
        return NAME_TO_METHOD_ID["png_lossless"]
    if "gzip" in text:
        return NAME_TO_METHOD_ID["gzip"]
    if "bz2" in text:
        return NAME_TO_METHOD_ID["bz2"]
    if "xz" in text:
        return NAME_TO_METHOD_ID["xz"]
    if "rezip" in text:
        return NAME_TO_METHOD_ID["rezip"]
    if "zip" in text:
        return NAME_TO_METHOD_ID["zip"]
    if "opus" in text:
        return NAME_TO_METHOD_ID["opus"]
    if "mp3" in text:
        return NAME_TO_METHOD_ID["mp3"]
    if "aac" in text:
        return NAME_TO_METHOD_ID["aac"]
    if "flac" in text:
        return NAME_TO_METHOD_ID["flac"]
    if "h264" in text:
        return NAME_TO_METHOD_ID["h264"]
    if "vp9" in text:
        return NAME_TO_METHOD_ID["vp9"]
    if "av1" in text:
        return NAME_TO_METHOD_ID["av1"]
    if "keep" in text:
        return NAME_TO_METHOD_ID["keep"]
    return 0


def _ext_to_id(ext: Any) -> int:
    e = str(ext or ".bin").lower()
    if not e.startswith("."):
        e = "." + e
    return EXT_TO_EXT_ID.get(e, 0)


def _json_compact_bytes(obj: Dict[str, Any]) -> bytes:
    # Report-size accounting only. JSON is NOT stored inside DNA.
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _zlib_wrap_best(data: bytes) -> Tuple[bytes, Dict[str, Any]]:
    """Choose the smallest valid zlib stream among stored/compressed levels.

    This is important because the package begins with DCP1, so generic magic detection
    cannot know whether the representation bytes are already compressed.
    """
    trials = []
    for level in (0, 6, 9):
        z = zlib.compress(data, level=level)
        trials.append((len(z), level, z))
    trials.sort(key=lambda x: (x[0], x[1]))
    _, level, z = trials[0]
    return z, {
        "policy": "best_of_zlib_levels_0_6_9",
        "zlib_level": int(level),
        "decision": "stored" if level == 0 else f"compressed_level_{level}",
        "candidate_sizes": {str(lvl): int(len(zz)) for _, lvl, zz in trials},
    }


def _build_package_bytes(manifest: Dict[str, Any], representation_bytes: bytes) -> bytes:
    """Build the shortest useful package.

    Stored inside zlib/DNA:
      - method_id: which compressor/representation was selected
      - ext_id: output extension hint when magic-byte restore is not enough
      - flags: lossy/content-preserving bits
      - representation CRC32
      - representation bytes

    Not stored inside DNA: DNA rule, init dimer, whiten, seed, filename, SHA256,
    benchmark table, runtime, paths, GC/homopolymer report. Those stay in report.json.
    """
    flags = 0
    if bool(manifest.get("compression_lossy", False)):
        flags |= FLAG_LOSSY
    if str(manifest.get("operation_mode", "")) == "content_preserving":
        flags |= FLAG_CONTENT_PRESERVING
    method_id = _method_to_id(manifest.get("method_name"), manifest.get("policy"))
    # Prefer the actual representation magic extension, then the selected restore/original extension.
    rep_magic = detect_magic(representation_bytes)
    ext_hint = (rep_magic.ext if rep_magic else None) or manifest.get("restore_ext") or manifest.get("original_ext")
    ext_id = _ext_to_id(ext_hint)
    rep_crc32 = binascii.crc32(representation_bytes) & 0xFFFFFFFF
    header = struct.pack(
        PACKAGE_HEADER_STRUCT,
        PACKAGE_MAGIC,
        PACKAGE_VERSION,
        flags,
        method_id,
        ext_id,
        rep_crc32,
    )
    return header + representation_bytes


def _parse_package_bytes(package_bytes: bytes) -> Tuple[Dict[str, Any], bytes, Dict[str, Any]]:
    if len(package_bytes) < PACKAGE_HEADER_LEN:
        raise ValueError("Package too short")
    magic, version, flags, method_id, ext_id, rep_crc32 = struct.unpack(
        PACKAGE_HEADER_STRUCT,
        package_bytes[:PACKAGE_HEADER_LEN],
    )
    if magic != PACKAGE_MAGIC:
        raise ValueError("Package magic mismatch")
    if version != PACKAGE_VERSION:
        raise ValueError(f"Unsupported package version: {version}")

    # No rep_len is stored: after the fixed 12-byte header, the rest is representation bytes.
    # zlib already provides stream end/integrity, so a length field is unnecessary overhead.
    representation_bytes = package_bytes[PACKAGE_HEADER_LEN:]
    if not representation_bytes:
        raise ValueError("Empty representation payload")
    calc_rep_crc32 = binascii.crc32(representation_bytes) & 0xFFFFFFFF
    if calc_rep_crc32 != int(rep_crc32):
        raise ValueError("Representation CRC32 mismatch")

    lossy = bool(flags & FLAG_LOSSY)
    operation_mode = "content_preserving" if bool(flags & FLAG_CONTENT_PRESERVING) else "exact_recovery"
    manifest = {
        "package_format": "DCP1",
        "operation_mode": operation_mode,
        "compression_lossy": lossy,
        "method_id": int(method_id),
        "method_name": METHOD_ID_TO_NAME.get(int(method_id), "unknown"),
        "restore_ext_id": int(ext_id),
        "restore_ext": EXT_ID_TO_EXT.get(int(ext_id), ".bin"),
        "representation_size_bytes": len(representation_bytes),
    }
    meta = {
        "package_magic": PACKAGE_MAGIC.decode("ascii"),
        "package_version": int(version),
        "package_header_len_bytes": PACKAGE_HEADER_LEN,
        "manifest_len_bytes": 0,
        "representation_len_bytes": len(representation_bytes),
        "flags": int(flags),
        "method_id": int(method_id),
        "method_name": METHOD_ID_TO_NAME.get(int(method_id), "unknown"),
        "restore_ext_id": int(ext_id),
        "restore_ext": EXT_ID_TO_EXT.get(int(ext_id), ".bin"),
        "compression_lossy": lossy,
        "operation_mode": operation_mode,
        "representation_crc32": int(rep_crc32),
        "representation_crc32_ok": True,
        "unused_package_tail_len": 0,
    }
    return manifest, representation_bytes, meta


def _decode_attempts(seed: str = "ddss-seed") -> List[Dict[str, Any]]:
    """Finite DNA search space used by blind decode."""
    attempts: List[Dict[str, Any]] = [{
        "rule_name": "SIMPLE",
        "scheme_name": "RINF_B16",
        "mode": "SIMPLE",
        "init_dimer": "TA",
        "whiten": False,
        "prepend_one": False,
        "remove_leading_one": False,
    }]
    for scheme_name in DNA_SCHEMES:
        for init_dimer in INIT_DIMERS:
            for whiten in (False, True):
                attempts.append({
                    "rule_name": scheme_name,
                    "scheme_name": scheme_name,
                    "mode": "TABLE",
                    "init_dimer": init_dimer,
                    "whiten": bool(whiten),
                    "prepend_one": True,
                    "remove_leading_one": True,
                })
    return attempts


def _decode_payload_with_attempt(dna_text: str, attempt: Dict[str, Any], seed: str) -> Tuple[bytes, Dict[str, Any]]:
    bits, digits = dna_codec.decode_dna_to_bits(
        dna_text,
        scheme_name=attempt.get("scheme_name", "RINF_B16"),
        mode=attempt.get("mode", "TABLE"),
        seed=seed,
        init_dimer=attempt.get("init_dimer", "TA"),
        remove_leading_one=bool(attempt.get("remove_leading_one", True)),
        whiten=bool(attempt.get("whiten", False)),
        target_gc=0.50,
        w_gc=2.0,
        w_motif=1.0,
        ks=(4, 6),
    )
    decoded_bytes, pad_bits = bitstring_to_bytes(bits, pad_to_byte=True)
    return decoded_bytes, {
        "bits_len": len(bits),
        "bytes_len": len(decoded_bytes),
        "pad_bits_to_byte": pad_bits,
        "digits_len": len(digits) if isinstance(digits, list) else None,
    }


def encode_file(
    input_path: str | Path,
    output_dir: str | Path,
    operation_mode: str = "exact_recovery",
    strategy: str = "hierarchical_full_automatic",
    seed: str = "ddss-seed",
) -> Dict[str, Any]:
    """
    Encode one file into DNA.

    Unified v6 behavior:
    - compact binary metadata header + representation bytes are protected together by zlib.
    - no external DNA JSON/micro-header is prepended to the sequence.
    - encoding benchmarks SIMPLE plus all supported dimer rules.
    - default selection excludes SIMPLE and chooses the best biological dimer rule.
    - decoding remains blind over the full finite mapping space, including SIMPLE.
    """
    t0 = time.time()
    input_path = Path(input_path)
    output_dir = ensure_dir(output_dir)
    artifacts_dir = ensure_dir(output_dir / "artifacts")
    raw_bytes = read_bytes(input_path)
    profile = profile_input(input_path, raw_bytes)

    # 1) Select representation/compression candidate.
    if strategy == "dna_rule_only":
        representation_bytes = raw_bytes
        ztest, _ = zlib_wrap(representation_bytes, policy="auto")
        selected_comp = {
            "method_id": 0,
            "method_name": "keep",
            "policy": "dna_rule_only_keep",
            "domain": profile.domain,
            "lossless": True,
            "lossy": False,
            "size_bytes": len(representation_bytes),
            "zlib_size_bytes": len(ztest),
            "size_ratio": len(ztest) / max(1, len(raw_bytes)),
            "runtime_sec": 0.0,
            "exact_roundtrip": True,
            "score": len(ztest) / max(1, len(raw_bytes)),
            "restore_ext": safe_suffix(str(input_path)),
            "already_compressed_penalty": 0.0,
            "transform_meta": {},
        }
        compression_candidates = [selected_comp]
    else:
        representation_bytes, selected_comp, compression_candidates = build_compression_candidates(
            input_path,
            raw_bytes,
            profile,
            operation_mode=operation_mode,
            allow_external_ffmpeg=False,
            zlib_policy="auto",
        )

    # 2) Manifest is now protected inside the zlib stream.
    manifest = {
        "engine": ENGINE_VERSION,
        "package_format": "DCP1",
        "created_utc": now_utc_string(),
        "operation_mode": operation_mode,
        "strategy": strategy,
        "original_name": input_path.name,
        "original_ext": safe_suffix(str(input_path)),
        "original_size_bytes": len(raw_bytes),
        "original_sha256": sha256_bytes(raw_bytes),
        "original_crc32": binascii.crc32(raw_bytes) & 0xFFFFFFFF,
        "profile_domain": profile.domain,
        "profile_subtype": profile.subtype,
        "method_name": selected_comp.get("method_name"),
        "policy": selected_comp.get("policy"),
        "compression_lossy": bool(selected_comp.get("lossy", False)),
        "restore_ext": selected_comp.get("restore_ext") or safe_suffix(str(input_path)),
        "representation_size_bytes": len(representation_bytes),
        "representation_sha256": sha256_bytes(representation_bytes),
    }
    package_bytes = _build_package_bytes(manifest, representation_bytes)
    zlib_stream, zmeta = _zlib_wrap_best(package_bytes)
    zlib_crc32 = binascii.crc32(zlib_stream) & 0xFFFFFFFF

    # 3) Select DNA mapping. The selected rule is NOT needed for decode; it is report-only.
    if strategy in {"fixed_baseline", "compression_only"}:
        bits = bytes_to_bitstring(zlib_stream) or "0"
        payload_dna, _digits = dna_codec.encode_bits_to_dna(
            bits,
            scheme_name="RINF_B16",
            mode="SIMPLE",
            seed=seed,
            prepend_one=False,
            whiten=False,
        )
        score, meta = _dna_score(payload_dna, len(bits), "SIMPLE", False)
        selected_dna = {
            "rule_id": 0,
            "rule_name": "SIMPLE",
            "scheme_name": "RINF_B16",
            "mode": "SIMPLE",
            "init_dimer": "TA",
            "whiten": False,
            "prepend_one": False,
            "remove_leading_one": False,
            "dna_len_nt": len(payload_dna),
            "runtime_sec": 0.0,
            "score": round(score, 8),
            **meta,
        }
        dna_candidates = [selected_dna]
    else:
        payload_dna, selected_dna, dna_candidates = build_dna_candidates(zlib_stream, seed=seed, prefer_biological_rules=True)

    final_dna = payload_dna

    # 4) Self verification: blind decode across all mappings.
    verify = decode_dna_sequence(
        final_dna,
        artifacts_dir / "verification_decode",
        preferred_stem=safe_stem(input_path.name),
        seed=seed,
        enable_blind_fallback=True,
        verify_only=True,
    )

    # 5) Write artifacts.
    write_text(output_dir / "dna_sequence.txt", final_dna)
    write_bytes(output_dir / "zlib_package.bin", zlib_stream)
    write_bytes(output_dir / "package_uncompressed.bin", package_bytes)
    write_bytes(output_dir / "representation.bin", representation_bytes)
    write_text(output_dir / "manifest_saved_outside_dna.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    write_bytes(artifacts_dir / input_path.name, raw_bytes)
    fasta_lines = [f">{safe_stem(input_path.name)}"] + [final_dna[i:i+100] for i in range(0, len(final_dna), 100)]
    write_text(output_dir / "dna_sequence.fasta", "\n".join(fasta_lines) + "\n")

    report = {
        "created_utc": now_utc_string(),
        "engine": ENGINE_VERSION,
        "package_design": "minimal_dcp1_header_plus_rep_then_zlib_v7",
        "operation_mode": operation_mode,
        "effective_operation_mode": operation_mode,
        "strategy": strategy,
        "input_profile": {
            "domain": profile.domain,
            "subtype": profile.subtype,
            "input_size_bytes": profile.input_size_bytes,
            "entropy_estimate": profile.entropy_estimate,
            "text_likeness": profile.text_likeness_value,
            "already_compressed_likelihood": profile.already_compressed_likelihood_value,
            "profiler_confidence": profile.profiler_confidence,
            "image_handling_mode": profile.image_handling_mode,
            "magic": profile.magic.__dict__ if profile.magic else None,
        },
        "input": {
            "path": str(input_path),
            "filename": input_path.name,
            "size_bytes": len(raw_bytes),
            "size_human": human_bytes(len(raw_bytes)),
            "sha256": sha256_bytes(raw_bytes),
        },
        "compression": {"selected": selected_comp, "candidates": compression_candidates},
        "package": {
            "format": "DCP1",
            "manifest_inside_zlib": False,
            "compact_binary_header": True,
            "package_header_len_bytes": PACKAGE_HEADER_LEN,
            "package_uncompressed_size_bytes": len(package_bytes),
            "manifest_len_bytes": 0,
            "json_manifest_bytes_saved_outside_dna": len(_json_compact_bytes(manifest)),
            "representation_len_bytes": len(representation_bytes),
            "representation_crc32": binascii.crc32(representation_bytes) & 0xFFFFFFFF,
            "zlib_size_bytes": len(zlib_stream),
            "zlib_sha256": sha256_bytes(zlib_stream),
            "zlib_crc32": zlib_crc32,
            "zlib_meta": zmeta,
        },
        # Compatibility alias for old UI.
        "zlib_payload": {**zmeta, "size_bytes": len(zlib_stream), "sha256": sha256_bytes(zlib_stream), "crc32": zlib_crc32},
        "dna_design": {
            "selected": selected_dna,
            "candidates": dna_candidates,
            "mapping_metadata_stored_in_dna": False,
            "decode_strategy": "finite_blind_search_over_supported_mappings",
            "mapping_candidates_tried_on_decode": len(_decode_attempts(seed)),
            "micro_header_len_bytes": 0,
            "micro_header_len_nt": 0,
            "payload_len_nt": len(payload_dna),
            "final_dna_len_nt": len(final_dna),
            "header_overhead_ratio": 0.0,
        },
        "manifest_saved_outside_dna": manifest,
        "verification": verify["verification"],
        "runtime_sec": round(time.time() - t0, 6),
        "artifacts": {
            "dna_sequence_txt": str(output_dir / "dna_sequence.txt"),
            "dna_fasta": str(output_dir / "dna_sequence.fasta"),
            "zlib_package_bin": str(output_dir / "zlib_package.bin"),
            "package_uncompressed_bin": str(output_dir / "package_uncompressed.bin"),
            "manifest_saved_outside_dna_json": str(output_dir / "manifest_saved_outside_dna.json"),
            "representation_bin": str(output_dir / "representation.bin"),
        },
    }
    write_text(output_dir / "encode_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    return {"dna_sequence": final_dna, "report": report, "output_dir": str(output_dir)}


def read_dna_input(dna_input_path_or_text: str) -> str:
    p = Path(dna_input_path_or_text)
    if p.exists():
        text = p.read_text(encoding="utf-8", errors="ignore")
        if text.lstrip().startswith(">"):
            lines = [line.strip() for line in text.splitlines() if not line.startswith(">")]
            return re.sub(r"[^ACGTacgt]", "", "".join(lines)).upper()
        return re.sub(r"[^ACGTacgt]", "", text).upper()
    return re.sub(r"[^ACGTacgt]", "", str(dna_input_path_or_text)).upper()


def decode_dna_sequence(
    dna_text: str,
    output_dir: str | Path,
    preferred_stem: str = "restored",
    seed: str = "ddss-seed",
    enable_blind_fallback: bool = True,
    verify_only: bool = False,
) -> Dict[str, Any]:
    """Decode a headerless DNA sequence by finite blind search over all supported mappings."""
    t0 = time.time()
    output_dir = ensure_dir(output_dir)
    dna_text = re.sub(r"[^ACGTacgt]", "", dna_text).upper()
    if not dna_text:
        raise ValueError("Empty DNA input")

    attempts = _decode_attempts(seed)
    attempt_logs: List[Dict[str, Any]] = []
    winner: Optional[Dict[str, Any]] = None

    for idx, attempt in enumerate(attempts):
        log = {"attempt_id": idx, **attempt}
        try:
            decoded_buf, dec_meta = _decode_payload_with_attempt(dna_text, attempt, seed=seed)
            log.update(dec_meta)
            inflated, inflate_meta = zlib_inflate_until_eof(decoded_buf)
            log["inflate_eof"] = bool(inflate_meta.get("eof", False))
            log["inflate_error"] = inflate_meta.get("error")
            log["unused_tail_len_bytes"] = int(inflate_meta.get("unused_tail_len", 0) or 0)
            inflate_ok = bool(inflate_meta.get("eof", False)) and not inflate_meta.get("error")
            if not inflate_ok:
                attempt_logs.append(log)
                continue
            manifest, representation_bytes, package_meta = _parse_package_bytes(inflated)
            log["package_parse_ok"] = True
            log["manifest_method_name"] = manifest.get("method_name")
            winner = {
                "attempt_id": idx,
                "decode_rule_used": attempt,
                "decode_meta": dec_meta,
                "decoded_zlib_bytes_full": decoded_buf,
                "zlib_bytes_used_meta": inflate_meta,
                "package_bytes": inflated,
                "manifest": manifest,
                "representation_bytes": representation_bytes,
                "package_meta": package_meta,
                "attempt_logs": attempt_logs + [log],
            }
            break
        except Exception as exc:
            log["error"] = str(exc)[:300]
            attempt_logs.append(log)
            continue

    if winner is None:
        summary = [
            {k: row.get(k) for k in ("attempt_id", "rule_name", "init_dimer", "whiten", "mode", "inflate_error", "error")}
            for row in attempt_logs[:12]
        ]
        raise ValueError("Blind decode failed for all supported DNA mappings. First attempts: " + json.dumps(summary, ensure_ascii=False))

    manifest = winner["manifest"]
    representation_bytes = winner["representation_bytes"]
    restored_path, restore_meta = restore_rep(
        representation_bytes,
        out_dir=str(output_dir),
        preferred_stem=safe_stem(manifest.get("original_name") or preferred_stem),
    )
    restored_bytes = read_bytes(restored_path)
    restored_magic = detect_magic(restored_bytes)
    original_sha = manifest.get("original_sha256")
    exact_original_sha256_ok = (sha256_bytes(restored_bytes) == original_sha) if original_sha else None

    report = {
        "created_utc": now_utc_string(),
        "engine": ENGINE_VERSION,
        "decode_design": "minimal_dcp1_package_blind_decode_v7",
        "decode_rule_used": {
            "source": "blind_search_validated_by_zlib_and_package_magic",
            **winner["decode_rule_used"],
        },
        "blind_fallback_used": True,
        "attempts_tested": int(winner["attempt_id"] + 1),
        "attempts_total_supported": len(attempts),
        "attempt_logs": winner["attempt_logs"],
        "manifest_saved_outside_dna": manifest,
        "package": winner["package_meta"],
        "payload": {
            "dna_len_nt": len(dna_text),
            "pad_bits_to_byte": winner["decode_meta"].get("pad_bits_to_byte"),
            "decoded_buffer_len_bytes": winner["decode_meta"].get("bytes_len"),
            "zlib_integrity_ok": True,
            "package_crc32_ok": True,
            # Compatibility label for old UI.
            "payload_crc32_ok": True,
        },
        "inflate": winner["zlib_bytes_used_meta"],
        "restored": {
            "path": str(restored_path),
            "size_bytes": len(restored_bytes),
            "size_human": human_bytes(len(restored_bytes)),
            "sha256": sha256_bytes(restored_bytes),
            "magic": restored_magic.__dict__ if restored_magic else None,
            "restore_meta": restore_meta,
            "exact_original_sha256_ok": exact_original_sha256_ok,
        },
        "runtime_sec": round(time.time() - t0, 6),
    }
    verification = {
        "header_parse_ok": "not_used_minimal_dcp1_v7",
        "blind_decode_ok": True,
        "zlib_integrity_ok": True,
        "package_magic_ok": True,
        "package_crc32_ok": True,
        "payload_crc32_ok": True,
        "blind_fallback_used": True,
        "attempts_tested": int(winner["attempt_id"] + 1),
        "exact_original_sha256_ok": exact_original_sha256_ok,
    }
    report["verification"] = verification
    write_text(Path(output_dir) / "decode_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    if verify_only:
        return {"verification": verification, "report": report}
    return {"output_path": str(restored_path), "report": report, "verification": verification}
