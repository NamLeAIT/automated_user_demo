# DNA Data Storage Demo — Minimal DCP1 Pipeline

This version uses the requested minimal pipeline:

```text
input file
→ compression / representation search
→ DCP1 compact compressor header + representation bytes
→ zlib framing
→ DNA mapping
```

## Key design decisions

- DNA mapping metadata is **not** stored in DNA.
- Decode performs finite blind search over supported mappings:
  - SIMPLE
  - R0_B9 / R1_B12 / R2_B15 / RINF_B16
  - init dimers: TA, AT, CG, GC
  - whiten: False/True
- Compressor metadata is stored **inside zlib**, not as a separate DNA header.
- The DCP1 header is only 12 bytes:
  - magic: 4 bytes (`DCP1`)
  - version: 1 byte
  - flags: 1 byte
  - method_id: 1 byte
  - extension_id: 1 byte
  - representation_crc32: 4 bytes
- Full metadata, benchmark tables, paths, timing, SHA256, GC and homopolymer stats remain outside DNA in `encode_report.json`.

## Why this is shorter

The older self-contained version used a larger DSP4 header. This DCP1 version removes fields that are not needed for decoding because zlib already provides stream boundary/integrity and the fixed 12-byte package header plus CRC is enough to validate the decoded representation.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Main files

- `app.py`: Streamlit UI
- `dna_storage_core.py`: unified encode/decode core
- `pipelines_v2.py`: compatibility wrapper for the older API
- `compressors_v2.py`: representation/compression candidates
- `dna_codec.py`: DNA mapping rules
- `utils_bits_v2.py`: bit, magic, zlib, and file utilities
