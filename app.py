
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dna_storage_core import decode_dna_sequence, encode_file, read_bytes, sha256_bytes
from ui_adapters import (
    SUPPORTED_EXTENSIONS,
    UI_DEFAULTS,
    VALIDATION_HELP,
    build_artifact_zip,
    compression_candidates_df,
    data_profile_df,
    decode_summary_df,
    display_file_preview,
    dna_candidates_df,
    extract_key_metrics,
    flatten_dict,
    format_dna_preview,
    infer_media_kind,
    load_text_preview,
    metrics_to_df,
    render_dataframe,
    render_matplotlib_bar,
    render_matplotlib_scatter,
    render_metric_cards,
    save_uploaded_file,
    validate_uploaded_file,
)

st.set_page_config(
    page_title="DNA Data Storage Demo V1.3",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Page-level style. Edit this CSS if you want visual changes.
# ============================================================
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(250, 250, 250, 0.65);
        border: 1px solid rgba(49, 51, 63, 0.12);
        padding: 0.75rem 0.85rem;
        border-radius: 0.75rem;
    }
    .small-caption { color: #666; font-size: 0.88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧬 DNA Data Storage Demo V1.3")
st.caption(
    "Minimal DCP1 pipeline: compressor metadata is stored as a compact 12-byte header inside zlib; "
    "DNA-rule metadata is not stored and decode uses finite blind search."
)

# ============================================================
# Sidebar controls. These are the easiest values to customize.
# ============================================================
with st.sidebar:
    st.header("Run settings")
    operation_mode = st.selectbox(
        "Operation mode",
        ["exact_recovery", "content_preserving"],
        index=0,
        help="Use exact_recovery for byte-identical restoration when possible. Use content_preserving for lossy image/audio/video representations.",
    )
    strategy = st.selectbox(
        "Strategy",
        [
            "hierarchical_full_automatic",
            "compression_only",
            "dna_rule_only",
            "fixed_baseline",
        ],
        index=0,
    )
    seed = st.text_input("Seed", value="ddss-seed")
    auto_verify = st.checkbox("Run decode verification after encode", value=True)

    st.markdown("---")
    st.header("Preview & table layout")
    preview_layout = st.selectbox(
        "Original/restored preview layout",
        ["stacked", "side_by_side"],
        index=0 if UI_DEFAULTS["preview_layout"] == "stacked" else 1,
        help="stacked puts each preview on its own row; side_by_side shows two columns.",
    )
    show_image_full_width = st.checkbox("Images fill container", value=bool(UI_DEFAULTS["show_image_full_width"]))
    input_image_width = st.slider("Input image width", 120, 900, int(UI_DEFAULTS["input_image_width"]), 20)
    output_image_width = st.slider("Output image width", 120, 900, int(UI_DEFAULTS["output_image_width"]), 20)
    table_height = st.slider("Table height", 220, 800, int(UI_DEFAULTS["table_height"]), 20)
    dna_preview_chars = st.slider("DNA preview characters", 1000, 20000, int(UI_DEFAULTS["dna_preview_chars"]), 1000)

    st.markdown("---")
    st.markdown("### Validation")
    st.caption(VALIDATION_HELP)
    with st.expander("Supported extensions", expanded=False):
        st.code(", ".join(sorted(SUPPORTED_EXTENSIONS)), language="text")

uploaded = st.file_uploader(
    "Upload one input file",
    type=None,
    accept_multiple_files=False,
    help="Upload text, image, audio, video, document, or archive files.",
)

if "run_state" not in st.session_state:
    st.session_state.run_state = None

if uploaded is not None:
    validation = validate_uploaded_file(uploaded)

    with st.expander("Upload validation", expanded=True):
        render_dataframe(metrics_to_df({
            "filename": validation["filename"],
            "extension": validation["extension"],
            "mime": validation["mime"],
            "media_kind": validation["media_kind"],
            "size_bytes": validation["size_bytes"],
            "size_mb": validation["size_mb"],
            "size_limit_mb": validation["size_limit_mb"],
            "extension_allowed": validation["extension_allowed"],
            "mime_allowed": validation["mime_allowed"],
            "size_allowed": validation["size_allowed"],
            "accepted": validation["accepted"],
        }), height=260)

    for err in validation.get("errors", []):
        st.error(err)
    for msg in validation.get("warnings", []):
        st.warning(msg)

    if validation["accepted"]:
        work_root = Path(tempfile.mkdtemp(prefix="dna_demo_v13_"))
        input_path = save_uploaded_file(uploaded, work_root / "input")

        st.subheader("Input preview")
        display_file_preview(
            input_path,
            title="Original input",
            image_width=input_image_width,
            image_use_container_width=show_image_full_width,
            text_height=260,
        )

        input_meta = {
            "filename": input_path.name,
            "suffix": input_path.suffix.lower(),
            "size_bytes": input_path.stat().st_size,
            "sha256": sha256_bytes(read_bytes(input_path)),
            "media_kind": infer_media_kind(input_path),
        }
        with st.expander("Input metadata", expanded=False):
            render_dataframe(metrics_to_df(input_meta), height=220)
            text_preview = load_text_preview(input_path)
            if text_preview:
                st.text_area("Text preview", value=text_preview, height=160, disabled=True)

        run_clicked = st.button("Run automatic DNA storage pipeline", type="primary", use_container_width=True)

        if run_clicked:
            out_dir = work_root / "run_output"
            decode_result: dict[str, Any] | None = None
            restored_path: Path | None = None
            try:
                with st.spinner("Encoding input into DNA..."):
                    result = encode_file(
                        input_path=input_path,
                        output_dir=out_dir,
                        operation_mode=operation_mode,
                        strategy=strategy,
                        seed=seed,
                    )
                report = result["report"]

                if auto_verify:
                    with st.spinner("Running decode verification..."):
                        decoded_dir = work_root / "decoded_output"
                        decode_result = decode_dna_sequence(
                            dna_text=result["dna_sequence"],
                            output_dir=decoded_dir,
                            preferred_stem=input_path.stem,
                            seed=seed,
                            enable_blind_fallback=True,
                            verify_only=False,
                        )
                        restored_path = Path(decode_result["output_path"])

                zip_bytes = build_artifact_zip(work_root)
                st.session_state.run_state = {
                    "work_root": str(work_root),
                    "input_path": str(input_path),
                    "result": result,
                    "report": report,
                    "decode_result": decode_result,
                    "restored_path": str(restored_path) if restored_path else None,
                    "artifact_zip": zip_bytes,
                    "ui": {
                        "preview_layout": preview_layout,
                        "show_image_full_width": show_image_full_width,
                        "input_image_width": input_image_width,
                        "output_image_width": output_image_width,
                        "table_height": table_height,
                        "dna_preview_chars": dna_preview_chars,
                    },
                }
                st.success("Pipeline completed successfully.")
            except Exception as exc:
                st.exception(exc)

state = st.session_state.run_state
if state:
    report = state["report"]
    result = state["result"]
    restored_path = Path(state["restored_path"]) if state.get("restored_path") else None
    ui_state = state.get("ui", {})
    preview_layout = ui_state.get("preview_layout", preview_layout)
    show_image_full_width = ui_state.get("show_image_full_width", show_image_full_width)
    input_image_width = int(ui_state.get("input_image_width", input_image_width))
    output_image_width = int(ui_state.get("output_image_width", output_image_width))
    table_height = int(ui_state.get("table_height", table_height))
    dna_preview_chars = int(ui_state.get("dna_preview_chars", dna_preview_chars))

    st.markdown("---")
    st.subheader("Selected result summary")
    render_metric_cards(extract_key_metrics(report), columns=5)

    with st.expander("Pipeline size accounting", expanded=True):
        package = report.get("package", {})
        selected_comp = report.get("compression", {}).get("selected", {})
        selected_dna = report.get("dna_design", {}).get("selected", {})
        accounting = {
            "Input bytes": report.get("input", {}).get("size_bytes"),
            "Selected method": selected_comp.get("method_name"),
            "Representation bytes": package.get("representation_len_bytes"),
            "DCP1 header bytes": package.get("package_header_len_bytes"),
            "Uncompressed package bytes": package.get("package_uncompressed_size_bytes"),
            "Zlib package bytes": package.get("zlib_size_bytes"),
            "DNA rule": selected_dna.get("rule_name"),
            "Final DNA nt": report.get("dna_design", {}).get("final_dna_len_nt"),
            "Bits/nt": selected_dna.get("bits_per_nt"),
            "Mapping metadata stored in DNA": report.get("dna_design", {}).get("mapping_metadata_stored_in_dna"),
        }
        render_dataframe(metrics_to_df(accounting), height=300)

    summary_left, summary_right = st.columns([1.0, 1.0])
    with summary_left:
        st.markdown("### Input profile")
        render_dataframe(data_profile_df(report), height=table_height)
    with summary_right:
        st.markdown("### Verification")
        render_dataframe(metrics_to_df(report.get("verification", {})), height=table_height)

    tabs = st.tabs([
        "Previews",
        "Compression candidates",
        "DNA rule candidates",
        "DNA payload",
        "Reports & artifacts",
    ])

    with tabs[0]:
        st.markdown("### Original and restored previews")
        input_path = Path(state["input_path"])
        if restored_path and restored_path.exists():
            if preview_layout == "side_by_side":
                left, right = st.columns(2)
                with left:
                    display_file_preview(
                        input_path,
                        title="Original input",
                        image_width=input_image_width,
                        image_use_container_width=show_image_full_width,
                    )
                with right:
                    display_file_preview(
                        restored_path,
                        title="Restored output",
                        image_width=output_image_width,
                        image_use_container_width=show_image_full_width,
                    )
            else:
                display_file_preview(
                    input_path,
                    title="Original input",
                    image_width=input_image_width,
                    image_use_container_width=show_image_full_width,
                )
                st.markdown("---")
                display_file_preview(
                    restored_path,
                    title="Restored output",
                    image_width=output_image_width,
                    image_use_container_width=show_image_full_width,
                )

            decode_result = state.get("decode_result") or {}
            decode_report = decode_result.get("report", {})
            if decode_report:
                with st.expander("Decode summary", expanded=False):
                    render_dataframe(decode_summary_df(decode_report), height=table_height)
        else:
            st.info("Decode verification was not executed or restored file is unavailable.")

    with tabs[1]:
        st.markdown("### Compression candidate table")
        comp_df = compression_candidates_df(report)
        render_dataframe(comp_df, height=table_height)
        if not comp_df.empty:
            chart_df = comp_df.head(15)
            c1, c2 = st.columns(2)
            with c1:
                if "method_name" in chart_df and "size_ratio" in chart_df:
                    st.pyplot(render_matplotlib_bar(chart_df, x="method_name", y="size_ratio", title="Compression size ratio by method"), clear_figure=True)
            with c2:
                if "method_name" in chart_df and "zlib_size_bytes" in chart_df:
                    st.pyplot(render_matplotlib_bar(chart_df, x="method_name", y="zlib_size_bytes", title="Zlib bytes by method"), clear_figure=True)

    with tabs[2]:
        st.markdown("### DNA rule candidate table")
        dna_df = dna_candidates_df(report)
        render_dataframe(dna_df, height=table_height)
        if not dna_df.empty:
            chart_df = dna_df.head(15)
            c1, c2 = st.columns(2)
            with c1:
                if "rule_label" in chart_df and "dna_len_nt" in chart_df:
                    st.pyplot(render_matplotlib_bar(chart_df, x="rule_label", y="dna_len_nt", title="DNA length across top candidates"), clear_figure=True)
            with c2:
                if "rule_label" in chart_df and "score" in chart_df:
                    st.pyplot(render_matplotlib_bar(chart_df, x="rule_label", y="score", title="DNA design score across top candidates"), clear_figure=True)
            if "gc_fraction" in chart_df and "bits_per_nt" in chart_df:
                st.pyplot(render_matplotlib_scatter(chart_df, x="gc_fraction", y="bits_per_nt", title="GC fraction vs bits per nt"), clear_figure=True)

    with tabs[3]:
        st.markdown("### DNA payload")
        dna_sequence = result["dna_sequence"]
        st.code(format_dna_preview(dna_sequence, chunk=120, max_chars=dna_preview_chars), language="text")
        st.download_button(
            "Download DNA sequence (.txt)",
            data=dna_sequence.encode("utf-8"),
            file_name="dna_sequence.txt",
            mime="text/plain",
            use_container_width=True,
        )
        st.download_button(
            "Download encode_report.json",
            data=json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="encode_report.json",
            mime="application/json",
            use_container_width=True,
        )

    with tabs[4]:
        st.markdown("### Selected compression")
        render_dataframe(metrics_to_df(report.get("compression", {}).get("selected", {})), height=table_height)
        st.markdown("### Selected DNA design")
        render_dataframe(metrics_to_df(report.get("dna_design", {}).get("selected", {})), height=table_height)

        with st.expander("Flattened encode report", expanded=False):
            flat = flatten_dict(report)
            flat_df = pd.DataFrame([flat]).T.reset_index()
            flat_df.columns = ["field", "value"]
            render_dataframe(flat_df, height=600)

        st.markdown("### Artifact bundle")
        st.download_button(
            "Download all artifacts (.zip)",
            data=state["artifact_zip"],
            file_name="dna_storage_artifacts_v13.zip",
            mime="application/zip",
            use_container_width=True,
        )

st.markdown("---")
st.caption(
    "UI note: image preview sizes and table heights can be changed in the sidebar or in UI_DEFAULTS inside ui_adapters.py."
)
