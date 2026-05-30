"""
LangExtract + Ollama — Streamlit UI
Upload a .txt file, extract structured data via a local qwen3 model.
"""

import json
import os
import textwrap
import time
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="LangExtract · Local",
    page_icon="🔬",
    layout="wide",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

with st.sidebar:
    st.header("⚙️ Settings")

    model_id = st.text_input("Ollama model", value="qwen3", help="Any model tag available in your Ollama instance")
    ollama_url = st.text_input("Ollama URL", value=OLLAMA_URL)

    extraction_passes = st.slider("Extraction passes", 1, 5, 1, help="More passes = higher recall, slower")
    max_workers = st.slider("Parallel workers", 1, 10, 4)
    max_char_buffer = st.slider("Chunk size (chars)", 500, 5000, 2000, step=500)

    st.divider()
    st.caption(f"Ollama endpoint: `{ollama_url}`")

# ── Main ─────────────────────────────────────────────────────────────────────

st.title("🔬 LangExtract")
st.markdown("Upload a text file → extract structured entities with a **local LLM** (Ollama).")

# ── Prompt ───────────────────────────────────────────────────────────────────

DEFAULT_PROMPT = textwrap.dedent("""\
    Extract all named entities (people, organizations, locations, dates, monetary amounts) in order of appearance.
    Use exact text for extractions. Do not paraphrase or overlap entities.
    Provide meaningful attributes for each entity to add context.""")

prompt = st.text_area(
    "Extraction prompt",
    value=DEFAULT_PROMPT,
    height=120,
    help="Describe what you want to extract from the document.",
)

# ── Example (optional) ──────────────────────────────────────────────────────

with st.expander("📝 Few-shot example (optional but recommended)"):
    st.markdown("Providing an example helps the model understand the structure you expect.")

    example_text = st.text_area(
        "Example source text",
        value="Apple Inc. reported $94.8 billion in revenue for Q1 2024, announced by CEO Tim Cook in Cupertino.",
        height=80,
        key="ex_text",
    )

    default_extractions = json.dumps([
        {"extraction_class": "organization", "extraction_text": "Apple Inc.", "attributes": {"type": "corporation"}},
        {"extraction_class": "monetary_amount", "extraction_text": "$94.8 billion", "attributes": {"context": "Q1 2024 revenue"}},
        {"extraction_class": "date", "extraction_text": "Q1 2024", "attributes": {"type": "fiscal quarter"}},
        {"extraction_class": "person", "extraction_text": "Tim Cook", "attributes": {"role": "CEO"}},
        {"extraction_class": "location", "extraction_text": "Cupertino", "attributes": {"type": "city"}},
    ], indent=2)

    example_extractions_raw = st.text_area(
        "Example extractions (JSON array)",
        value=default_extractions,
        height=220,
        key="ex_extractions",
    )

# ── File upload ──────────────────────────────────────────────────────────────

uploaded = st.file_uploader(
    "Drop your text file here",
    type=["txt", "md", "csv", "log", "json", "xml", "html"],
    help="Plain-text files up to ~50 MB.",
)

# ── Run ──────────────────────────────────────────────────────────────────────

if uploaded is not None:
    raw_bytes = uploaded.read()
    try:
        input_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        input_text = raw_bytes.decode("latin-1")

    with st.expander("📄 Preview (first 3 000 chars)"):
        st.text(input_text[:3000])

    st.info(f"**{uploaded.name}** — {len(input_text):,} characters")

    if st.button("🚀 Extract", type="primary", use_container_width=True):

        # Late import so container starts fast even if langextract is slow to load
        import langextract as lx

        # Build examples list
        examples = []
        try:
            parsed = json.loads(example_extractions_raw)
            if isinstance(parsed, list) and len(parsed) > 0 and example_text.strip():
                extractions = [
                    lx.data.Extraction(
                        extraction_class=e["extraction_class"],
                        extraction_text=e["extraction_text"],
                        attributes=e.get("attributes", {}),
                    )
                    for e in parsed
                ]
                examples.append(lx.data.ExampleData(text=example_text, extractions=extractions))
        except (json.JSONDecodeError, KeyError, TypeError):
            st.warning("Could not parse the few-shot example — running without it.")

        # Run extraction
        with st.spinner("Running extraction (this can take a while with local models)..."):
            t0 = time.perf_counter()
            try:
                result = lx.extract(
                    text_or_documents=input_text,
                    prompt_description=prompt,
                    examples=examples if examples else None,
                    model_id=model_id,
                    model_url=ollama_url,
                    extraction_passes=extraction_passes,
                    max_workers=max_workers,
                    max_char_buffer=max_char_buffer,
                )
                elapsed = time.perf_counter() - t0
            except Exception as exc:
                st.error(f"Extraction failed: {exc}")
                st.stop()

        st.success(f"Done in **{elapsed:.1f} s** — {len(result.extractions)} extractions found.")

        # ── Results ──────────────────────────────────────────────────────

        tab_table, tab_json, tab_viz = st.tabs(["📊 Table", "🗂️ JSON", "🎨 Visualization"])

        with tab_table:
            rows = []
            for e in result.extractions:
                rows.append({
                    "class": e.extraction_class,
                    "text": e.extraction_text,
                    "grounded": e.char_interval is not None,
                    **{f"attr:{k}": v for k, v in (e.attributes or {}).items()},
                })
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.info("No extractions returned.")

        with tab_json:
            jsonl_rows = []
            for e in result.extractions:
                jsonl_rows.append({
                    "extraction_class": e.extraction_class,
                    "extraction_text": e.extraction_text,
                    "attributes": e.attributes,
                    "char_interval": list(e.char_interval) if e.char_interval else None,
                })
            st.json(jsonl_rows)

            st.download_button(
                "⬇️ Download JSON",
                data=json.dumps(jsonl_rows, indent=2, ensure_ascii=False),
                file_name=f"{Path(uploaded.name).stem}_extractions.json",
                mime="application/json",
            )

        with tab_viz:
            # Save to temp file for visualization
            output_dir = Path("/tmp/langextract")
            output_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = output_dir / "results.jsonl"

            lx.io.save_annotated_documents([result], output_name="results.jsonl", output_dir=str(output_dir))

            try:
                html_content = lx.visualize(str(jsonl_path))
                html_str = html_content.data if hasattr(html_content, "data") else str(html_content)
                st.components.v1.html(html_str, height=700, scrolling=True)

                st.download_button(
                    "⬇️ Download HTML visualization",
                    data=html_str,
                    file_name=f"{Path(uploaded.name).stem}_visualization.html",
                    mime="text/html",
                )
            except Exception as exc:
                st.warning(f"Visualization generation failed ({exc}). The table/JSON tabs still have your results.")

else:
    st.markdown(
        """
        <div style="border: 2px dashed #555; border-radius: 12px; padding: 60px 20px;
                    text-align: center; color: #888; margin-top: 2rem;">
            <p style="font-size: 1.3rem;">📂 Drop a <code>.txt</code> file above to get started</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
