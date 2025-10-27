import streamlit as st
from pathlib import Path
import tempfile
from PIL import Image
import time

from main import run_pipeline_and_refine, health_check

st.set_page_config(page_title="VLM Parser", page_icon="📄")

# --- Health Check ---
st.sidebar.header("🔍 Server Health")
health_status = health_check()
if health_status.get("status") == "ok":
    st.sidebar.success("✅ API is healthy")
else:
    st.sidebar.error("❌ API not healthy")

st.title("📄 VLM Demo - IBM x HarborLab")
st.write("Upload a PDF or PNG, choose processing mode, and download the refined Markdown output.")

mode = st.radio(
    "Select processing mode:",
    options=["pages", "halves"],
    index=0,
    help="'pages' option runs faster but may be less accurate. 'halves' option is slower but provides more precise results."
)

uploaded_file = st.file_uploader("Choose a file", type=["pdf", "png"])

@st.cache_data(show_spinner=False)
def process_file(file_bytes: bytes, filename: str, mode: str):
    suffix = Path(filename).suffix.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / f"input{suffix}"
        with open(input_path, "wb") as f:
            f.write(file_bytes)

        # Convert PNG -> PDF; pass PDFs through
        if suffix == ".png":
            pdf_path = Path(tmpdir) / "converted.pdf"
            Image.open(input_path).convert("RGB").save(pdf_path, "PDF", resolution=100.0)
        elif suffix == ".pdf":
            pdf_path = input_path
        else:
            raise ValueError("Unsupported file type")

        out_md_path = run_pipeline_and_refine(str(pdf_path), mode=mode)
        processed_text = Path(out_md_path).read_text(encoding="utf-8")

    return processed_text, Path(filename).with_suffix(".md").name

if uploaded_file is not None:
    start_time = time.time()
    with st.spinner(f"Processing your file in '{mode}' mode..."):
        processed_text, out_name = process_file(uploaded_file.getvalue(), uploaded_file.name, mode)
    elapsed = time.time() - start_time

    st.success("✅ Processing complete!")

    with st.expander("Preview processed text"):
        st.text_area("Output", processed_text, height=300)

    st.download_button(
        label="⬇️ Download Processed Markdown",
        data=processed_text,
        file_name=out_name,
        mime="text/markdown"
    )

    # --- Show total processing time ---
    st.write(f"⏱️ Total time taken: {elapsed:.2f} seconds")