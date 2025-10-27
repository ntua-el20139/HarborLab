# HarborLab Watsonx VLM Pipeline

Turn PDFs into clean Markdown using IBM watsonx.ai vision-language models (VLMs). The project combines a FastAPI service, a Streamlit front-end, and a multi-step document processing pipeline that segments pages, calls docling's VLM pipeline, and post-processes the output with a watsonx.ai refinement pass to normalize Markdown and tables.

HarborLab ships two complementary implementations:

- **Direct watsonx.ai extraction** – `text_extraction.py` kicks off Text Extraction V2 jobs against PDFs already staged in Cloud Object Storage. watsonx.ai handles OCR, layout analysis, and the Markdown/JSON outputs end-to-end.
- **Docling + watsonx.ai pipeline** – The API/UI flow (`main.py`, `app.py`) splits PDFs locally, runs docling's `VlmPipeline` for first-pass Markdown using a watsonx-powered VLM, then refines the result via a watsonx foundation model using custom prompts.

Supporting modules:

- **Frontend** – `app.py` delivers a Streamlit UI for uploading PDFs/PNGs, selecting processing mode (`pages` vs `halves`), and downloading Markdown.
- **API** – `main.py` exposes `/parse` endpoints that orchestrate splitting, VLM inference, and refinement before returning a downloadable `.md`.
- **Pipeline** – `split.py`, `refine.py`, `prompting.py`, and `preprocessing.py` house the PDF segmentation, prompt templates, and optional image cleanup routines.
- **Batch tools** – `text_extraction.py` shows how to launch watsonx Text Extraction V2 jobs against PDFs stored in Cloud Object Storage (COS).

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env  # if you have one, otherwise create manually
```

Populate `.env` with your IBM Cloud credentials:

| Variable | Purpose |
| --- | --- |
| `WATSONX_API_KEY` | API key with access to watsonx.ai foundation models |
| `WATSONX_PROJECT_ID` | watsonx project containing the target model |
| `WATSONX_MODEL_ID` | Vision-Language model for docling VLM pipeline (e.g. `ibm/granite-vision`) |
| `WATSONX_URL` | Base URL for watsonx.ai inference API |
| `HOST`, `PORT` | (Optional) Override FastAPI bind host/port |

### Extra credentials for refinement and COS jobs

`refine.py` and `text_extraction.py` require additional settings:

| Variable | Used in | Description |
| --- | --- | --- |
| `BUCKET_NAME` | `text_extraction.py` | COS bucket that holds PDFs and extraction results |
| `COS_ENDPOINT_URL` | `text_extraction.py` | COS endpoint (e.g. `https://s3.us.cloud-object-storage.appdomain.cloud`) |
| `COS_ACCESS_KEY_ID` / `COS_SECRET_ACCESS_KEY` | `text_extraction.py` | HMAC credentials for COS |

Tesseract OCR and Poppler are required for the preprocessing helpers:

```bash
# macOS (Homebrew)
brew install tesseract poppler

# Ubuntu/Debian
sudo apt-get install tesseract-ocr poppler-utils
```

---

## Running the Services

### FastAPI backend

```bash
python main.py
# or
uvicorn main:app --host 0.0.0.0 --port 8080
```

Endpoints:

- `GET /health` – readiness probe
- `POST /parse?mode=halves|pages` – upload a PDF, receive Markdown
- `POST /parse/halves` / `POST /parse/pages` – convenience wrappers

Example request:

```bash
curl -X POST "http://localhost:8080/parse?mode=halves" \
  -H "Content-Type: application/pdf" \
  --data-binary "@sample.pdf" \
  -o sample.md
```

### Streamlit demo

```bash
streamlit run app.py
```

Visit the provided URL, upload a PDF or PNG, pick a processing mode, and download the refined Markdown. The UI caches conversions per file to avoid re-processing unchanged uploads.

---

## Pipeline Overview

1. **Upload & staging** – Files land in a temporary directory; PNGs convert to PDF (`app.py`).
2. **Splitting strategy** – `split_pdf_pages` or `split_pdf_pages_and_halves` generates page or half-page PDFs to improve VLM focus.
3. **VLM inference** – `run_vlm` configures docling's `VlmPipeline` with watsonx credentials and the custom `ocr_prompt` to extract raw Markdown.
4. **Refinement** – `refine_ocr` chunks the Markdown, feeds chunks into a watsonx foundation model with a repair prompt, and stitches validated Markdown back together.
5. **Cleanup** – Temporary artifacts are deleted; the API returns the final `.md` and Streamlit offers a download.

### Optional preprocessing (image cleanup)

`preprocessing.py` provides a higher-quality, image-first path you can integrate ahead of splitting. For each page it:

- Detects coarse orientation via Tesseract OSD and applies fine-grained deskewing using projection profiles, respecting rotation safety guards.
- Denoises with OpenCV's fast non-local means filter to remove speckle noise.
- Applies adaptive thresholding to sharpen text while keeping low-contrast strokes.
- Blends the denoised and binarized versions to retain gradients yet boost legibility.
- Writes the enhanced pages back into a new PDF so downstream segmentation receives cleaner inputs.

---

## Batch Text Extraction Jobs

`text_extraction.py` demonstrates the **direct watsonx.ai Text Extraction** path. It runs asynchronous jobs backed by COS:

1. Ensures task credentials and a COS connection asset exist.
2. Uploads each PDF from `./pdf`.
3. Launches extraction jobs requesting Markdown, HTML, plaintext, tables JSON, and assembly JSON.
4. Polls job status and downloads results into `./output/<pdf-stem>/`.

Run it after configuring COS credentials:

```bash
python text_extraction.py
```

---

## Development Notes

- The project targets Python 3.10+; adjust tooling accordingly.
- `requirements.txt` contains both backend and frontend dependencies.
- The FastAPI service logs VLM progress; check server logs for troubleshooting.
- Keep IBM Cloud credentials out of version control—use `.env` or a secrets manager.

---

## Troubleshooting

- **401/403 errors** – Verify watsonx API key, project, and model permissions.
- **`RuntimeError: IBM Watson SDK is not available`** – Install `ibm-watsonx-ai` and ensure it matches your Python version.
- **Blank or skewed output** – Confirm Tesseract and Poppler binaries are available; consider enabling preprocessing to deskew scans.
*** End Patch
