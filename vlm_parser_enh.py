import os
import sys
import time
import tesserocr
import logging
from pathlib import Path
import requests
import tempfile
import shutil
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import VlmPipelineOptions
from docling.datamodel.pipeline_options_vlm_model import ApiVlmOptions, ResponseFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from prompting import ocr_prompt
from dotenv import load_dotenv
from split import split_pdf_pages_and_halves
from refine import refine_ocr
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import PlainTextResponse, JSONResponse
import uvicorn

load_dotenv()
API_KEY = os.getenv("WATSONX_API_KEY")
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")
os.environ["TESSDATA_PREFIX"] = "/opt/homebrew/share/tessdata"

print("Tessdata prefix:", os.environ["TESSDATA_PREFIX"])
print("Available languages:", tesserocr.get_languages())

_log = logging.getLogger(__name__)

app = FastAPI(title="VLM Parser API", version="1.0.0")


def parse_and_refine(input_pdf_path: str) -> str:
    """
    Wrapper that runs the existing pipeline on a single PDF and returns the final text.
    It uses `vlm_option` and then `refine_ocr` on the produced txt file, finally
    reading and returning the (possibly refined) text content.
    """
    out_txt = vlm_option(input_pdf_path, API_KEY, PROJECT_ID)
    # refine_ocr writes changes in-place (based on current usage pattern). Run it, then read file.
    refine_ocr(out_txt)
    with open(out_txt, "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/parse", response_class=PlainTextResponse)
async def parse_pdf(file: UploadFile = File(...)):
    """Upload a PDF; returns the extracted+refined text as plain text.

    cURL example:
      curl -X POST "http://localhost:8000/parse" \
           -H "accept: text/plain" \
           -H "Content-Type: multipart/form-data" \
           -F "file=@/path/to/input.pdf"
    """
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail=f"Unsupported content type: {file.content_type}. Please upload a PDF.")

    # Persist upload to a temporary file
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp_path = tmp.name
            content = await file.read()
            tmp.write(content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    try:
        text = parse_and_refine(tmp_path)
        return text
    except requests.HTTPError as e:
        # Bubble up external API errors clearly
        raise HTTPException(status_code=502, detail=f"Upstream service error: {str(e)}")
    except Exception as e:
        _log.exception("Unhandled error while parsing PDF")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

def watsonx_vlm_options(model: str, prompt: str, api_key, project_id):

    def _get_iam_access_token(api_key: str) -> str:
        res = requests.post(
            url="https://iam.cloud.ibm.com/identity/token",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data=f"grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={api_key}",
        )
        res.raise_for_status()
        api_out = res.json()
        return api_out["access_token"]

    options = ApiVlmOptions(
        url="https://eu-de.ml.cloud.ibm.com/ml/v1/text/chat?version=2023-05-29",  # type: ignore
        params=dict(
            model_id=model,
            project_id=project_id,
            parameters=dict(
                max_new_tokens=400,
            ),
        ),
        headers={
            "Authorization": "Bearer " + _get_iam_access_token(api_key=api_key),
        },
        prompt=prompt,
        timeout=1000,
        response_format=ResponseFormat.HTML,
    )
    return options

def vlm_option(input_doc_path, api_key, project_id):
    logging.basicConfig(level=logging.INFO)

    pipeline_options = VlmPipelineOptions(enable_remote_services=True)  # <-- required
    pipeline_options.vlm_options = watsonx_vlm_options(
        model=str(os.getenv("WATSONX_MODEL_ID")),
        prompt=ocr_prompt(),
        api_key=api_key,
        project_id=project_id
    )
    pipeline_options.force_backend_text = True

    # Create the DocumentConverter once; reuse per half
    doc_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                pipeline_cls=VlmPipeline,
            )
        }
    )

    input_path = Path(input_doc_path)
    outdir = Path(input_path.stem)
    print(f"Creating output directory: {outdir}")
    os.makedirs(outdir, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="pdf_halves_"))

    try:
        # 1) Split into halves inside tmpdir (keeps your naming)
        halves = split_pdf_pages_and_halves(
            str(input_path),
            output_prefix=str(outdir)
        )

        # 2) Convert each half and concatenate text
        parts = []
        for half_pdf in halves:
            conv_result = doc_converter.convert(half_pdf)
            parts.append(conv_result.document.export_to_text().rstrip() + "\n\n")

        combined = "\nDOCUMENT SPLIT\n".join(parts)

        # 3) Save ONE txt inside output folder
        out_txt = f"{outdir}/result.txt"
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(combined)

        print("Now we save the html files")  # kept your print
        print(f"Saved combined text to: {out_txt}")

    finally:
        # Clean temp halves
        shutil.rmtree(tmpdir, ignore_errors=True)
    
    return out_txt


if __name__ == "__main__":
    # If a single PDF path is provided, keep CLI behavior for convenience.
    # Otherwise, start the FastAPI server.
    start_time = time.time()

    if len(sys.argv) == 2 and sys.argv[1].lower().endswith(".pdf"):
        out_txt = vlm_option(sys.argv[1], API_KEY, PROJECT_ID)
        print("\nRefining OCR output...")
        refine_ocr(out_txt)
        print("Total time taken: %.2f seconds" % (time.time() - start_time))
        print(f"Output written to: {out_txt}")
    else:
        # Run API server
        host = os.getenv("HOST", "0.0.0.0")
        port = int(os.getenv("PORT", "8000"))
        print(f"Starting API server on http://{host}:{port}")
        uvicorn.run("vlm_parser_enh:app", host=host, port=port, reload=False)