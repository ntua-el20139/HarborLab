import os
import logging
from pathlib import Path
import requests
import tempfile
import shutil
from typing import Optional

from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import VlmPipelineOptions
from docling.datamodel.pipeline_options_vlm_model import ApiVlmOptions, ResponseFormat
from docling.document_converter import DocumentConverter, PdfFormatOption

from prompting import ocr_prompt
from dotenv import load_dotenv
from split import split_pdf_pages_and_halves, split_pdf_pages
from refine import refine_ocr

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
import uvicorn

load_dotenv()
API_KEY = os.getenv("WATSONX_API_KEY")
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")

_log = logging.getLogger(__name__)

app = FastAPI(title="VLM Parser API", version="1.0.0")


def watsonx_vlm_options(model: str, prompt: str, api_key, project_id):
    def _get_iam_access_token(api_key: str) -> str:
        res = requests.post(
            url="https://iam.cloud.ibm.com/identity/token",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data=f"grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={api_key}",
        )
        res.raise_for_status()
        api_out = res.json()
        return api_out["access_token"]

    options = ApiVlmOptions(
        url="https://us-south.ml.cloud.ibm.com/ml/v1/text/chat?version=2023-05-29",  # type: ignore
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


def run_vlm(
    input_doc_path: str,
    api_key,
    project_id,
    *,
    mode: str = "halves",
    workdir: Path,
    final_path: Optional[Path] = None,
) -> Path:
    """
    Run the VLM pipeline using a temp working directory for intermediates,
    and write the final markdown to `final_path` if provided, otherwise next to the input PDF.

    Returns the Path to the final markdown file.
    """
    logging.basicConfig(level=logging.INFO)

    pipeline_options = VlmPipelineOptions(enable_remote_services=True)
    pipeline_options.vlm_options = watsonx_vlm_options(
        model=str(os.getenv("WATSONX_MODEL_ID")),
        prompt=ocr_prompt(),
        api_key=api_key,
        project_id=project_id,
    )
    pipeline_options.force_backend_text = True

    doc_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                pipeline_cls=VlmPipeline,
            )
        }
    )

    input_path = Path(input_doc_path)

    # All intermediates go under workdir (will be removed at the end)
    splits_dir = workdir / (input_path.stem + "_splits")
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Decide where to write the final .md (default: next to input file, which is a temp path for uploads)
    final_md = Path(final_path) if final_path else input_path.with_suffix(".md")

    parts = []
    if mode == "pages":
        page_paths = split_pdf_pages(str(input_path), output_prefix=str(splits_dir))
        for page_pdf in page_paths:
            conv_result = doc_converter.convert(page_pdf)
            parts.append(conv_result.document.export_to_markdown().rstrip() + "\n")
        combined = "\n===== PAGE BREAK =====\n".join(parts)
    else:
        halves = split_pdf_pages_and_halves(str(input_path), output_prefix=str(splits_dir))
        for half_pdf in halves:
            conv_result = doc_converter.convert(half_pdf)
            parts.append(conv_result.document.export_to_markdown().rstrip() + "\n")
        combined = "\nDOCUMENT SPLIT\n".join(parts)

    with open(final_md, "w", encoding="utf-8") as f:
        f.write(combined)

    _log.info("Finished initial VLM processing; Starting refinement step...")
    return final_md


def run_pipeline_and_refine(input_pdf_path: str, mode: str = "halves", final_path: Optional[Path] = None) -> Path:
    """
    Run selected pipeline with all intermediates in a temp dir; save final markdown to `final_path`
    if provided, else next to the input PDF. Returns the Path to the final markdown.
    """
    workdir = Path(tempfile.mkdtemp(prefix="vlm_work_"))
    try:
        out_md_path = run_vlm(
            input_pdf_path,
            API_KEY,
            PROJECT_ID,
            mode=mode,
            workdir=workdir,
            final_path=final_path,
        )
        corrected_path = refine_ocr(str(out_md_path))
        if corrected_path and Path(corrected_path) != out_md_path and Path(corrected_path).exists():
            # Overwrite the intended final path with corrected content
            shutil.move(str(corrected_path), str(out_md_path))
            _log.info(f"Refinement complete; Produced final markdown.")
        return out_md_path
    finally:
        # Wipe ALL intermediates in workdir
        shutil.rmtree(workdir, ignore_errors=True)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/parse")
async def parse_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    mode: str = "halves"
):
    """
    Upload a PDF and receive the extracted+refined markdown as a file download.
    - All intermediates are ephemeral and deleted.
    - The final .md is written to a temp location, returned to the client, and then deleted.
    - Nothing is persisted on the server.
    """
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail=f"Unsupported content type: {file.content_type}. Please upload a PDF.")

    if mode not in {"halves", "pages"}:
        raise HTTPException(status_code=400, detail="Invalid mode. Use 'halves' or 'pages'.")

    # Save the uploaded bytes to a temp PDF (server-side)
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(await file.read())
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    # Prepare a temp path for the final markdown (next to the temp PDF)
    out_md_temp = tmp_path.with_suffix(".md")

    try:
        # Run pipeline; this writes the final .md to out_md_temp (either by default or via final_path)
        out_md_path = run_pipeline_and_refine(str(tmp_path), mode=mode, final_path=out_md_temp)

        # Name the download based on the original filename
        download_name = Path(file.filename or "document").with_suffix(".md").name

        # Schedule cleanup of both temp PDF and final .md after response is sent
        def _cleanup():
            for p in (tmp_path, out_md_path):
                try:
                    Path(p).unlink(missing_ok=True)
                except Exception:
                    pass

        background_tasks.add_task(_cleanup)

        # Return the .md file as a downloadable response
        return FileResponse(
            path=str(out_md_path),
            media_type="text/markdown",
            filename=download_name
        )

    except requests.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {str(e)}")
    except Exception as e:
        _log.exception("Unhandled error while parsing PDF")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
    # no `finally` that deletes tmp_path here — cleanup is handled in BackgroundTasks


@app.post("/parse/halves")
async def parse_pdf_halves(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    return await parse_pdf(background_tasks, file=file, mode="halves")


@app.post("/parse/pages")
async def parse_pdf_pages(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    return await parse_pdf(background_tasks, file=file, mode="pages")


if __name__ == "__main__":
    # Run API server
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    print(f"Starting API server on http://{host}:{port}")
    uvicorn.run("main:app", host=host, port=port, reload=False)