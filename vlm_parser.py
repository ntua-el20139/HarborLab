import os
import sys
import tesserocr
import logging
from pathlib import Path
import requests
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import VlmPipelineOptions
from docling.datamodel.pipeline_options_vlm_model import ApiVlmOptions, ResponseFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from prompting import ocr_prompt
from dotenv import load_dotenv
from split import split_pdf_pages
from refine import refine_ocr


load_dotenv()
API_KEY = os.getenv("WATSONX_API_KEY")
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")
os.environ["TESSDATA_PREFIX"] = "/opt/homebrew/share/tessdata"

print("Tessdata prefix:", os.environ["TESSDATA_PREFIX"])
print("Available languages:", tesserocr.get_languages())

_log = logging.getLogger(__name__)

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


def vlm_option(input_doc_path,api_key,project_id):
    logging.basicConfig(level=logging.INFO)

    pipeline_options = VlmPipelineOptions(
        enable_remote_services=True  # <-- this is required!
    )

    pipeline_options.vlm_options = watsonx_vlm_options(
        model=str(os.getenv("WATSONX_MODEL_ID")),
        prompt=ocr_prompt(),
        api_key=api_key,
        project_id=project_id
    )

    pipeline_options.force_backend_text=True

    # Create the DocumentConverter and launch the conversion.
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

    page_paths = split_pdf_pages(
        str(input_path),
        output_prefix=str(outdir)
    )

    parts = []
    per_page_txt_dir = outdir / "page_txt"
    per_page_txt_dir.mkdir(exist_ok=True)

    print("Converting each page individually...")
    for idx, page_pdf in enumerate(page_paths, start=1):
        conv_result = doc_converter.convert(page_pdf)
        page_text = conv_result.document.export_to_text().rstrip()

        # Save per-page text (optional but useful for debugging)
        page_txt_path = per_page_txt_dir / f"page{idx}.txt"
        with open(page_txt_path, "w", encoding="utf-8") as f:
            f.write(page_text)

        parts.append(page_text + "\n")

    # Combine all page texts into a single result.txt to preserve original behavior
    combined_txt = "\n===== PAGE BREAK =====\n".join(parts)
    out_txt = f"{outdir}/result.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(combined_txt)

    print("Now we save the files")
    return out_txt


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python vlm_parser_enh.py <input.pdf>")
        sys.exit(1)

    output_txt = vlm_option(sys.argv[1], API_KEY, PROJECT_ID)
    
    print("\nRefining OCR output...")
    refine_ocr(output_txt)