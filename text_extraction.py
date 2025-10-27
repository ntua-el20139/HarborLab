import os
import time
from pathlib import Path
from dotenv import load_dotenv

from ibm_watsonx_ai import Credentials, APIClient
from ibm_watsonx_ai.foundation_models.extractions import TextExtractionsV2, TextExtractionsV2ResultFormats
from ibm_watsonx_ai.metanames import TextExtractionsV2ParametersMetaNames as P
from ibm_watsonx_ai.helpers import DataConnection, S3Location

# ---------- 0) Load environment ----------
load_dotenv()

WATSONX_URL = os.getenv("WATSONX_URL")
WATSONX_API_KEY = os.getenv("WATSONX_API_KEY")
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")

BUCKET = os.getenv("BUCKET_NAME")
COS_ENDPOINT_URL = os.getenv("COS_ENDPOINT_URL")
COS_ACCESS_KEY_ID = os.getenv("COS_ACCESS_KEY_ID")
COS_SECRET_ACCESS_KEY = os.getenv("COS_SECRET_ACCESS_KEY")

LOCAL_INPUT_DIR = Path("./pdf")
LOCAL_OUTPUT_DIR = Path("./output")

assert WATSONX_URL and WATSONX_API_KEY and PROJECT_ID, "Missing watsonx.ai env vars."
assert BUCKET and COS_ENDPOINT_URL and COS_ACCESS_KEY_ID and COS_SECRET_ACCESS_KEY, "Missing COS env vars."

# ---------- 1) Init client ----------
credentials = Credentials(url=WATSONX_URL, api_key=WATSONX_API_KEY)
wx_client = APIClient(credentials=credentials, project_id=PROJECT_ID)

# ---------- 2) Ensure Task Credentials exist ----------
# Long-running jobs (like extraction) should use Task Credentials to avoid token expiry.
# Reuse if present, else create one.
try:
    existing_tc = wx_client.task_credentials.get_details(project_id=PROJECT_ID)
    resources = existing_tc.get("resources", []) if isinstance(existing_tc, dict) else []
    if resources:
        print("Using existing task credentials.")
    else:
        raise Exception("No task credentials found in project.")
except Exception:
    print("Storing new task credentials...")
    tc_details = wx_client.task_credentials.store(name="Text Extraction jobs")
    tc_id = wx_client.task_credentials.get_id(tc_details)
    print("Stored task credentials id:", tc_id)

# ---------- 3) Create or reuse a COS Connection Asset ----------
# We’ll try to find a connection with the same name first.
CONN_NAME = f"Connection to Database - bluemixcloudobjectstorage"

def find_existing_connection_id_by_name(name: str):
    try:
        conns = wx_client.connections.get_details()
        if isinstance(conns, dict) and "resources" in conns:
            for res in conns["resources"]:
                if res.get("entity", {}).get("name") == name:
                    return res.get("metadata", {}).get("asset_id")
    except Exception:
        pass
    return None

connection_asset_id = find_existing_connection_id_by_name(CONN_NAME)
if connection_asset_id:
    print("Using existing COS connection:", connection_asset_id)
else:
    # Datasource type name for COS is "cloudobjectstorage"
    datasource_type_id = wx_client.connections.get_datasource_type_uid_by_name("cloudobjectstorage")
    print("Found datasource type id:", datasource_type_id)
    conn_meta_props = {
        wx_client.connections.ConfigurationMetaNames.NAME: CONN_NAME,
        wx_client.connections.ConfigurationMetaNames.DATASOURCE_TYPE: datasource_type_id,
        wx_client.connections.ConfigurationMetaNames.DESCRIPTION: "Connection to external Database",
        wx_client.connections.ConfigurationMetaNames.PROPERTIES: {
            "bucket": BUCKET,
            "access_key": COS_ACCESS_KEY_ID,
            "secret_key": COS_SECRET_ACCESS_KEY,
            "iam_url": "https://iam.cloud.ibm.com/identity/token",
            "url": COS_ENDPOINT_URL,
        },
    }
    conn_details = wx_client.connections.create(meta_props=conn_meta_props)
    connection_asset_id = wx_client.connections.get_id(conn_details)
    print("Created COS connection:", connection_asset_id)

# ---------- 4) Helper: run TextExtraction V2 on each PDF ----------
def run_text_extraction(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    extraction = TextExtractionsV2(api_client=wx_client, project_id=PROJECT_ID)

    # Common parameters for all jobs
    parameters = {
        P.MODE: "high_quality",
        P.OCR_MODE: "enabled",
        P.LANGUAGES: ["en"],
        P.AUTO_ROTATION_CORRECTION: True,
        P.OUTPUT_TOKENS_AND_BBOX: True,
        P.CREATE_EMBEDDED_IMAGES: "enabled_placeholder",
        # P.KVP_MODE: "invoice",
        # P.OUTPUT_DPI: 150,
        # P.SEMANTIC_CONFIG: {...}
    }

    # Request multiple outputs at once
    result_formats = [
        TextExtractionsV2ResultFormats.MARKDOWN,
        TextExtractionsV2ResultFormats.TABLES_JSON,
        TextExtractionsV2ResultFormats.HTML,
        TextExtractionsV2ResultFormats.PLAIN_TEXT,
        TextExtractionsV2ResultFormats.ASSEMBLY_JSON
    ]

    # Prepare a DataConnection used just for uploading local files to COS
    # (We point S3Location at "." and specify remote_name per file.)
    upload_dc = DataConnection(
        connection_asset_id=str(connection_asset_id),
        location=S3Location(bucket=str(BUCKET), path=".")
    )
    upload_dc.set_client(wx_client)

    file_paths = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
    if not file_paths:
        print("No PDFs found under:", input_dir)
        return

    for file_path in file_paths:
        if file_path.name == ".DS_Store":
            continue

        print(f"\n=== Processing: {file_path.name} ===")

        # 4.1 Upload local file to COS (keeps the same filename)
        upload_dc.write(data=str(file_path), remote_name=file_path.name)

        # 4.2 Build document reference (points to the uploaded PDF)
        document_reference = DataConnection(
            connection_asset_id=str(connection_asset_id),
            location=S3Location(bucket=str(BUCKET), path=file_path.name)
        )

        # 4.3 Build results reference pointing to a DIRECTORY prefix in COS
        # We keep each job in its own folder: text_extraction_{stem}/
        cos_results_prefix = f"text_extraction_{file_path.stem}/"
        results_reference = DataConnection(
            connection_asset_id=str(connection_asset_id),
            location=S3Location(bucket=str(BUCKET), path=cos_results_prefix)
        )

        # 4.4 Kick off the V2 job
        details = extraction.run_job(
            document_reference=document_reference,
            results_reference=results_reference,
            parameters=parameters,
            result_formats=result_formats,
        )

        job_id = extraction.get_job_id(details)
        print("Job ID:", job_id)

        # 4.5 Poll job status
        while True:
            status_json = extraction.get_job_details(extraction_job_id=job_id)
            status = status_json["entity"]["results"]["status"]
            print("status:", status)
            if status == "failed":
                print("Job failed:", status_json)
                break
            if status != "completed":
                time.sleep(5)
            else:
                break

        # 4.6 Download results to local per-file folder
        if status == "completed":
            res_ref = extraction.get_results_reference(extraction_job_id=job_id)
            local_out_dir = output_dir / file_path.stem
            local_out_dir.mkdir(parents=True, exist_ok=True)
            # Download ALL files produced for this job into local_out_dir
            res_ref.download_folder(local_dir=str(local_out_dir))
            print("Saved outputs to:", local_out_dir)

# ---------- 5) Run ----------
if __name__ == "__main__":
    run_text_extraction(LOCAL_INPUT_DIR, LOCAL_OUTPUT_DIR)