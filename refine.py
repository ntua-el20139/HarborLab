import os, json, pathlib, re
from typing import Any, Dict, Optional, List
from prompting import build_repair_prompt
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from dotenv import load_dotenv
load_dotenv()

_SDK_AVAILABLE = False
try:
    _SDK_AVAILABLE = True
except Exception:
    _SDK_AVAILABLE = False


def init_model(
    api_key: Optional[str] = None,
    url: Optional[str] = None,
    project_id: Optional[str] = None,
    model_id: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
):
    api_key = api_key or os.getenv("WATSONX_API_KEY")
    url = url or os.getenv("WATSONX_URL")
    project_id = project_id or os.getenv("WATSONX_PROJECT_ID")
    model_id = model_id or os.getenv("WATSONX_MODEL_ID")
    params = params or {
        "decoding_method": "greedy",
        "max_new_tokens": 8192,
        "min_new_tokens": 1,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        # Keep stop sequence if your prompt expects it; harmless if absent in output
        "stop_sequences": ["MARKDOWN>>>"],
    }
    print(f"Using model_id: {model_id}")

    if not api_key or not project_id:
        raise ValueError("Missing credentials: set WATSONX_API_KEY and WATSONX_PROJECT_ID env vars.")

    if not _SDK_AVAILABLE:
        raise RuntimeError("IBM Watson SDK is not available. Ensure it is installed and accessible.")

    creds = Credentials(api_key=api_key, url=url)  # type: ignore
    model = ModelInference(model_id=model_id, params=params, credentials=creds, project_id=project_id)  # type: ignore
    return model


def generate_text(model, prompt: str) -> str:
    if isinstance(model, dict) and model.get("_mock"):
        return "# Corrected Markdown (MOCK)\n\n" + prompt[:200] + "...\n"

    try:
        if hasattr(model, "generate"):
            result = model.generate(prompt=prompt)  # type: ignore
        elif hasattr(model, "generate_text"):
            result = model.generate_text(prompt=prompt)  # type: ignore
        else:
            raise RuntimeError("Model object lacks 'generate'/'generate_text' methods.")
    except Exception as e:
        raise RuntimeError(f"watsonx.ai generation failed: {e}")

    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        if "results" in result and result["results"]:
            first = result["results"][0]
            if isinstance(first, dict) and "generated_text" in first:
                return first["generated_text"]
        if "generated_text" in result:
            return result["generated_text"]
        return json.dumps(result, ensure_ascii=False)
    return str(result)


def save_text(content: str, out_path: str) -> str:
    path = pathlib.Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return str(path.resolve())



# Match one or more wrapped MARKDOWN blocks (greedy-safe)
_MARKDOWN_BLOCKS_RE = re.compile(r"(?s)<<<MARKDOWN\s*(.*?)\s*MARKDOWN>>>")

def extract_markdown_blocks(text: str) -> List[str]:
    """
    Return ALL inner blocks between <<<MARKDOWN ... MARKDOWN>>>.
    If none exist, return a single element list with the whole text (stripped).
    """
    blocks = _MARKDOWN_BLOCKS_RE.findall(text)
    if blocks:
        return [b.strip() for b in blocks if b.strip() != ""]
    return [text.strip()]

def compute_prompt_overhead() -> int:
    """
    Estimate static overhead of build_repair_prompt("") and add a cushion.
    """
    empty_prompt = build_repair_prompt("")
    return len(empty_prompt) + 512  # safety cushion

def chunk_text_by_lines(text: str, max_chunk_chars: int) -> List[str]:
    """
    Split 'text' into chunks not exceeding max_chunk_chars,
    NEVER breaking a line. If a line exceeds the limit alone,
    it becomes its own chunk (may still exceed hard model limits).
    """
    lines = text.splitlines(keepends=False)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for line in lines:
        line_cost = len(line) + (1 if current else 0)  # +1 for newline when joining

        if current and (current_len + line_cost) > max_chunk_chars:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            if not current:
                current = [line]
                current_len = len(line)
            else:
                current.append(line)
                current_len += line_cost

        if len(line) > max_chunk_chars and len(current) == 1:
            # Keep very long line intact as its own chunk
            chunks.append("\n".join(current))
            current = []
            current_len = 0

    if current:
        chunks.append("\n".join(current))
    return chunks


def refine_ocr(
    file_path: str,
    max_prompt_chars: int = 120_000,  # tune for your model’s input limit
    wrap_all: bool = True,            # set False if you never want a global wrapper
) -> None:
    """
    Read the raw Markdown, split into line-preserving chunks sized to fit the model prompt,
    process each chunk independently with build_repair_prompt(...), extract wrapped content
    if present (fallback to raw output otherwise), then assemble and save.

    If wrap_all=True, the final file is wrapped once with <<<MARKDOWN ... MARKDOWN>>>.
    """
    raw_text = pathlib.Path(file_path).read_text(encoding="utf-8")

    # Compute allowable chunk size after accounting for prompt template overhead.
    overhead = compute_prompt_overhead()
    if max_prompt_chars <= overhead + 1000:
        raise ValueError(
            f"max_prompt_chars={max_prompt_chars} too small for prompt overhead ({overhead})."
        )
    max_chunk_chars = max_prompt_chars - overhead

    # Chunk the input by full lines
    chunks = chunk_text_by_lines(raw_text, max_chunk_chars)
    if not chunks:
        raise ValueError("Input file is empty.")

    model = init_model()
    partial_markdowns: List[str] = []

    for idx, chunk in enumerate(chunks, 1):
        prompt = build_repair_prompt(chunk)
        ans = generate_text(model, prompt)

        # Extract one or more markdown blocks if present; else use whole text
        blocks = extract_markdown_blocks(ans)
        # If the model returned multiple wrapped blocks for a chunk, join them with a newline
        partial_markdowns.append("\n".join(b for b in blocks if b))

    combined_body = ("\n".join(s for s in partial_markdowns if s)).rstrip()

    if wrap_all:
        final_text = f"<<<MARKDOWN\n{combined_body}\nMARKDOWN>>>"
    else:
        final_text = combined_body

    outp = save_text(final_text, f"{file_path.rsplit('.', 1)[0]}_corrected.md")
    print(f"Saved corrected markdown to: {outp}")
