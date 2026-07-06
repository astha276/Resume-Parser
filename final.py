#!/usr/bin/env python3
"""
Resume Parser API — FastAPI wrapper
POST /parse-resume  →  multipart file upload  →  JSON body

Supports: PDF, DOCX, DOC, Images (PNG, JPG, JPEG, WEBP, TIFF, BMP), TXT, MD
"""

import os
import sys
import json
import base64
import mimetypes
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

# ── dependency check ──────────────────────────────────────────────────────────
try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    sys.exit("❌  google-genai not installed.\n   Run: pip install google-genai")

try:
    import fitz  # PyMuPDF — PDF → images
except ImportError:
    fitz = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

# ── Gemini setup ──────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL   = "gemini-2.5-flash"

# ── extraction prompt ─────────────────────────────────────────────────────────
EXTRACTION_PROMPT = """
You are an expert resume / CV parser. Analyze the resume content provided and extract
ALL information with high accuracy, preserving semantic meaning.

Return a single, valid JSON object with EXACTLY this structure.
Every key listed below MUST be present in the output.
If a value is not found in the resume, use null for strings/dates and [] for arrays.
Do NOT omit any key under any circumstance.

{
  "name": "string or null  (full name of the candidate)",
  "email": "string or null",
  "phone": "string or null  (primary phone number)",
  "dateOfBirth": "string or null  (format: YYYY-MM-DD if found, else null)",
  "gender": "string or null  (e.g. Male / Female / Non-binary)",
  "currentAddress": "string or null  (full current address if mentioned)",
  "permanentAddress": "string or null  (permanent/home address if mentioned)",
  "skills": ["list of skill strings, or empty array"],
  "workExperience": [
    {
      "company": "string or null",
      "designation": "string or null  (job title / role)",
      "startDate": "string or null  (as written in resume)",
      "endDate": "string or null  (as written, or null if current)",
      "current": true or false,
      "description": "string or null  (responsibilities and achievements combined as a paragraph)"
    }
  ],
  "education": [
    {
      "institution": "string or null",
      "degree": "string or null  (e.g. B.Tech, MBA, B.Sc)",
      "fieldOfStudy": "string or null  (e.g. Computer Science)",
      "startYear": "string or null  (year only)",
      "endYear": "string or null  (year only, or 'Present')",
      "grade": "string or null  (GPA, percentage, or grade as written)"
    }
  ]
}

IMPORTANT RULES:
- Every key in the schema above MUST appear in the output, even if the value is null or [].
- Do NOT add extra keys not listed above.
- Do NOT invent or hallucinate information not present in the resume.
- Preserve original date/year strings; do not reformat them except dateOfBirth → YYYY-MM-DD.
- For workExperience[].current: set true if the end date is missing or says 'Present'/'Current'.
- Output ONLY the raw JSON. No markdown fences, no preamble, no commentary.
"""

# ── schema defaults ───────────────────────────────────────────────────────────
TOP_LEVEL_DEFAULTS = {
    "name":             None,
    "email":            None,
    "phone":            None,
    "dateOfBirth":      None,
    "gender":           None,
    "currentAddress":   None,
    "permanentAddress": None,
    "skills":           [],
    "workExperience":   [],
    "education":        [],
}

WORK_EXP_DEFAULTS = {
    "company":     None,
    "designation": None,
    "startDate":   None,
    "endDate":     None,
    "current":     False,
    "description": None,
}

EDUCATION_DEFAULTS = {
    "institution":  None,
    "degree":       None,
    "fieldOfStudy": None,
    "startYear":    None,
    "endYear":      None,
    "grade":        None,
}

FIELD_TYPES = {
    "name":             str,
    "email":            str,
    "phone":            str,
    "dateOfBirth":      str,
    "gender":           str,
    "currentAddress":   str,
    "permanentAddress": str,
    "skills":           list,
    "workExperience":   list,
    "education":        list,
    "company":          str,
    "designation":      str,
    "startDate":        str,
    "endDate":          str,
    "current":          bool,
    "description":      str,
    "institution":      str,
    "degree":           str,
    "fieldOfStudy":     str,
    "startYear":        str,
    "endYear":          str,
    "grade":            str,
}

# ── allowed file extensions ───────────────────────────────────────────────────
ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".doc",
    ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp",
    ".txt", ".md",
}

# ── file → Gemini content helpers ─────────────────────────────────────────────

def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _pdf_to_images(path: Path) -> list[dict]:
    if fitz is None:
        raise HTTPException(
            status_code=500,
            detail="PyMuPDF not installed. Run: pip install pymupdf"
        )
    doc = fitz.open(str(path))
    parts = []
    for page in doc:
        pix = page.get_pixmap(dpi=150)
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(pix.tobytes("jpeg")).decode()
            }
        })
    return parts


def _docx_to_text(path: Path) -> str:
    if DocxDocument is None:
        raise HTTPException(
            status_code=500,
            detail="python-docx not installed. Run: pip install python-docx"
        )
    doc = DocxDocument(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paragraphs.append(cell.text.strip())
    return "\n".join(paragraphs)


def build_gemini_parts(file_path: Path) -> list:
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        size_mb = file_path.stat().st_size / (1024 * 1024)
        if size_mb <= 20:
            return [{"inline_data": {"mime_type": "application/pdf", "data": _b64(file_path)}}]
        else:
            return _pdf_to_images(file_path)

    elif suffix in (".docx", ".doc"):
        return [{"text": f"RESUME TEXT:\n\n{_docx_to_text(file_path)}"}]

    elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp"):
        mime = mimetypes.guess_type(str(file_path))[0] or "image/jpeg"
        return [{"inline_data": {"mime_type": mime, "data": _b64(file_path)}}]

    elif suffix in (".txt", ".md"):
        return [{"text": f"RESUME TEXT:\n\n{file_path.read_text(errors='replace')}"}]

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. "
                   f"Supported: .pdf .docx .doc .png .jpg .jpeg .webp .tiff .txt .md"
        )


# ── Gemini call ───────────────────────────────────────────────────────────────

def call_gemini(parts: list) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)

    contents = []
    for part in parts:
        if "text" in part:
            contents.append(part["text"])
        elif "inline_data" in part:
            contents.append(
                genai_types.Part.from_bytes(
                    data=base64.b64decode(part["inline_data"]["data"]),
                    mime_type=part["inline_data"]["mime_type"]
                )
            )
    contents.append(EXTRACTION_PROMPT)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=genai_types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=4096,
        )
    )
    return response.text


# ── JSON cleaning ─────────────────────────────────────────────────────────────

def clean_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(text)


# ── field-level type validators ───────────────────────────────────────────────

def _coerce_or_default(key: str, value, default, warnings: list):
    if value is None:
        return value

    expected = FIELD_TYPES.get(key)
    if expected is None:
        return value

    if isinstance(value, expected):
        return value

    if expected is str and isinstance(value, (int, float, bool)):
        coerced = str(value)
        warnings.append(
            f"'{key}' had type {type(value).__name__} (value: {value!r}) "
            f"→ coerced to string \"{coerced}\""
        )
        return coerced

    warnings.append(
        f"'{key}' had unexpected type {type(value).__name__} "
        f"(value: {value!r}) → reset to "
        f"{'null' if default is None else repr(default)}"
    )
    return default


# ── schema validation & repair ────────────────────────────────────────────────

def validate_and_fix(data: dict) -> dict:
    errors   = []
    warnings = []

    # 1. Top-level keys
    for key, default in TOP_LEVEL_DEFAULTS.items():
        if key not in data:
            data[key] = default
            warnings.append(f"'{key}' was missing → set to "
                            f"{'null' if default is None else '[]'}")
        else:
            data[key] = _coerce_or_default(key, data[key], default, warnings)
            if isinstance(default, list) and not isinstance(data[key], list):
                errors.append(f"'{key}' must be an array, got {type(data[key]).__name__}")

    # 2. Extra unknown top-level keys
    allowed_keys = set(TOP_LEVEL_DEFAULTS.keys())
    for key in list(set(data.keys()) - allowed_keys):
        del data[key]
        warnings.append(f"Unknown key '{key}' removed")

    # 3. workExperience items
    for idx, item in enumerate(data.get("workExperience") or []):
        if not isinstance(item, dict):
            errors.append(f"workExperience[{idx}] is not an object")
            continue
        for field, default in WORK_EXP_DEFAULTS.items():
            if field not in item:
                item[field] = default
                warnings.append(
                    f"workExperience[{idx}].'{field}' missing → "
                    f"set to {'null' if default is None else repr(default)}"
                )
            else:
                item[field] = _coerce_or_default(field, item[field], default, warnings)

    # 4. education items
    for idx, item in enumerate(data.get("education") or []):
        if not isinstance(item, dict):
            errors.append(f"education[{idx}] is not an object")
            continue
        for field, default in EDUCATION_DEFAULTS.items():
            if field not in item:
                item[field] = default
                warnings.append(
                    f"education[{idx}].'{field}' missing → "
                    f"set to {'null' if default is None else repr(default)}"
                )
            else:
                item[field] = _coerce_or_default(field, item[field], default, warnings)

    if errors:
        raise ValueError(f"Response failed schema validation: {'; '.join(errors)}")

    return data, warnings


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Resume Parser API",
    description="Upload a resume (PDF, DOCX, image, TXT) and get structured JSON back.",
    version="1.0.0",
)


@app.post(
    "/parse-resume",
    summary="Parse a resume file",
    response_description="Structured resume data as JSON",
)
async def parse_resume(file: UploadFile = File(..., description="Resume file to parse")):
    """
    Upload a resume file and receive structured JSON.

    **Supported formats:** PDF, DOCX, DOC, PNG, JPG, JPEG, WEBP, TIFF, BMP, TXT, MD

    **Returns:** Structured resume data matching the ResumeParseResponse schema.
    """

    # ── 1. Validate API key presence ─────────────────────────────────────────
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail=(
                "GEMINI_API_KEY environment variable is not set. "
                "Get a free key at https://aistudio.google.com/app/apikey"
            ),
        )

    # ── 2. Validate file extension ────────────────────────────────────────────
    original_filename = file.filename or "upload"
    suffix = Path(original_filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type: '{suffix}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )

    # ── 3. Save upload to a temp file ─────────────────────────────────────────
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {exc}")

    try:
        # ── 4. Build Gemini content parts ─────────────────────────────────────
        try:
            parts = build_gemini_parts(tmp_path)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"File processing error: {exc}")

        # ── 5. Call Gemini ────────────────────────────────────────────────────
        try:
            raw_response = call_gemini(parts)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}")

        # ── 6. Parse JSON ─────────────────────────────────────────────────────
        try:
            data = clean_json(raw_response)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini returned non-JSON response: {exc}",
            )

        # ── 7. Validate and repair schema ─────────────────────────────────────
        try:
            data, _ = validate_and_fix(data)
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

        # ── 8. Return parsed data ─────────────────────────────────────────────
        return JSONResponse(content=data)

    finally:
        # Always clean up the temp file
        tmp_path.unlink(missing_ok=True)


@app.get("/health", summary="Health check")
async def health():
    return {"status": "ok", "model": GEMINI_MODEL}