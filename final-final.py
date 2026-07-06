#!/usr/bin/env python3
"""
Hybrid Resume Parser — FastAPI Edition
Uses Groq Cloud API (llama-4-scout) with Local Heuristic Fallback.
Supports: PDF, DOCX, DOC, Images (PNG, JPG, JPEG, WEBP, TIFF), TXT, MD
Output schema matches ResumeParseResponse Java DTO.
"""

import os
import sys
import json
import base64
import re
import mimetypes
import tempfile
from pathlib import Path
from typing import Any

# ── FastAPI imports ───────────────────────────────────────────────────────────
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

# ── dependency checks ─────────────────────────────────────────────────────────
try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

try:
    from PIL import Image
    import pytesseract
except ImportError:
    Image = None
    pytesseract = None

# ── Groq setup ────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL   = "meta-llama/llama-4-scout-17b-16e-instruct"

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

# ── required schema definitions ───────────────────────────────────────────────
TOP_LEVEL_DEFAULTS: dict[str, Any] = {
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

WORK_EXP_DEFAULTS: dict[str, Any] = {
    "company":     None,
    "designation": None,
    "startDate":   None,
    "endDate":     None,
    "current":     False,
    "description": None,
}

EDUCATION_DEFAULTS: dict[str, Any] = {
    "institution":  None,
    "degree":       None,
    "fieldOfStudy": None,
    "startYear":    None,
    "endYear":      None,
    "grade":        None,
}

# Maps every field name to its expected Python type
FIELD_TYPES: dict[str, type] = {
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

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc",
    ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp",
    ".txt", ".md",
}

COMMON_SKILLS = [
    "python", "java", "c++", "javascript", "typescript", "html", "css", "react",
    "angular", "vue", "node.js", "express", "django", "flask", "spring boot",
    "sql", "postgresql", "mysql", "mongodb", "redis", "aws", "azure", "gcp",
    "docker", "kubernetes", "git", "ci/cd", "linux", "agile", "scrum",
    "project management", "machine learning", "data science", "deep learning",
    "nlp", "tableau", "powerbi",
]


# ── file → content helpers ────────────────────────────────────────────────────
def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _pdf_to_images(path: Path) -> list[dict]:
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed. Run: pip install pymupdf")
    doc = fitz.open(str(path))
    parts = []
    for page in doc:
        pix = page.get_pixmap(dpi=150)
        b64_data = base64.b64encode(pix.tobytes("jpeg")).decode()
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"},
        })
    return parts


def _pdf_to_text_local(path: Path) -> str:
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed. Run: pip install pymupdf")
    doc = fitz.open(str(path))
    text = "".join([page.get_text() for page in doc])
    if len(text.strip()) < 50 and pytesseract and Image:
        text = ""
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text += pytesseract.image_to_string(img) + "\n"
    return text


def _docx_to_text(path: Path) -> str:
    if DocxDocument is None:
        raise RuntimeError("python-docx not installed. Run: pip install python-docx")
    doc = DocxDocument(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paragraphs.append(cell.text.strip())
    return "\n".join(paragraphs)


def build_message_content(file_path: Path) -> list[dict]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        parts = _pdf_to_images(file_path)
        parts.append({"type": "text", "text": EXTRACTION_PROMPT})
        return parts
    elif suffix in (".docx", ".doc"):
        text = _docx_to_text(file_path)
        return [{"type": "text", "text": f"RESUME TEXT:\n\n{text}\n\n{EXTRACTION_PROMPT}"}]
    elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp"):
        mime = mimetypes.guess_type(str(file_path))[0] or "image/jpeg"
        b64_str = _b64(file_path)
        return [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_str}"}},
            {"type": "text", "text": EXTRACTION_PROMPT},
        ]
    elif suffix in (".txt", ".md"):
        text = file_path.read_text(errors="replace")
        return [{"type": "text", "text": f"RESUME TEXT:\n\n{text}\n\n{EXTRACTION_PROMPT}"}]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


# ── JSON cleaning ─────────────────────────────────────────────────────────────
def clean_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return json.loads(text)


# ── validation helpers ────────────────────────────────────────────────────────
def _null_for_wrong_type(key: str, value: Any, expected: type) -> tuple[Any, str | None]:
    """
    Rule 1 — Wrong type → set to None (null).
    Special handling:
      - scalar-to-str coercion for str fields (int/float/bool → str)
      - bool is a subclass of int in Python, so bool fields get exact check
    Returns (corrected_value, warning_message_or_None).
    """
    if value is None:
        return value, None

    # Exact bool check (bool is subclass of int, so isinstance(True, int) is True)
    if expected is bool:
        if not isinstance(value, bool):
            return None, (
                f"'{key}' expected bool but got {type(value).__name__} "
                f"(value: {value!r}) → set to null"
            )
        return value, None

    if expected is str:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            coerced = str(value)
            return coerced, (
                f"'{key}' expected str but got {type(value).__name__} "
                f"(value: {value!r}) → coerced to \"{coerced}\""
            )
        if not isinstance(value, str):
            return None, (
                f"'{key}' expected str but got {type(value).__name__} "
                f"(value: {value!r}) → set to null"
            )
        return value, None

    if expected is list:
        if not isinstance(value, list):
            return None, (
                f"'{key}' expected list but got {type(value).__name__} "
                f"(value: {value!r}) → set to null"
            )
        return value, None

    # Generic fallback
    if not isinstance(value, expected):
        return None, (
            f"'{key}' expected {expected.__name__} but got {type(value).__name__} "
            f"(value: {value!r}) → set to null"
        )
    return value, None


def _enforce_sub_object(
    item: dict,
    defaults: dict[str, Any],
    prefix: str,
    warnings: list[str],
) -> dict:
    """
    Apply all three validation rules to a nested dict (workExperience or education entry).

    Rule 1: wrong type → null
    Rule 2: missing key → add with null / default
    Rule 3: extra keys → removed (schema enforcement)
    """
    # Rule 2 — add missing keys
    for field, default in defaults.items():
        if field not in item:
            item[field] = default
            warnings.append(f"{prefix}.'{field}' was missing → added with value {default!r}")

    # Rule 1 — wrong type → null (and coerce scalars to str where applicable)
    for field in list(defaults.keys()):
        expected = FIELD_TYPES.get(field)
        if expected is None:
            continue
        corrected, warn = _null_for_wrong_type(field, item.get(field), expected)
        if warn:
            warnings.append(f"{prefix}.{warn}")
        item[field] = corrected

    # Rule 3 — remove extra keys not in schema
    for key in list(set(item.keys()) - set(defaults.keys())):
        del item[key]
        warnings.append(f"{prefix}: unknown key '{key}' removed")

    return item


# ── schema validation & repair ────────────────────────────────────────────────
def validate_and_fix(data: dict) -> tuple[dict, list[str], list[str]]:
    """
    Enforces the output schema with three rules:
      1. Wrong type  → set value to null (or coerce str for numeric scalars)
      2. Missing key → add key with null / [] default
      3. Extra keys  → remove them

    Returns (fixed_data, warnings, errors).
    Hard errors only occur when array fields become non-list after coercion
    (e.g. someone returned a string for 'skills').
    """
    errors:   list[str] = []
    warnings: list[str] = []

    # ── TOP-LEVEL ─────────────────────────────────────────────────────────────

    # Rule 2 — add any missing top-level keys
    for key, default in TOP_LEVEL_DEFAULTS.items():
        if key not in data:
            data[key] = default
            warnings.append(
                f"Top-level '{key}' was missing → added with value "
                f"{'null' if default is None else repr(default)}"
            )

    # Rule 1 — fix wrong types at top level
    for key, default in TOP_LEVEL_DEFAULTS.items():
        expected = FIELD_TYPES.get(key)
        if expected is None:
            continue
        corrected, warn = _null_for_wrong_type(key, data.get(key), expected)
        if warn:
            warnings.append(warn)
        data[key] = corrected

    # Rule 3 — ensure list fields that became None after coercion default to []
    for key in ("skills", "workExperience", "education"):
        if data[key] is None:
            data[key] = []
            warnings.append(
                f"'{key}' was set to null after type correction → reset to []"
            )
        if not isinstance(data[key], list):
            errors.append(f"'{key}' must be a list, got {type(data[key]).__name__}")

    # Rule 3 — remove extra unknown top-level keys
    allowed = set(TOP_LEVEL_DEFAULTS.keys())
    for key in list(set(data.keys()) - allowed):
        del data[key]
        warnings.append(f"Unknown top-level key '{key}' removed")

    # ── workExperience sub-objects ────────────────────────────────────────────
    cleaned_work = []
    for idx, item in enumerate(data.get("workExperience") or []):
        if not isinstance(item, dict):
            errors.append(f"workExperience[{idx}] is not an object — skipped")
            continue
        item = _enforce_sub_object(item, WORK_EXP_DEFAULTS, f"workExperience[{idx}]", warnings)
        cleaned_work.append(item)
    data["workExperience"] = cleaned_work

    # ── education sub-objects ─────────────────────────────────────────────────
    cleaned_edu = []
    for idx, item in enumerate(data.get("education") or []):
        if not isinstance(item, dict):
            errors.append(f"education[{idx}] is not an object — skipped")
            continue
        item = _enforce_sub_object(item, EDUCATION_DEFAULTS, f"education[{idx}]", warnings)
        cleaned_edu.append(item)
    data["education"] = cleaned_edu

    return data, warnings, errors


# ── local fallback engine ─────────────────────────────────────────────────────
def local_parse_fallback_engine(file_path: Path) -> dict:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        text = _pdf_to_text_local(file_path)
    elif suffix in (".docx", ".doc"):
        text = _docx_to_text(file_path)
    elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".tiff") and pytesseract:
        text = pytesseract.image_to_string(Image.open(file_path))
    else:
        text = file_path.read_text(errors="replace")

    data: dict[str, Any] = json.loads(json.dumps(TOP_LEVEL_DEFAULTS))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    full_text = "\n".join(lines)

    if not lines:
        return data

    for line in lines[:5]:
        if any(k in line.lower() for k in ["resume", "cv", "email", "phone", "http", "@"]):
            continue
        if re.match(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}$", line):
            data["name"] = line
            break
    if not data["name"]:
        data["name"] = lines[0]

    email_m = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", full_text)
    if email_m:
        data["email"] = email_m.group(0)

    phone_m = re.search(
        r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", full_text
    )
    if phone_m:
        data["phone"] = phone_m.group(0)

    data["skills"] = [
        s.title()
        for s in COMMON_SKILLS
        if re.search(r"\b" + re.escape(s) + r"\b", full_text.lower())
    ]
    return data


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Resume Parser API",
    description=(
        "Upload a resume file (PDF, DOCX, DOC, PNG, JPG, JPEG, WEBP, TIFF, TXT, MD) "
        "and receive structured JSON data."
    ),
    version="2.0.0",
)

ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/tiff",
    "text/plain",
    "text/markdown",
}


@app.post(
    "/parse-resume",
    summary="Parse a resume file",
    description=(
        "Accepts a single resume file. Supported formats: PDF, DOCX, DOC, "
        "PNG, JPG, JPEG, WEBP, TIFF, TXT, MD.\n\n"
        "Returns a structured JSON object with candidate details including "
        "name, email, phone, skills, work experience, and education."
    ),
    response_class=JSONResponse,
)
async def parse_resume_endpoint(
    file: UploadFile = File(..., description="Resume file to parse"),
):
    # ── 1. Extension validation ───────────────────────────────────────────────
    original_filename = file.filename or "upload"
    suffix = Path(original_filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail={
                "error": "Unsupported file type",
                "received": suffix or "(no extension)",
                "supported": sorted(SUPPORTED_EXTENSIONS),
            },
        )

    # ── 2. Save upload to a temp file ─────────────────────────────────────────
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    parsed_data: dict | None = None
    raw_response = ""
    parse_engine  = "groq"
    groq_error: str | None = None

    try:
        # ── 3a. Groq cloud engine ─────────────────────────────────────────────
        if Groq and GROQ_API_KEY:
            try:
                content_parts = build_message_content(tmp_path)
                client = Groq(api_key=GROQ_API_KEY)
                response = client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "user", "content": content_parts}],
                    temperature=0.0,
                    max_tokens=4096,
                )
                raw_response = response.choices[0].message.content
                parsed_data = clean_json(raw_response)
            except json.JSONDecodeError as je:
                groq_error = f"Groq returned non-JSON: {je}"
                parsed_data = None
            except Exception as e:
                groq_error = f"Groq API error: {e}"
                parsed_data = None

            if parsed_data is None:
                parse_engine = "local_fallback"
        else:
            groq_error = "Groq library or GROQ_API_KEY not available."
            parse_engine = "local_fallback"

        # ── 3b. Local fallback engine ─────────────────────────────────────────
        if parsed_data is None:
            parse_engine = "local_fallback"
            parsed_data = local_parse_fallback_engine(tmp_path)

        # ── 4. Schema validation & repair ─────────────────────────────────────
        fixed_data, warnings, errors = validate_and_fix(parsed_data)

        return JSONResponse(content=fixed_data, status_code=200)

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": "Unexpected server error", "detail": str(exc)},
        ) from exc
    finally:
        # Clean up temp file
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


# ── health check ──────────────────────────────────────────────────────────────
@app.get("/health", summary="Health check")
def health():
    return {
        "status": "ok",
        "groq_available": bool(Groq and GROQ_API_KEY),
        "groq_model": GROQ_MODEL,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


# ── CLI entry point (uvicorn) ─────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("resume_parser_api:app", host="0.0.0.0", port=8000, reload=True)