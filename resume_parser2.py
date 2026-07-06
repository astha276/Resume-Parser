#!/usr/bin/env python3
"""
Resume Parser using Groq Cloud API (llama-4-scout)
Supports: PDF, DOCX, DOC, Images (PNG, JPG, JPEG, WEBP, TIFF)
Output schema matches ResumeParseResponse Java DTO.
"""

import os
import sys
import json
import base64
import argparse
import mimetypes
from pathlib import Path

# ── dependency check ─────────────────────────────────────────────────────────
try:
    from groq import Groq
except ImportError:
    sys.exit("❌  groq not installed.\n   Run: pip install groq")

try:
    import fitz  # PyMuPDF — PDF → images
except ImportError:
    fitz = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

# ── Groq setup ────────────────────────────────────────────────────────────────
GROQ_API_KEY  = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL    = "meta-llama/llama-4-scout-17b-16e-instruct"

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

# ── required schema (for validation) ─────────────────────────────────────────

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


# ── file → content helpers ────────────────────────────────────────────────────

def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _pdf_to_images(path: Path) -> list[dict]:
    """Render each PDF page to JPEG and return as image_url message parts."""
    if fitz is None:
        sys.exit("❌  PyMuPDF not installed.\n   Run: pip install pymupdf")
    doc = fitz.open(str(path))
    parts = []
    for page in doc:
        pix = page.get_pixmap(dpi=150)
        b64 = base64.b64encode(pix.tobytes("jpeg")).decode()
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })
    return parts


def _docx_to_text(path: Path) -> str:
    """Extract plain text from a .docx file."""
    if DocxDocument is None:
        sys.exit("❌  python-docx not installed.\n   Run: pip install python-docx")
    doc = DocxDocument(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paragraphs.append(cell.text.strip())
    return "\n".join(paragraphs)


def build_message_content(file_path: Path) -> list[dict]:
    """
    Build the Groq chat message content list for a given file.
    Returns a list of content parts (text and/or image_url).
    """
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        size_mb = file_path.stat().st_size / (1024 * 1024)
        if size_mb <= 20:
            print(f"  📄  Rendering PDF as images ({size_mb:.1f} MB) for vision model …")
        else:
            print(f"  📄  PDF is large ({size_mb:.1f} MB) — rendering pages as images …")
        # Groq vision models accept images; convert PDF pages to JPEG
        parts = _pdf_to_images(file_path)
        parts.append({"type": "text", "text": EXTRACTION_PROMPT})
        return parts

    elif suffix in (".docx", ".doc"):
        print("  📝  Extracting text from Word document …")
        text = _docx_to_text(file_path)
        return [{"type": "text", "text": f"RESUME TEXT:\n\n{text}\n\n{EXTRACTION_PROMPT}"}]

    elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp"):
        mime = mimetypes.guess_type(str(file_path))[0] or "image/jpeg"
        print(f"  🖼   Sending image ({mime})")
        b64 = _b64(file_path)
        return [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"}
            },
            {"type": "text", "text": EXTRACTION_PROMPT}
        ]

    elif suffix in (".txt", ".md"):
        text = file_path.read_text(errors="replace")
        return [{"type": "text", "text": f"RESUME TEXT:\n\n{text}\n\n{EXTRACTION_PROMPT}"}]

    else:
        sys.exit(
            f"❌  Unsupported file type: {suffix}\n"
            "   Supported: .pdf  .docx  .doc  .png  .jpg  .jpeg  .webp  .tiff  .txt  .md"
        )


# ── Groq API call ─────────────────────────────────────────────────────────────

def call_groq(content_parts: list[dict]) -> str:
    """Send content parts to Groq llama-4-scout and return the raw text response."""
    client = Groq(api_key=GROQ_API_KEY)

    print(f"   Calling Groq ({GROQ_MODEL}) …")
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": content_parts,
            }
        ],
        temperature=0.0,
        max_tokens=4096,
    )
    return response.choices[0].message.content


# ── JSON cleaning ─────────────────────────────────────────────────────────────

def clean_json(raw: str) -> dict:
    """Strip markdown fences if present, then parse JSON."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(text)


# ── field-level type validators ───────────────────────────────────────────────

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

    # 5. Report
    if warnings:
        print(f"\n  ⚠️   Schema auto-fixes ({len(warnings)}):")
        for w in warnings:
            print(f"       • {w}")

    if errors:
        print(f"\n  ❌  Schema validation FAILED ({len(errors)} error(s)):")
        for e in errors:
            print(f"       • {e}")
        raise ValueError(f"Response failed schema validation with {len(errors)} error(s).")

    print("  ✅  Schema validation passed.")
    return data


# ── pretty terminal summary ───────────────────────────────────────────────────

def pretty_summary(data: dict) -> str:
    lines = []
    sep = "─" * 60

    lines.append(sep)
    lines.append(f"  👤  Name           : {data.get('name') or '—'}")
    lines.append(f"  📧  Email          : {data.get('email') or '—'}")
    lines.append(f"  📞  Phone          : {data.get('phone') or '—'}")
    lines.append(f"  🎂  Date of Birth  : {data.get('dateOfBirth') or '—'}")
    lines.append(f"  🚻  Gender         : {data.get('gender') or '—'}")
    lines.append(f"  📍  Current Addr   : {data.get('currentAddress') or '—'}")
    lines.append(f"  🏠  Permanent Addr : {data.get('permanentAddress') or '—'}")

    skills = data.get("skills") or []
    if skills:
        lines.append(f"\n  🛠️   SKILLS ({len(skills)})")
        lines.append("      " + ", ".join(skills[:20]) + ("…" if len(skills) > 20 else ""))

    exp_list = data.get("workExperience") or []
    if exp_list:
        lines.append(f"\n  💼  WORK EXPERIENCE ({len(exp_list)} role{'s' if len(exp_list) != 1 else ''})")
        for x in exp_list:
            period = " – ".join(filter(None, [x.get("startDate"), x.get("endDate")]))
            current = "  [Current]" if x.get("current") else ""
            lines.append(f"      • {x.get('designation') or '?'} @ {x.get('company') or '?'}  [{period}]{current}")

    edu_list = data.get("education") or []
    if edu_list:
        lines.append(f"\n  🎓  EDUCATION ({len(edu_list)} entr{'y' if len(edu_list) == 1 else 'ies'})")
        for e in edu_list:
            deg = " ".join(filter(None, [e.get("degree"), e.get("fieldOfStudy")]))
            period = " – ".join(filter(None, [e.get("startYear"), e.get("endYear")]))
            grade = f"  Grade: {e['grade']}" if e.get("grade") else ""
            lines.append(f"      • {deg} @ {e.get('institution') or '?'}  [{period}]{grade}")

    lines.append(sep)
    return "\n".join(lines)


# ── main orchestrator ─────────────────────────────────────────────────────────

def parse_resume(file_path: str, output_json: str | None = None) -> dict:
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        sys.exit(f"❌  File not found: {path}")

    if not GROQ_API_KEY:
        sys.exit(
            "❌  GROQ_API_KEY is not set.\n"
            "   Get a free key at https://console.groq.com/keys\n"
            "   Then: set GROQ_API_KEY=your-key-here  (Windows)\n"
            "      or: export GROQ_API_KEY=your-key-here  (Mac/Linux)"
        )

    print(f"\n🔍  Parsing resume: {path.name}")

    # 1. Build message content parts
    content_parts = build_message_content(path)

    # 2. Call Groq
    raw_response = call_groq(content_parts)

    # 3. Parse JSON
    try:
        data = clean_json(raw_response)
    except json.JSONDecodeError as e:
        Path("groq_raw.txt").write_text(raw_response, encoding="utf-8")
        sys.exit(f"\n❌  Groq returned non-JSON. Raw response saved to groq_raw.txt\n    {e}")

    # 4. Validate and repair schema
    try:
        data = validate_and_fix(data)
    except ValueError as e:
        sys.exit(f"\n❌  {e}")

    # 5. Pretty terminal summary
    print("\n" + pretty_summary(data))

    # 6. Save JSON
    if output_json is None:
        output_json = path.stem + "_parsed.json"
    out_path = Path(output_json)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅  Full JSON saved to: {out_path.resolve()}\n")

    return data


def main():
    global GROQ_MODEL
    parser = argparse.ArgumentParser(
        description="Parse a resume using Groq Cloud API (llama-4-scout).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python resume_parser_groq.py resume.pdf
  python resume_parser_groq.py cv.docx --output result.json
  python resume_parser_groq.py scan.png
        """
    )
    parser.add_argument("file", help="Path to the resume file (PDF / DOCX / image / TXT)")
    parser.add_argument("--output", "-o", default=None,
                        help="Output JSON file path (default: <name>_parsed.json)")
    parser.add_argument("--model", default=GROQ_MODEL,
                        help=f"Groq model to use (default: {GROQ_MODEL})")
    args = parser.parse_args()
    GROQ_MODEL = args.model
    parse_resume(args.file, args.output)


if __name__ == "__main__":
    main()