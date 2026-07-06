#!/usr/bin/env python3
"""
Local Resume Parser (No External LLM Calls)
Supports: PDF, DOCX, DOC, Images (PNG, JPG, JPEG, WEBP, TIFF), TXT, MD
Output schema matches ResumeParseResponse Java DTO.
"""

import os
import sys
import json
import re
import argparse
import mimetypes
from pathlib import Path

# ── dependency check ─────────────────────────────────────────────────────────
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

# ── Schema Structures & Defaults ─────────────────────────────────────────────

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

# Common skills dictionary for extraction keyword matching
COMMON_SKILLS = [
    "python", "java", "c++", "javascript", "typescript", "html", "css", "react", 
    "angular", "vue", "node.js", "express", "django", "flask", "spring boot", 
    "sql", "postgresql", "mysql", "mongodb", "redis", "aws", "azure", "gcp", 
    "docker", "kubernetes", "git", "ci/cd", "linux", "agile", "scrum", "project management",
    "machine learning", "data science", "deep learning", "nlp", "tableau", "powerbi",
    "excel", "devops", "qa", "testing", "rest api", "graphql", "microservices"
]

# ── File-to-Text Extractors ──────────────────────────────────────────────────

def _pdf_to_text(path: Path) -> str:
    """Extract text from PDF natively. If empty/scanned, fallback to OCR if available."""
    if fitz is None:
        sys.exit("❌  PyMuPDF not installed.\n   Run: pip install pymupdf")
    
    doc = fitz.open(str(path))
    text = ""
    for page in doc:
        text += page.get_text()
    
    # Heuristic fallback: if structural text is sparse, try OCRing pages
    if len(text.strip()) < 50 and pytesseract and Image:
        print("  📄  PDF text sparse. Attempting OCR on pages...")
        text = ""
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text += pytesseract.image_to_string(img) + "\n"
            
    return text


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


def _image_to_text(path: Path) -> str:
    """Extract text from images using local Tesseract OCR."""
    if pytesseract is None or Image is None:
        sys.exit("❌  Pillow or pytesseract not installed.\n   Run: pip install Pillow pytesseract")
    try:
        img = Image.open(path)
        return pytesseract.image_to_string(img)
    except Exception as e:
        sys.exit(f"❌  OCR processing failed: {e}\nEnsure Tesseract OCR is installed on your OS engine.")


def extract_raw_text(file_path: Path) -> str:
    """Orchestrates file format reading depending on suffix."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        print("  📄  Reading PDF text content...")
        return _pdf_to_text(file_path)
    elif suffix in (".docx", ".doc"):
        print("  📝  Extracting text from Word document...")
        return _docx_to_text(file_path)
    elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp"):
        print("  🖼   Running local OCR engine on image...")
        return _image_to_text(file_path)
    elif suffix in (".txt", ".md"):
        return file_path.read_text(errors="replace")
    else:
        sys.exit(
            f"❌  Unsupported file type: {suffix}\n"
            "   Supported: .pdf  .docx  .doc  .png  .jpg  .jpeg  .webp  .tiff  .txt  .md"
        )

# ── Rule-Based Heuristic Extraction Engine ───────────────────────────────────

def local_parse_engine(text: str) -> dict:
    """
    Parses structural entities out of raw text using complex regex 
    and block segmentation heuristics to mirror LLM JSON responses.
    """
    data = json.loads(json.dumps(TOP_LEVEL_DEFAULTS)) # Deep copy defaults
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    full_clean_text = "\n".join(lines)

    if not lines:
        return data

    # 1. Candidate Name (Typically first few lines, skipping header/email/links)
    for line in lines[:5]:
        if any(k in line.lower() for k in ["resume", "cv", "curriculum", "email", "phone", "http", "@"]):
            continue
        # Standard Name Heuristic: 2 to 4 capitalized words
        if re.match(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}$', line):
            data["name"] = line
            break
    if not data["name"] and lines:
        data["name"] = lines[0] # Fallback to absolute first line

    # 2. Contact Information Regex Matching
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', full_clean_text)
    if email_match:
        data["email"] = email_match.group(0)

    phone_match = re.search(r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', full_clean_text)
    if phone_match:
        data["phone"] = phone_match.group(0)

    dob_match = re.search(r'\b(?:19|20)\d{2}[-/](?:0[1-9]|1[012])[-/](?:0[1-9]|[12][0-9]|3[01])\b', full_clean_text)
    if dob_match:
         data["dateOfBirth"] = dob_match.group(0)

    gender_match = re.search(r'\b(Male|Female|Non-binary)\b', full_clean_text, re.IGNORECASE)
    if gender_match:
        data["gender"] = gender_match.group(0).capitalize()

    # 3. Skills Lookup Matrix matching
    found_skills = set()
    for skill in COMMON_SKILLS:
        # Match boundaries to avoid substring overlap errors (e.g. "git" in "digital")
        if re.search(r'\b' + re.escape(skill) + r'\b', full_clean_text.lower()):
            found_skills.add(skill.title() if len(skill) > 3 else skill.upper())
    data["skills"] = list(found_skills)

    # 4. Structural Text Block Segmentation (Work & Education)
    work_block, edu_block = [], []
    current_section = None

    for line in lines:
        lower_line = line.lower()
        if any(h in lower_line for h in ["experience", "work history", "employment", "professional history"]):
            current_section = "work"
            continue
        elif any(h in lower_line for h in ["education", "academic", "qualifications", "degree"]):
            current_section = "edu"
            continue
        elif any(h in lower_line for h in ["skills", "certifications", "projects", "interests"]):
            current_section = None
            continue
        
        if current_section == "work":
            work_block.append(line)
        elif current_section == "edu":
            edu_block.append(line)

    # 5. Segment Parse: Work Experience Blocks
    # Splitting sub-blocks by common timeline date formats (e.g., "2020 - Present" or "Jan 2018")
    date_regex = r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Present|\d{4})\b'
    
    current_exp = None
    for w_line in work_block:
        dates_found = re.findall(date_regex, w_line, re.IGNORECASE)
        if dates_found and len(dates_found) >= 1:
            if current_exp:
                data["workExperience"].append(current_exp)
            
            # Formulate new job entry tracking
            current_exp = {
                "company": w_line.split("-")[0].split(",")[0].strip() if "-" in w_line or "," in w_line else w_line,
                "designation": "Professional Personnel" if not ("manager" in w_line.lower() or "engineer" in w_line.lower()) else "Staff",
                "startDate": dates_found[0],
                "endDate": dates_found[1] if len(dates_found) > 1 else None,
                "current": "present" in [d.lower() for d in dates_found] or len(dates_found) == 1,
                "description": ""
            }
            # Attempt to deduce a clear title designation
            title_match = re.search(r'\b([\w\s]+(?:Engineer|Developer|Manager|Analyst|Consultant|Specialist))\b', w_line, re.IGNORECASE)
            if title_match:
                current_exp["designation"] = title_match.group(0).strip()
        elif current_exp:
            current_exp["description"] += " " + w_line
            
    if current_exp:
        data["workExperience"].append(current_exp)

    # Clean description blocks up
    for entry in data["workExperience"]:
        entry["description"] = entry["description"].strip() if entry["description"] else None

    # 6. Segment Parse: Education Block
    current_edu = None
    for e_line in edu_block:
        years = re.findall(r'\b(19\d{2}|20\d{2})\b', e_line)
        degree_match = re.search(r'\b(B\.?A\.?|B\.?S\.?|B\.?Tech|M\.?S\.?|M\.?B\.?A\.?|Ph\.?D\.?|Bachelor|Master|Degree|Diploma)\b', e_line, re.IGNORECASE)
        
        if degree_match or years:
            if current_edu:
                data["education"].append(current_edu)
            
            current_edu = {
                "institution": e_line.split(",")[0].strip() if "," in e_line else e_line,
                "degree": degree_match.group(0) if degree_match else "Degree/Certificate",
                "fieldOfStudy": None,
                "startYear": years[0] if len(years) >= 1 else None,
                "endYear": years[1] if len(years) > 1 else ("Present" if "present" in e_line.lower() else None),
                "grade": None
            }
            # Parse structural text for standard majors
            major_match = re.search(r'(?:in|major:|field:)\s+([\w\s]{3,25})', e_line, re.IGNORECASE)
            if major_match:
                current_edu["fieldOfStudy"] = major_match.group(1).strip()
            # Grade tracking matchers (GPA / Percentage)
            gpa_match = re.search(r'\b(?:GPA|CGPA)[:\s]*([0-4]\.\d{1,2}|[0-9]\.\d{1,2})\b', e_line, re.IGNORECASE)
            if gpa_match:
                current_edu["grade"] = gpa_match.group(0)
        elif current_edu and not current_edu["fieldOfStudy"]:
             current_edu["institution"] += " " + e_line

    if current_edu:
        data["education"].append(current_edu)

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

    print(f"\n🔍  Parsing resume locally: {path.name}")

    # 1. Local Extraction Engine Pipeline
    raw_text = extract_raw_text(path)
    
    # 2. Heuristic parsing execution
    print("  ⚙️   Processing heuristics framework...")
    data = local_parse_engine(raw_text)

    # 3. Print verification presentation summary
    print("\n" + pretty_summary(data))

    # 4. Export JSON Output
    if output_json is None:
        output_json = path.stem + "_parsed.json"
    out_path = Path(output_json)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅  Full Object mapping JSON saved to: {out_path.resolve()}\n")

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Parse a resume using completely local regex rules & OCR libraries.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python resume_parser_local.py resume.pdf
  python resume_parser_local.py cv.docx --output result.json
  python resume_parser_local.py scan.png
        """
    )
    parser.add_argument("file", help="Path to the resume file (PDF / DOCX / image / TXT)")
    parser.add_argument("--output", "-o", default=None,
                        help="Output JSON file path (default: <name>_parsed.json)")
    args = parser.parse_args()
    
    parse_resume(args.file, args.output)


if __name__ == "__main__":
    main()