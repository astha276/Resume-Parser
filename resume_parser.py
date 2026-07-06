"""
Resume Parser — Extracts structured information from PDF resumes.

Extracts:
  - Contact info (phone, email, LinkedIn, GitHub, other URLs)
  - Employment history (company, title, dates, description)
  - Education details (institution, degree, field, dates, GPA)

Dependencies:
    pip install pdfplumber pypdf spacy
    python -m spacy download en_core_web_sm   # optional, improves name detection
"""

import re
import sys
import json
import pdfplumber
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional


# ─── Data Classes ────────────────────────────────────────────────────────────

@dataclass
class ContactInfo:
    name: Optional[str] = None
    phone: list[str] = field(default_factory=list)
    email: list[str] = field(default_factory=list)
    linkedin: Optional[str] = None
    github: Optional[str] = None
    other_links: list[str] = field(default_factory=list)
    location: Optional[str] = None


@dataclass
class Employment:
    company: Optional[str] = None
    title: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: list[str] = field(default_factory=list)


@dataclass
class Education:
    institution: Optional[str] = None
    degree: Optional[str] = None
    field_of_study: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    gpa: Optional[str] = None


@dataclass
class ParsedResume:
    contact: ContactInfo = field(default_factory=ContactInfo)
    employment: list[Employment] = field(default_factory=list)
    education: list[Education] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    raw_text: str = ""


# ─── Regex Patterns ───────────────────────────────────────────────────────────

PHONE_RE = re.compile(
    r"""
    (?<!\d)                          # not preceded by digit
    (?:\+?1[\s\-.]?)?                # optional country code
    (?:\(?\d{3}\)?[\s\-.]?)         # area code
    \d{3}[\s\-.]?\d{4}              # number
    (?!\d)                           # not followed by digit
    """,
    re.VERBOSE,
)

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s,;\"'<>\(\)\[\]]+|"
    r"(?:linkedin\.com|github\.com|gitlab\.com|twitter\.com|behance\.net|dribbble\.com)"
    r"/[^\s,;\"'<>\(\)\[\]]+",
    re.IGNORECASE,
)

DATE_RE = re.compile(
    r"""
    (?:
        (?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|
           Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)
        [\s,]*\d{4}
    )
    |(?:\d{1,2}/\d{4})
    |\d{4}
    """,
    re.VERBOSE | re.IGNORECASE,
)

DATE_RANGE_RE = re.compile(
    r"((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"[\s,]*\d{4}|\d{1,2}/\d{4}|\d{4})"
    r"\s*(?:–|—|-|to)\s*"
    r"((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"[\s,]*\d{4}|\d{1,2}/\d{4}|\d{4}|[Pp]resent|[Cc]urrent|[Nn]ow)",
    re.IGNORECASE,
)

GPA_RE = re.compile(r"GPA\s*[:\-]?\s*(\d+\.\d+)", re.IGNORECASE)

DEGREE_RE = re.compile(
    r"\b(?:B\.?S\.?|B\.?A\.?|M\.?S\.?|M\.?A\.?|M\.?B\.?A\.?|Ph\.?D\.?|"
    r"Bachelor(?:'s)?|Master(?:'s)?|Associate(?:'s)?|Doctor(?:ate)?|"
    r"B\.?Eng\.?|M\.?Eng\.?|B\.?Tech\.?|M\.?Tech\.?|"
    r"Bachelor of (?:Science|Arts|Engineering|Technology|Commerce|Business)|"
    r"Master of (?:Science|Arts|Engineering|Technology|Business Administration))\b",
    re.IGNORECASE,
)

# Section header detection
SECTION_RE = re.compile(
    r"^[\s•\-]*"
    r"(EXPERIENCE|EMPLOYMENT|WORK\s+HISTORY|PROFESSIONAL\s+EXPERIENCE|"
    r"EDUCATION|ACADEMIC|QUALIFICATIONS|"
    r"SKILLS|TECHNICAL\s+SKILLS|CORE\s+COMPETENCIES|"
    r"PROJECTS|CERTIFICATIONS|SUMMARY|OBJECTIVE|PROFILE|CONTACT|ABOUT)"
    r"[\s:•\-]*$",
    re.IGNORECASE,
)


# ─── PDF Text Extraction ──────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF, preserving layout."""
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text(layout=True)
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


# ─── Contact Extraction ───────────────────────────────────────────────────────

def extract_contact(text: str) -> ContactInfo:
    contact = ContactInfo()

    # Phone numbers
    phones = PHONE_RE.findall(text)
    contact.phone = list(dict.fromkeys(p.strip() for p in phones))

    # Emails
    emails = EMAIL_RE.findall(text)
    contact.email = list(dict.fromkeys(emails))

    # URLs — split into LinkedIn, GitHub, and other
    urls = URL_RE.findall(text)
    for raw_url in urls:
        url = raw_url.rstrip(".,;)")
        low = url.lower()
        if "linkedin.com" in low:
            contact.linkedin = contact.linkedin or _normalise_url(url)
        elif "github.com" in low:
            contact.github = contact.github or _normalise_url(url)
        else:
            normed = _normalise_url(url)
            if normed not in contact.other_links:
                contact.other_links.append(normed)

    # Attempt to grab candidate name from first non-empty line
    for line in text.splitlines():
        line = line.strip()
        if (
            line
            and not EMAIL_RE.search(line)
            and not PHONE_RE.search(line)
            and not URL_RE.search(line)
            and len(line.split()) <= 6
            and re.match(r"^[A-Z][a-zA-Z\s\-\.]+$", line)
        ):
            contact.name = line
            break

    return contact


def _normalise_url(url: str) -> str:
    url = url.strip()
    if not url.startswith("http"):
        url = "https://" + url
    return url


# ─── Section Splitting ────────────────────────────────────────────────────────

def split_into_sections(text: str) -> dict[str, str]:
    """
    Split resume text into named sections based on header keywords.
    Returns a dict mapping section name → section body text.
    """
    sections: dict[str, list[str]] = {"__header__": []}
    current = "__header__"

    for line in text.splitlines():
        m = SECTION_RE.match(line)
        if m:
            current = m.group(1).upper().replace(" ", "_")
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)

    return {k: "\n".join(v) for k, v in sections.items()}


# ─── Employment Extraction ────────────────────────────────────────────────────

def extract_employment(section_text: str) -> list[Employment]:
    """Parse an employment / experience section into structured records."""
    jobs: list[Employment] = []
    current: Optional[Employment] = None

    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        date_match = DATE_RANGE_RE.search(stripped)

        if date_match:
            # This line likely contains company/title + dates
            if current:
                jobs.append(current)
            current = Employment()
            current.start_date = date_match.group(1).strip()
            current.end_date = date_match.group(2).strip()

            # The part before the date often has title/company info
            before_date = stripped[: date_match.start()].strip(" |•–—-,")
            if "|" in before_date:
                parts = [p.strip() for p in before_date.split("|", 1)]
                current.title = parts[0] or None
                current.company = parts[1] or None
            elif "," in before_date and len(before_date.split(",")) == 2:
                parts = [p.strip() for p in before_date.split(",", 1)]
                current.title = parts[0] or None
                current.company = parts[1] or None
            elif before_date:
                current.title = before_date

        elif current is not None:
            # Could be the company line on its own, or a bullet description
            if current.company is None and not stripped.startswith(("•", "-", "*", "·")):
                # Heuristic: short lines without bullets → company or continuation of title
                if len(stripped.split()) <= 8:
                    current.company = stripped
                else:
                    current.description.append(stripped)
            else:
                bullet = stripped.lstrip("•-*· ").strip()
                if bullet:
                    current.description.append(bullet)

    if current:
        jobs.append(current)

    return jobs


# ─── Education Extraction ─────────────────────────────────────────────────────

def extract_education(section_text: str) -> list[Education]:
    """Parse an education section into structured records."""
    edu_list: list[Education] = []
    current: Optional[Education] = None

    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        gpa_match = GPA_RE.search(stripped)
        degree_match = DEGREE_RE.search(stripped)
        date_match = DATE_RANGE_RE.search(stripped)

        if degree_match or (date_match and current is None):
            if current:
                edu_list.append(current)
            current = Education()

        if current is None:
            current = Education()

        # GPA
        if gpa_match:
            current.gpa = gpa_match.group(1)

        # Degree
        if degree_match and not current.degree:
            current.degree = degree_match.group(0).strip()
            # Field of study often follows degree on same line
            after = stripped[degree_match.end():].strip(" ,in–—-")
            if after and not DATE_RE.search(after[:20]):
                current.field_of_study = after.split(",")[0].strip() or None

        # Dates
        if date_match and not current.start_date:
            current.start_date = date_match.group(1).strip()
            current.end_date = date_match.group(2).strip()
        elif not date_match:
            # Single year?
            year_m = re.search(r"\b(19|20)\d{2}\b", stripped)
            if year_m and not current.end_date:
                current.end_date = year_m.group(0)

        # Institution — usually the line that doesn't have degree/GPA/date
        if (
            not degree_match
            and not gpa_match
            and not date_match
            and current.institution is None
            and stripped
        ):
            current.institution = stripped

    if current:
        edu_list.append(current)

    return edu_list


# ─── Skills Extraction ────────────────────────────────────────────────────────

def extract_skills(section_text: str) -> list[str]:
    """Extract a flat list of skills from the skills section."""
    skills = []
    for line in section_text.splitlines():
        # Remove common list prefixes
        line = re.sub(r"^[\s•\-\*·]+", "", line).strip()
        if not line:
            continue
        # Split on common delimiters
        for skill in re.split(r"[,|/]|\s{2,}", line):
            s = skill.strip(" :")
            if s and len(s) > 1:
                skills.append(s)
    return skills


# ─── Main Parser ──────────────────────────────────────────────────────────────

def parse_resume(pdf_path: str) -> ParsedResume:
    """
    Parse a PDF resume and return a ParsedResume object.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        ParsedResume with structured fields populated.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    raw_text = extract_text_from_pdf(pdf_path)
    sections = split_into_sections(raw_text)

    result = ParsedResume(raw_text=raw_text)

    # Contact info — scan full text for exhaustive extraction
    result.contact = extract_contact(raw_text)

    # Employment — prefer labelled section, fall back to full text
    exp_keys = [k for k in sections if any(x in k for x in ("EXPERIENCE", "EMPLOYMENT", "WORK"))]
    exp_text = "\n".join(sections[k] for k in exp_keys) if exp_keys else raw_text
    result.employment = extract_employment(exp_text)

    # Education
    edu_keys = [k for k in sections if "EDUCATION" in k or "ACADEMIC" in k or "QUALIFICATIONS" in k]
    edu_text = "\n".join(sections[k] for k in edu_keys) if edu_keys else ""
    if edu_text:
        result.education = extract_education(edu_text)

    # Skills
    skill_keys = [k for k in sections if "SKILL" in k or "COMPETENC" in k]
    for k in skill_keys:
        result.skills.extend(extract_skills(sections[k]))
    result.skills = list(dict.fromkeys(result.skills))  # deduplicate, preserve order

    return result


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python resume_parser.py <path_to_resume.pdf> [--pretty]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    pretty = "--pretty" in sys.argv

    result = parse_resume(pdf_path)

    output = asdict(result)
    del output["raw_text"]  # omit raw text from JSON output by default

    indent = 2 if pretty else None
    print(json.dumps(output, indent=indent, ensure_ascii=False))


if __name__ == "__main__":
    main()