from pathlib import Path
import re

import pymupdf

from legal_research.classifier import classify_document
from legal_research.database import add_document


def extract_pdf_text(file_path):
    """Extract text from a PDF legal document."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    extracted_text = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text")

            if page_text.strip():
                extracted_text.append(
                    f"\n--- Page {page_number} ---\n{page_text}"
                )

    return "\n".join(extracted_text)


def extract_case_metadata(text):
    """Extract basic legal metadata using text patterns."""

    metadata = {
        "title": None,
        "court": None,
        "case_citation": None,
        "judgment_date": None,
        "case_number": None,
        "judges": None,
        "jurisdiction": "India"
    }

    # Use the beginning of the document for header metadata.
    first_pages = text[:12000]

    # Extract neutral citation, for example: 2026 INSC 132.
    neutral_citation = re.search(
        r"\b\d{4}\s+INSC\s+\d+\b",
        first_pages,
        re.IGNORECASE
    )

    # Extract SCR citation, for example: [2026] 2 S.C.R. 497.
    scr_citation = re.search(
        r"\[\d{4}\]\s*\d+\s*S\.?\s*C\.?\s*R\.?\s*\d+",
        first_pages,
        re.IGNORECASE
    )

    if neutral_citation:
        metadata["case_citation"] = neutral_citation.group(0).strip()
    elif scr_citation:
        metadata["case_citation"] = scr_citation.group(0).strip()

    # Extract case number.
    case_number = re.search(
        r"\b(?:Civil|Criminal|Writ|Special Leave|Transfer|"
        r"Appeal|Review|Contempt)\s+"
        r"(?:Appeal|Petition|Application|Case|Proceeding)"
        r"\s+No\.?\s*[\w./() -]+",
        first_pages,
        re.IGNORECASE
    )

    if case_number:
        metadata["case_number"] = case_number.group(0).strip().rstrip("). ")

    # Extract judgment date.
    date_patterns = [
        r"\b\d{1,2}\s+"
        r"(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{4}\b",
        r"\b\d{1,2}[./-]\d{1,2}[./-]\d{4}\b"
    ]

    for pattern in date_patterns:
        date_match = re.search(pattern, first_pages, re.IGNORECASE)
        if date_match:
            metadata["judgment_date"] = date_match.group(0)
            break

    # Extract judges from common Indian judgment header format.
    judges = re.search(
        r"\[\s*(.*?)\s*,?\s*\*?\s*J{1,2}\.?\s*\]",
        first_pages,
        re.IGNORECASE
    )

    if judges:
        metadata["judges"] = judges.group(1).strip().rstrip(" ,*")
    # Identify court from document header.
    court_patterns = [
        (r"SUPREME COURT OF INDIA", "Supreme Court of India"),
        (r"HIGH COURT OF GUJARAT", "Gujarat High Court"),
        (r"HIGH COURT OF BOMBAY", "Bombay High Court"),
        (r"HIGH COURT OF DELHI", "Delhi High Court"),
        (r"HIGH COURT OF CALCUTTA", "Calcutta High Court"),
        (r"HIGH COURT OF MADRAS", "Madras High Court")
    ]

    for pattern, court_name in court_patterns:
        if re.search(pattern, first_pages, re.IGNORECASE):
            metadata["court"] = court_name
            break

    # INSC is the neutral citation series for the Supreme Court of India.
    if (
        metadata["court"] is None
        and re.search(r"\b\d{4}\s+INSC\s+\d+\b", first_pages)
    ):
        metadata["court"] = "Supreme Court of India"
    # Extract case title around the common "v." separator.
    title_match = re.search(
        r"([^\n]{2,150})\n\s*v(?:s)?\.?\s*\n([^\n]{2,150})",
        first_pages,
        re.IGNORECASE
    )

    if title_match:
        metadata["title"] = (
            title_match.group(1).strip()
            + " v. "
            + title_match.group(2).strip()
        )

    return metadata


def process_legal_document(file_path):
    """Extract PDF text and metadata."""

    text = extract_pdf_text(file_path)

    if not text.strip():
        return {
            "file_name": Path(file_path).name,
            "document_type": "pdf",
            "full_text": text,
            "character_count": 0,
            "status": "no_text_found"
        }

    metadata = extract_case_metadata(text)

    return {
        "file_name": Path(file_path).name,
        "document_type": "pdf",
        "full_text": text,
        "character_count": len(text),
        "metadata": metadata,
        "status": "processed"
    }


def process_and_save_legal_document(
    file_path,
    source_name="User Upload",
    source_url="local://uploaded-document"
):
    """Extract, classify and save a legal document."""

    result = process_legal_document(file_path)

    if result["status"] != "processed":
        return result

    classification = classify_document(result["full_text"])
    metadata = result["metadata"]

    database_result = add_document(
        title=metadata["title"] or Path(file_path).stem,
        document_type=classification["document_type"],
        court=metadata["court"],
        case_citation=metadata["case_citation"],
        judgment_date=metadata["judgment_date"],
        jurisdiction=metadata["jurisdiction"],
        case_number=metadata["case_number"],
        judges=metadata["judges"],
        source_name=source_name,
        source_url=source_url,
        full_text=result["full_text"]
    )

    result["classification"] = classification
    result["database_status"] = database_result["status"]
    result["document_id"] = database_result["document_id"]

    return result

def clean_judgment_paragraph_text(text):
    """Remove repeated PDF headers and footers from paragraph text."""
    # Remove page numbers followed by the PDF backspace character.
    text = re.sub(r"\s*\d+\x08\s*", " ", text)
    text = re.sub(
        r"\s*\d+\s+\[2026\]\s+2\s+S\.C\.R\.\s*",
        " ",
        text
    )

    text = re.sub(
        r"\[2026\]\s+2\s+S\.C\.R\.",
        "",
        text
    )

    text = re.sub(
        r"Supreme Court Reports",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"State of West Bengal\s*&\s*Ors\.\s+v\.\s+Jai Hind Pvt\.\s+Ltd\.",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text

def extract_judgment_paragraphs(full_text):
    """Extract numbered paragraphs from the main judgment."""

    lines = full_text.splitlines()

    paragraphs = []
    current_number = None
    current_text = []
    current_page = None
    current_paragraph_page = None
    paragraph_index = 0
    judgment_started = False

    for line in lines:

        page_match = re.match(
            r"--- Page (\d+) ---",
            line.strip()
        )

        if page_match:
            current_page = int(page_match.group(1))
            continue

        if line.strip() == "THE CHALLENGE":
            judgment_started = True
            continue

        if not judgment_started:
            continue

        match = re.match(
            r"^\s*(\d{1,2})\.\s+(.*)$",
            line
        )

        if match:
            number = int(match.group(1))
            content = match.group(2).strip()

            # Main judgment paragraphs are sequentially numbered.
            expected_number = (
                int(current_number) + 1
                if current_number is not None
                else 1
            )

            if number == expected_number:

                if current_number is not None:
                    text = " ".join(current_text).strip()
                    text = clean_judgment_paragraph_text(text)
                    text = re.sub(
                        r"\s*Result of the case:.*$",
                        "",
                        text,
                        flags=re.IGNORECASE
                    )

                    text = re.sub(
                        r"\s*†Headnotes prepared by:.*$",
                        "",
                        text,
                        flags=re.IGNORECASE
                    )
                    if text:
                        paragraph_index += 1

                        paragraphs.append({
                            "paragraph_index": paragraph_index,
                            "paragraph_number": current_number,
                            "page_number": current_paragraph_page,
                            "paragraph_text": text
                        })

                current_number = str(number)
                current_paragraph_page = current_page
                current_text = [content] if content else []
                continue

        if current_number is not None:
            cleaned = line.strip()

            if cleaned and not cleaned.startswith("--- Page"):
                current_text.append(cleaned)

    if current_number is not None:
        text = " ".join(current_text).strip()
        text = clean_judgment_paragraph_text(text)
        text = re.sub(
            r"\s*Result of the case:.*$",
            "",
            text,
            flags=re.IGNORECASE
        )

        text = re.sub(
            r"\s*†Headnotes prepared by:.*$",
            "",
            text,
            flags=re.IGNORECASE
        )
        if text:
            paragraph_index += 1

            paragraphs.append({
                "paragraph_index": paragraph_index,
                "paragraph_number": current_number,
                "page_number": current_paragraph_page,
                "paragraph_text": text
            })

    return paragraphs