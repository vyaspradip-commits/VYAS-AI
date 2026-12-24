from pathlib import Path
import pymupdf
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "raw"
    / "english"
    / "constitution_of_india.pdf"
)

with pymupdf.open(PDF_PATH) as document:
    for page_number in [0, 1, 2, 5, 10]:
        if page_number >= len(document):
            continue
        page = document[page_number]
        text = page.get_text("text")
        print(f"\n--- PAGE {page_number + 1} ---")
        print(text[:1000])
        print("\nHindi Unicode present:", any(
            "\u0900" <= char <= "\u097E"
            for char in text
        ))