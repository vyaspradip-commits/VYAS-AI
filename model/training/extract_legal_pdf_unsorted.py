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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india_unsorted.txt"
)

def extract_pdf_text(pdf_path):
    text_parts = []
    with pymupdf.open(pdf_path) as document:
        print("Pages:", len(document))
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text", sort=False)
            text_parts.append(text)
            if page_number % 25 == 0:
                print(f"Extracted page {page_number}")
    return "\n".join(text_parts)
def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")
    text = extract_pdf_text(PDF_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    print("\nUnsorted extraction completed.")
    print("Characters:", len(text))
    print("Output:", OUTPUT_PATH)

if __name__ == "__main__":
    main()