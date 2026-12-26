from pathlib import Path
import re
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEXT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india_unsorted_clean.txt"
)
ORIGINAL_TEXT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india_unsorted.txt"
)
def normalize(text):
    return re.sub(r"\s+"," ", text).strip()
def validate_content_preservation(original_text, cleaned_text):
    if normalize(original_text) != normalize(cleaned_text):
        raise ValueError("FAIL: Cleaned text does not preserve original content.")
    print("Content preservation: PASSED")
def main():
    if not TEXT_PATH.exists():
        raise FileNotFoundError(TEXT_PATH)
    if not ORIGINAL_TEXT_PATH.exists():
        raise FileNotFoundError(ORIGINAL_TEXT_PATH)
    text = TEXT_PATH.read_text(encoding="utf-8")

    original_text = ORIGINAL_TEXT_PATH.read_text(encoding="utf-8")
    validate_content_preservation(original_text, text)
    checks = {
        "Article 1": r"(?i)\b1\s*\.",
        "Article 202": r"(?i)\b202\s*\.",
        "Article 370": r"(?i)\b370\s*\.",
        "106th Amendment": r"(?i)One Hundred and Sixth Amendment",
        "Article 330A": r"(?i)\b330A\b",
        "Article 332A": r"(?i)\b332A\b",
        "Article 334A": r"(?i)\b334A\b",
        "Jammu and Kashmir": r"(?i)Jammu and Kashmir",
        "Schedules": r"(?i)\bSCHEDULE\b",
    }

    print("\nFile:", TEXT_PATH.name)
    print("Characters:", len(text))
    print("Words:", len(text.split()))
    print("Lines:", len(text.splitlines()))
    quality_checks ={
        "Replacement characters": text.count("\ufffd") == 0,
        "Null characters": text.count("\x00") == 0,
    }
    print("\nText quality checks:")
    failed = False
    for name, passed in quality_checks.items():
        status = "PASSED" if passed else "FAILED"
        print(f"{name}: {status}")
        if not passed:
            failed = True
    print("\nRequired legal marker checks:")
    for name, pattern in checks.items():
        found = re.search(pattern, text) is not None
        status = "FOUND" if found else "NOT FOUND"
        print(f"{name}: {status}")
        if not found:
            failed = True
    print("\nOverall result:", "FAILED" if failed else "PASSED")
    if failed:
        sys.exit(1)
if __name__ == "__main__":
    main()
