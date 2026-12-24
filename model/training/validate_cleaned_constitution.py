from pathlib import Path
import re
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
def validate_content_preservation(original_text, cleaned_text):
    normalize = lambda text: re.sub(r"\s+", " ", text).strip()
    if normalize(original_text) != normalize(cleaned_text):
        raise ValueError("Cleaned text does not preserve original content.")
    print("Content preservation: PASSED")
def main():
    if not TEXT_PATH.exists():
        raise FileNotFoundError(TEXT_PATH)

    text = TEXT_PATH.read_text(encoding="utf-8")
    if not ORIGINAL_TEXT_PATH.exists():
        raise FileNotFoundError(ORIGINAL_TEXT_PATH)
    original_text = ORIGINAL_TEXT_PATH.read_text(encoding="utf-8")
    validate_content_preservation(original_text, text)
    checks = {
        "Article 1": "Article 1",
        "Article 202": "Article 202",
        "Article 370": "Article 370",
        "106th Amendment": "One Hundred and Sixth Amendment",
        "Schedules reference": "SCHEDULE",
    }

    print("File:", TEXT_PATH.name)
    print("Characters:", len(text))
    print("Words:", len(text.split()))
    print("Lines:", len(text.splitlines()))
    print("Replacement characters:", text.count("\ufffd"))
    print("Null characters:", text.count("\x00"))
    print("Hindi characters:", sum(
        "\u0900" <= char <= "\u097f" for char in text
    ))

    print("\nRequired marker checks:")
    for name, marker in checks.items():
        print(f"{name}: {'FOUND' if marker.lower() in text.lower() else 'NOT FOUND'}")

if __name__ == "__main__":
    main()