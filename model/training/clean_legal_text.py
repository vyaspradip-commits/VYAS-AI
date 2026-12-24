from pathlib import Path
import re
import unicodedata
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india.txt"
)
OUTPUT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india_clean.txt"
)

def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    cleaned_lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text=re.sub(r"[ \t]+", " ", text)
    text=re.sub(r"[\n{3,}]", "\n\n", text)
    return text.strip()
def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)
    raw_text = INPUT_PATH.read_text(encoding="utf-8")
    cleaned_text = clean_text(raw_text)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(cleaned_text, encoding="utf-8")
    print("Cleaning completed.")
    print("Original characters:", len(raw_text))
    print("Cleaned characterd:", len(cleaned_text))
    print("Output:", OUTPUT_PATH)
if __name__ == "__main__":
    main()