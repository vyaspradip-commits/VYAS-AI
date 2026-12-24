from pathlib import Path
import re
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india_unsorted.txt"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india_unsorted_clean.txt"
)


def clean_text(text):
    # Normalize Unicode without changing legal wording
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    cleaned_lines = []

    for line in text.splitlines():
        # Remove leading/trailing whitespace
        line = line.strip()

        # Normalize repeated spaces and tabs inside lines
        line = re.sub(r"[ \t]+", " ", line)

        cleaned_lines.append(line)

    # Preserve paragraph breaks but collapse excessive blank lines
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    raw_text = INPUT_PATH.read_text(encoding="utf-8")

    cleaned_text = clean_text(raw_text)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        cleaned_text,
        encoding="utf-8",
    )

    print("Cleaning completed.")
    print("Original characters:", len(raw_text))
    print("Cleaned characters:", len(cleaned_text))
    print("Original lines:", len(raw_text.splitlines()))
    print("Cleaned lines:", len(cleaned_text.splitlines()))
    print("Replacement characters:", cleaned_text.count("\ufffd"))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()