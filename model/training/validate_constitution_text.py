
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEXT_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
    / "english"
    / "constitution_of_india_unsorted.txt"
)


def main():
    if not TEXT_PATH.exists():
        raise FileNotFoundError(TEXT_PATH)

    text = TEXT_PATH.read_text(encoding="utf-8")

    checks = {
        "Characters": len(text),
        "Replacement characters": text.count("\ufffd"),
        "Null characters": text.count("\x00"),
        "Article 1 present": "India, that is Bharat" in text,
        "Article 202 present": "202. Annual financial statement" in text,
        "Article 370 present": "article 370" in text.lower(),
        "106th Amendment present": "One Hundred and Sixth Amendment" in text,
        "Schedules mentioned": len(re.findall(r"\bSchedule\b", text)),
        "Hindi characters": len(re.findall(r"[\u0900-\u097F]", text)),
    }

    print("\nCONSTITUTION TEXT VALIDATION\n")

    for name, result in checks.items():
        print(f"{name}: {result}")

    if checks["Replacement characters"] or checks["Null characters"]:
        print("\nWARNING: Text encoding problems detected.")
    else:
        print("\nBasic encoding checks passed.")

    print("\nThis is a preliminary check, not legal accuracy certification.")


if __name__ == "__main__":
    main()