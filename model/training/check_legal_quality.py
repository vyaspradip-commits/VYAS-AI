import json
import re
from collections import Counter
from pathlib import Path
import unicodedata
from model.training.validate_dataset import (
    PROJECT_ROOT,
    REGISTRY_PATH,
    validate_file_path
)

MIN_DOCUMENT_CHARACTERS = 1000
MAX_REPLACEMENT_CHARACTER_RATIO = 0.001
MAX_REPEATED_LINE_RATIO = 0.20
MAX_SUSPICIOUS_LINE_RATIO = 0.10

LEGAL_PATTERNS = {
    "article": re.compile(r"\barticle\s+\d+[A-Z]?\b", re.IGNORECASE,),
    "section": re.compile(r"\bsection\s+\d+[A-Z]?\b", re.IGNORECASE,),
    "schedule": re.compile(r"\bschedule\s+\d+[IVX\d]+\b", re.IGNORECASE,),
    "amendment": re.compile(r"\b(amendment|amending)\b", re.IGNORECASE,),
    "court": re.compile(r"\b(supreme court|high court|district court)\b", re.IGNORECASE,),
}

MOJIBAKE_PATTERNS = [
    re.compile(r"Ã[\x80-\xBF]"),
    re.compile(r"Â[\x80-\xBF]"),
    re.compile(r"â€[‹-™]"),
    re.compile(r"ðŸ[\x80-\xBF]"),
    re.compile(r"ï¿½"),
]
REPEATED_CHARACTER_PATTERN = re.compile(r"(.)\1{9,}")

def load_registry():
    if not REGISTRY_PATH.is_file():
        raise SystemExit("Dataset registry not found.")
    try:
        with REGISTRY_PATH.open("r", encoding="utf-8",) as file:
            registry = json.load(file)
    except json.JSONDecodeError as error:
        raise SystemExit(f"Invalid registry JSON: {error}")
    if not isinstance(registry, dict):
        raise SystemExit("Registry root must be JSON object.")
    records = registry.get("records")
    if not isinstance(records, list) or not records:
        raise SystemExit("No dataset records found in registry.")
    return records
def read_text_file(file_path):
    try:
        return file_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

    except OSError as error:
        raise SystemExit(
            f"Unable to read dataset file: {error}"
        )


def calculate_ratio(count, total):
    if total == 0:
        return 0.0

    return count / total


def inspect_document(record):
    dataset_id = record.get(
        "dataset_id",
        "UNKNOWN_DATASET",
    )

    print("\n" + "=" * 60)
    print("LEGAL TEXT QUALITY CHECK")
    print("=" * 60)

    print("Dataset:", dataset_id)
    print("Language:", record.get("language", "unknown"))

    file_path = validate_file_path(
        record.get("processed_file")
    )

    if file_path is None:
        print("STATUS: INVALID FILE PATH")
        print("Quality check skipped.")
        return False

    if not file_path.is_file():
        print("STATUS: FILE NOT FOUND")
        print("Quality check skipped.")
        return False

    text = read_text_file(file_path)

    if not text.strip():
        print("STATUS: EMPTY DOCUMENT")
        return False

    warnings = []
    errors = []

    total_characters = len(text)
    total_words = len(text.split())

    lines = text.splitlines()

    nonempty_lines = [
        line.strip()
        for line in lines
        if line.strip()
    ]

    total_lines = len(nonempty_lines)

    # Replacement characters commonly indicate
    # decoding or text extraction problems.
    replacement_count = text.count("\uFFFD")

    replacement_ratio = calculate_ratio(
        replacement_count,
        total_characters,
    )

    # Detect suspiciously repeated nonempty lines.
    line_counts = Counter(nonempty_lines)

    repeated_lines = [
        line
        for line, count in line_counts.items()
        if count >= 5 and len(line) > 15
    ]

    repeated_line_count = sum(
        count
        for line, count in line_counts.items()
        if count >= 5 and len(line) > 15
    )

    repeated_line_ratio = calculate_ratio(
        repeated_line_count,
        total_lines,
    )

    suspicious_lines = []
    private_use_lines = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        reasons = []
        if "\uFFFD" in line:
            reasons.append("replacement charater")
        control_chars = [char for char in line if unicodedata.category(char) == "Cc" and char not in "\t\r\n"]
        if control_chars:
            reasons.append("unexpected control character")
        if any(pattern.search(line) for pattern in MOJIBAKE_PATTERNS):
            reasons.append("possible mojibake")
        match = REPEATED_CHARACTER_PATTERN.search(line)
        if match:
            repeated_char = match.group(1)
            formatting_chars = {".", "·", "…", "-", "_", "—"}
            if repeated_char not in formatting_chars:
                reasons.append("repeated character sequence")
        private_use_chars = [char for char in line if unicodedata.category(char) == "Co"]
        if private_use_chars:
            private_use_lines.append((line_number, line, private_use_chars))
        if reasons:
            suspicious_lines.append((line_number, line, reasons))
    suspicious_line_count = len(suspicious_lines)
    suspicious_line_ratio = calculate_ratio(
        suspicious_line_count,
        total_lines,
    )

    # Check legal terminology patterns.
    legal_pattern_counts = {
        name: len(pattern.findall(text))
        for name, pattern in LEGAL_PATTERNS.items()
    }

    # Detect common PDF extraction artifacts.
    page_marker_count = len(
        re.findall(
            r"\b(page\s+\d+|-\s*\d+\s*-)\b",
            text,
            re.IGNORECASE,
        )
    )

    broken_word_count = len(
        re.findall(
            r"\w-\s*\n\s*\w",
            text,
        )
    )

    broken_word_examples = re.findall(
        r"\w{2,}-\s*\n\s*\w{2,}",
        text,
    )

    # Report statistics.
    print("\nDOCUMENT STATISTICS")
    print("-" * 40)

    print("Characters:", total_characters)
    print("Words:", total_words)
    print("Lines:", len(lines))
    print("Non-empty lines:", total_lines)
    print("Replacement characters:", replacement_count)
    print("Repeated lines:", repeated_line_count)
    print("Suspicious lines:", suspicious_line_count)
    print("Possible page markers:", page_marker_count)
    print("Possible split words:", broken_word_count)
    print("Private-use character lines:", len(private_use_lines))
    print("\nLEGAL STRUCTURE INDICATORS")
    print("-" * 40)

    for name, count in legal_pattern_counts.items():
        print(f"{name.title()} references:", count)

    print("\nQUALITY WARNINGS")
    print("-" * 40)

    if total_characters < MIN_DOCUMENT_CHARACTERS:
        errors.append(
            "Document is too short for meaningful quality assessment."
        )

    if replacement_ratio > MAX_REPLACEMENT_CHARACTER_RATIO:
        errors.append(
            "High number of replacement characters detected."
        )

    if repeated_line_ratio > MAX_REPEATED_LINE_RATIO:
        warnings.append(
            "Excessive repeated lines detected."
        )

    if suspicious_line_ratio > MAX_SUSPICIOUS_LINE_RATIO:
        warnings.append(
            "Suspicious characters or extraction artifacts detected."
        )

    if not any(legal_pattern_counts.values()):
        warnings.append(
            "No common legal structure indicators detected."
        )

    if broken_word_count > 100:
        warnings.append(
            "Many possible split words detected."
        )

    if not warnings and not errors:
        print("No major heuristic quality problems detected.")

    for warning in warnings:
        print("WARNING:", warning)

    for error in errors:
        print("ERROR:", error)

    if repeated_lines:
        print("\nEXAMPLE REPEATED LINES")
        print("-" * 40)

        for line in repeated_lines[:5]:
            print(repr(line[:200]))
    if suspicious_lines:
        print("\nEXAMPLE SUSPICIOUS LINES")
        print("-" * 40)
        for line_number, line, reasons in suspicious_lines[:10]:
            print(f"Line {line_number}: {', '.join(reasons)}")
            print(repr(line[:200]))
    if private_use_lines:
        print("\nEXAMPLE PRIVATE-USE CHARACTER LINES")
        print("-" * 40)
        for line_number, line, chars in private_use_lines[:5]:
            encoded = [
                f"U+{ord(char):04x}"
                for char in chars
            ]
            print(f"Line {line_number}: {encoded}")
            print(repr(line[:200]))
    if broken_word_examples:
            print("\nEXAMPLE POSSIBLE SPLIT WORDS")
            print("-" * 40)
            for example in broken_word_examples[:10]:
                print(repr(example))
    print("\nQUALITY RESULT")
    print("-" * 40)

    if errors:
        print("STATUS: FAILED")
        return False

    if warnings:
        print("STATUS: REVIEW REQUIRED")
        return True

    print("STATUS: PRELIMINARY CHECK PASSED")
    return True


def main():
    records = load_registry()

    passed = 0
    failed = 0

    for record in records:

        if not isinstance(record, dict):
            print("\nInvalid registry record.")
            failed += 1
            continue

        result = inspect_document(record)

        if result:
            passed += 1
        else:
            failed += 1

    print("\n" + "=" * 60)
    print("LEGAL QUALITY CHECK SUMMARY")
    print("=" * 60)

    print("Total documents:", len(records))
    print("Documents checked:", passed)
    print("Documents failed:", failed)

    print(
        "\nNOTE: This script checks text quality heuristically."
    )

    print(
        "It does not verify legal authenticity, completeness,"
    )

    print(
        "citation correctness, licensing, or training approval."
    )


if __name__ == "__main__":
    main()
