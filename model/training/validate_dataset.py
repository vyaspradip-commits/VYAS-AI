import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_PATH = (
    PROJECT_ROOT
    / "legal_data"
    / "metadata"
    / "dataset_registry.json"
)

SUPPORTED_SCHEMA_VERSION = "1.0.0"

ALLOWED_LANGUAGES = {
    "english",
    "hindi",
    "gujarati",
}

REQUIRED_FIELDS = [
    "dataset_id",
    "processed_file",
    "source_url",
    "language",
    "permission_status",
    "license_review_status",
    "confidential",
    "approved_for_training",
    "sha256",
]


def calculate_sha256(file_path):
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_source_url(url):
    if not isinstance(url, str):
        return False

    parsed = urlparse(url)

    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.netloc)
        and "." in parsed.netloc
        and "ADD_OFFICIAL_SOURCE_URL" not in url
    )


def validate_file_path(relative_path, allowed_extensions=(".txt",)):
    if not isinstance(relative_path, str):
        return None
    path = Path(relative_path)
    if path.is_absolute():
        return None
    if ".." in path.parts:
        return None
    if path.suffix.lower() not in allowed_extensions:
        return None
    resolved=(PROJECT_ROOT/path).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return None
    return resolved

def validate_record(record, seen_files):
    errors = []

    if not isinstance(record, dict):
        return ["Record must be a JSON object."]

    for field in REQUIRED_FIELDS:
        if field not in record:
            errors.append(f"Missing required field: {field}")

    if errors:
        return errors

    dataset_id = record["dataset_id"]

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        errors.append("Invalid dataset_id.")

    language = record["language"]

    if language not in ALLOWED_LANGUAGES:
        errors.append(f"Unsupported language: {language}")

    if record["permission_status"] != "approved":
        errors.append("Source permission is not approved.")

    if record["license_review_status"] != "approved":
        errors.append("License review is not approved.")

    if record["confidential"] is not False:
        errors.append("Confidential documents cannot be used.")

    if record["approved_for_training"] is not True:
        errors.append("Document is not approved for training.")

    if not validate_source_url(record["source_url"]):
        errors.append("Source URL is missing or invalid.")

    expected_hash = record["sha256"]

    if (
        not isinstance(expected_hash, str)
        or not re.fullmatch(r"[a-fA-F0-9]{64}", expected_hash)
    ):
        errors.append("Invalid SHA-256 format.")

    file_path = validate_file_path(record["processed_file"])

    if file_path is None:
        errors.append("Unsafe or invalid processed_file path.")
        return errors

    if record["processed_file"] in seen_files:
        errors.append("Duplicate processed_file entry.")

    seen_files.add(record["processed_file"])

    if not file_path.exists():
        errors.append(f"Dataset file not found: {file_path}")
        return errors

    if not file_path.is_file():
        errors.append("Dataset path is not a file.")
        return errors

    if file_path.stat().st_size == 0:
        errors.append("Dataset file is empty.")
        return errors

    actual_hash = calculate_sha256(file_path)

    if actual_hash.lower() != expected_hash.lower():
        errors.append("SHA-256 mismatch. File may have changed.")
    # Validate original source file (PDF), when registered
    raw_file = record.get("raw_file")
    raw_hash = record.get("raw_file_sha256")

    if raw_file is not None or raw_hash is not None:
        if not raw_file:
            errors.append("Missing raw_file path.")
        elif not raw_hash:
            errors.append("Missing raw_file_sha256.")

        if raw_file:
            raw_path = validate_file_path(raw_file, allowed_extensions=(".pdf"),)

            if raw_path is None:
                errors.append("Unsafe or invalid raw_file path.")
            elif not raw_path.exists():
                errors.append(
                    f"Original source file not found: {raw_path}"
                )
            elif not raw_path.is_file():
                errors.append("Original source path is not a file.")
            elif raw_path.stat().st_size == 0:
                errors.append("Original source file is empty.")
            elif (
                not isinstance(raw_hash, str)
                or not re.fullmatch(
                    r"[a-fA-F0-9]{64}", raw_hash
                )
            ):
                errors.append("Invalid raw_file_sha256 format.")
            else:
                actual_raw_hash = calculate_sha256(raw_path)

                if actual_raw_hash.lower() != raw_hash.lower():
                    errors.append(
                        "Original source SHA-256 mismatch. "
                        "Source file may have changed."
                    )
    
    return errors

def validate_registry_structure(registry):
    errors = []

    if not isinstance(registry, dict):
        return ["Registry root must be a JSON object."]

    if not registry.get("registry_name"):
        errors.append("Missing registry name.")

    if registry.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        errors.append("Unsupported registry schema version.")

    if not isinstance(registry.get("records"), list):
        errors.append("Registry records must be a list.")

    return errors
def validate_registry():
    if not REGISTRY_PATH.exists():
        print("ERROR: Dataset registry not found.")
        return False

    try:
        with REGISTRY_PATH.open("r", encoding="utf-8") as file:
            registry = json.load(file)

    except json.JSONDecodeError as error:
        print(f"ERROR: Invalid registry JSON: {error}")
        return False

    if not isinstance(registry, dict):
        print("ERROR: Registry root must be a JSON object.")
        return False

    if registry.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        print("ERROR: Unsupported registry schema version.")
        return False

    records = registry.get("records")

    if not isinstance(records, list):
        print("ERROR: Registry records must be a list.")
        return False

    if not records:
        print("ERROR: No dataset records found.")
        return False

    seen_files = set()
    approved_count = 0
    rejected_count = 0

    for index, record in enumerate(records, start=1):
        print(f"\nValidating record {index}...")

        errors = validate_record(record, seen_files)

        if errors:
            rejected_count += 1
            print("STATUS: REJECTED")

            for error in errors:
                print(f"  - {error}")

        else:
            approved_count += 1
            print("STATUS: APPROVED")

    print("\n========== DATASET VALIDATION ==========")
    print(f"Total records: {len(records)}")
    print(f"Approved records: {approved_count}")
    print(f"Rejected records: {rejected_count}")

    if rejected_count > 0 or approved_count == 0:
        print("\nTRAINING BLOCKED.")
        return False

    print("\nDATASET VALIDATION PASSED.")
    print("Dataset is eligible for the training pipeline.")
    return True


if __name__ == "__main__":
    success = validate_registry()

    if not success:
        raise SystemExit(1)