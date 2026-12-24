import tempfile
import unittest
from unittest import mock
from pathlib import Path

from model.training import validate_dataset as validator

class TestValidateDataset(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.dataset_dir = self.root / "legal_data" / "training"
        self.dataset_dir.mkdir(parents=True)

        self.dataset_file = self.dataset_dir / "sample.txt"
        self.dataset_file.write_text(
            "This is a permitted legal training document.",
            encoding="utf-8",
        )

        self.patcher = mock.patch.object(
            validator,
            "PROJECT_ROOT",
            self.root,
        )
        self.patcher.start()

        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

        self.seen_files = set()

        self.record = {
            "dataset_id": "test-dataset-001",
            "processed_file": "legal_data/training/sample.txt",
            "source_url": "https://example.com/legal-document",
            "language": "english",
            "permission_status": "approved",
            "license_review_status": "approved",
            "confidential": False,
            "approved_for_training": True,
            "sha256": validator.calculate_sha256(
                self.dataset_file
            ),
        }

    def validate(self):
        return validator.validate_record(
            self.record,
            set(),
        )

    def test_valid_record_is_accepted(self):
        self.assertEqual(self.validate(), [])

    def test_unapproved_permission_is_rejected(self):
        self.record["permission_status"] = "review_required"

        errors = self.validate()

        self.assertTrue(
            any("permission" in error.lower() for error in errors)
        )

    def test_unapproved_license_is_rejected(self):
        self.record["license_review_status"] = "review_required"

        errors = self.validate()

        self.assertTrue(
            any("license" in error.lower() for error in errors)
        )

    def test_confidential_document_is_rejected(self):
        self.record["confidential"] = True

        errors = self.validate()

        self.assertTrue(
            any("confidential" in error.lower() for error in errors)
        )

    def test_training_approval_is_required(self):
        self.record["approved_for_training"] = False

        errors = self.validate()

        self.assertTrue(
            any("training" in error.lower() for error in errors)
        )

    def test_unsupported_language_is_rejected(self):
        self.record["language"] = "french"

        errors = self.validate()

        self.assertIn(
            "Unsupported language: french",
            errors,
        )

    def test_invalid_dataset_id_is_rejected(self):
        self.record["dataset_id"] = 123

        errors = self.validate()

        self.assertIn("Invalid dataset_id.", errors)

    def test_blank_dataset_id_is_rejected(self):
        self.record["dataset_id"] = "   "

        errors = self.validate()

        self.assertIn("Invalid dataset_id.", errors)

    def test_hash_mismatch_is_rejected(self):
        self.record["sha256"] = "0" * 64

        errors = self.validate()

        self.assertIn(
            "SHA-256 mismatch. File may have changed.",
            errors,
        )

    def test_invalid_hash_format_is_rejected(self):
        self.record["sha256"] = "invalid"

        errors = self.validate()

        self.assertIn("Invalid SHA-256 format.", errors)

    def test_missing_file_is_rejected(self):
        self.record["processed_file"] = (
            "legal_data/training/missing.txt"
        )

        errors = self.validate()

        self.assertTrue(
            any("Dataset file not found" in error for error in errors)
        )

    def test_empty_file_is_rejected(self):
        empty_file = self.dataset_dir / "empty.txt"
        empty_file.write_text("", encoding="utf-8")

        self.record["processed_file"] = (
            "legal_data/training/empty.txt"
        )
        self.record["sha256"] = validator.calculate_sha256(
            empty_file
        )

        errors = self.validate()

        self.assertIn("Dataset file is empty.", errors)

    def test_parent_directory_traversal_is_rejected(self):
        self.record["processed_file"] = "../outside.txt"

        errors = self.validate()

        self.assertIn(
            "Unsafe or invalid processed_file path.",
            errors,
        )

    def test_absolute_path_is_rejected(self):
        self.record["processed_file"] = str(
            self.dataset_file.resolve()
        )

        errors = self.validate()

        self.assertIn(
            "Unsafe or invalid processed_file path.",
            errors,
        )

    def test_non_txt_file_is_rejected(self):
        self.record["processed_file"] = (
            "legal_data/training/sample.pdf"
        )

        errors = self.validate()

        self.assertIn(
            "Unsafe or invalid processed_file path.",
            errors,
        )

    def test_invalid_source_url_is_rejected(self):
        self.record["source_url"] = "javascript:alert(1)"

        errors = self.validate()

        self.assertIn(
            "Source URL is missing or invalid.",
            errors,
        )

    def test_non_dictionary_record_is_rejected(self):
        errors = validator.validate_record(
            ["not", "a", "dictionary"],
            set(),
        )

        self.assertEqual(
            errors,
            ["Record must be a JSON object."],
        )
    def test_valid_raw_pdf_is_accepted(self):
        raw_file = self.dataset_dir / "source.pdf"
        raw_file.write_bytes(b"%PDF-1.7 test source document")
        self.record["raw_file"] =("legal_data/training/source.pdf")
        self.record["raw_file_sha256"]=(validator.calculate_sha256(raw_file))
        errors = self.validate()
        self.assertEqual(errors, [])
    def test_missing_raw_pdf_is_rejected(self):
        self.record["raw_file"] = ("legal_data/training/missing.pdf")
        self.record["raw_file_sha256"]="0"*64
        errors = self.validate()
        self.assertTrue(any("Original source file not found" in error for error in errors))
    def test_raw_pdf_hash_mismatch_is_rejected(self):
        raw_file = self.dataset_dir / "source.pdf"
        raw_file.write_bytes(b"%PDF-1.7 test source document")
        self.record["raw_file"]=("legal_data/training/source.pdf")
        self.record["raw_file_sha256"]="0"*64
        errors = self.validate()
        self.assertIn(
            "Original source SHA-256 mismatch. "
            "Source file may have changed.",
            errors,
        )
    def test_duplicate_file_is_rejected(self):
        seen_files = set()

        first_errors = validator.validate_record(
            self.record,
            seen_files,
        )

        second_errors = validator.validate_record(
            self.record,
            seen_files,
        )

        self.assertEqual(first_errors, [])
        self.assertIn(
            "Duplicate processed_file entry.",
            second_errors,
        )


class TestValidateRegistryStructure(unittest.TestCase):

    def setUp(self):
        self.registry = {
            "registry_name": "Vyas AI Test Dataset",
            "schema_version": "1.0.0",
            "records": [],
        }

    def test_valid_registry_structure(self):
        errors = validator.validate_registry_structure(
            self.registry
        )

        self.assertEqual(errors, [])

    def test_unsupported_schema_version_is_rejected(self):
        self.registry["schema_version"] = "2.0.0"

        errors = validator.validate_registry_structure(
            self.registry
        )

        self.assertTrue(
            any("schema version" in error.lower() for error in errors)
        )

    def test_missing_registry_name_is_rejected(self):
        del self.registry["registry_name"]

        errors = validator.validate_registry_structure(
            self.registry
        )

        self.assertTrue(
            any("registry name" in error.lower() for error in errors)
        )

    def test_non_list_records_are_rejected(self):
        self.registry["records"] = {}

        errors = validator.validate_registry_structure(
            self.registry
        )

        self.assertIn(
            "Registry records must be a list.",
            errors,
        )


if __name__ == "__main__":
    unittest.main()