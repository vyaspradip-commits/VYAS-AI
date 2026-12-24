
import tempfile
import unittest

from pathlib import Path

from model.training import validate_dataset as validator


class TestValidateDataset(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.dataset_dir = (
            self.root / "legal_data" / "training"
        )

        self.dataset_dir.mkdir(parents=True)

        self.dataset_file = (
            self.dataset_dir / "sample.txt"
        )

        self.dataset_file.write_text(
            "This is a permitted legal training document.",
            encoding="utf-8",
        )

        self.patcher = unittest.mock.patch.object(
            validator,
            "PROJECT_ROOT",
            self.root,
        )

        self.patcher.start()

        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

        self.record = {
            "file": "legal_data/training/sample.txt",
            "source_url": "https://example.com/legal-document",
            "language": "english",
            "permission_status": "approved",
            "license_review": "approved",
            "confidential": False,
            "sha256": validator.calculate_sha256(
                self.dataset_file
            ),
            "case_id": "SC-2026-001",
        }

    def test_valid_record_is_accepted(self):

        errors = validator.validate_record(
            self.record
        )

        self.assertEqual(errors, [])

    def test_unapproved_permission_is_rejected(self):

        self.record["permission_status"] = "review_required"

        errors = validator.validate_record(
            self.record
        )

        self.assertTrue(
            any("permission" in error.lower() for error in errors)
        )

    def test_unapproved_license_is_rejected(self):

        self.record["license_review"] = "review_required"

        errors = validator.validate_record(
            self.record
        )

        self.assertTrue(
            any("license" in error.lower() for error in errors)
        )

    def test_confidential_document_is_rejected(self):

        self.record["confidential"] = True

        errors = validator.validate_record(
            self.record
        )

        self.assertTrue(
            any("confidential" in error.lower() for error in errors)
        )

    def test_unsupported_language_is_rejected(self):

        self.record["language"] = "french"

        errors = validator.validate_record(
            self.record
        )

        self.assertIn(
            "Unsupported language.",
            errors,
        )

    def test_invalid_case_id_is_rejected(self):

        self.record["case_id"] = 123

        errors = validator.validate_record(
            self.record
        )

        self.assertTrue(
            any("case id" in error.lower() for error in errors)
        )

    def test_blank_case_id_is_rejected(self):

        self.record["case_id"] = "   "

        errors = validator.validate_record(
            self.record
        )

        self.assertTrue(
            any("case id" in error.lower() for error in errors)
        )

    def test_hash_mismatch_is_rejected(self):

        self.record["sha256"] = "0" * 64

        errors = validator.validate_record(
            self.record
        )

        self.assertIn(
            "SHA-256 hash does not match.",
            errors,
        )

    def test_invalid_hash_format_is_rejected(self):

        self.record["sha256"] = "invalid"

        errors = validator.validate_record(
            self.record
        )

        self.assertIn(
            "Invalid SHA-256 format.",
            errors,
        )

    def test_missing_file_is_rejected(self):

        self.record["file"] = (
            "legal_data/training/missing.txt"
        )

        errors = validator.validate_record(
            self.record
        )

        self.assertTrue(
            any("does not exist" in error.lower() for error in errors)
        )

    def test_empty_file_is_rejected(self):

        empty_file = (
            self.dataset_dir / "empty.txt"
        )

        empty_file.write_text(
            "",
            encoding="utf-8",
        )

        self.record["file"] = (
            "legal_data/training/empty.txt"
        )

        self.record["sha256"] = (
            validator.calculate_sha256(empty_file)
        )

        errors = validator.validate_record(
            self.record
        )

        self.assertIn(
            "Dataset file is empty.",
            errors,
        )

    def test_parent_directory_traversal_is_rejected(self):

        self.record["file"] = "../outside.txt"

        errors = validator.validate_record(
            self.record
        )

        self.assertIn(
            "Parent-directory traversal is not allowed.",
            errors,
        )

    def test_absolute_path_is_rejected(self):

        self.record["file"] = str(self.dataset_file.resolve())

        errors = validator.validate_record(
            self.record
        )

        self.assertIn(
            "Absolute file paths are not allowed.",
            errors,
        )

    def test_non_txt_file_is_rejected(self):

        self.record["file"] = "legal_data/training/sample.pdf"

        errors = validator.validate_record(
            self.record
        )

        self.assertIn(
            "Training dataset files must use the .txt extension.",
            errors,
        )

    def test_invalid_source_url_is_rejected(self):

        self.record["source_url"] = "javascript:alert(1)"

        errors = validator.validate_record(
            self.record
        )

        self.assertTrue(
            any("HTTP or HTTPS" in error for error in errors)
        )

    def test_non_dictionary_record_is_rejected(self):

        errors = validator.validate_record(
            ["not", "a", "dictionary"]
        )

        self.assertEqual(
            errors,
            ["Record must be a JSON object."],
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