
import unittest
from unittest.mock import patch

import torch

from model.architecture.config import VyasConfig
from model.training.dataset import (
    VyasTextDataset,
    create_datasets,
    group_documents,
    split_document_groups,
    validate_tokenizer_compatibility,
)


class FakeEncoding:

    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:

    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size

        self.special_tokens = {
            "[PAD]": 0,
            "[UNK]": 1,
            "[BOS]": 2,
            "[EOS]": 3,
        }

    def get_vocab_size(self):
        return self.vocab_size

    def token_to_id(self, token):
        return self.special_tokens.get(token)

    def encode(self, text):
        ids = [
            10 + (ord(char) % 20)
            for char in text
        ]
        return FakeEncoding(ids)


class TestVyasDataset(unittest.TestCase):

    def setUp(self):
        self.tokenizer = FakeTokenizer()

        self.documents = [
            {
                "file": "artificial_english.txt",
                "language": "english",
                "text": "ABC",
            }
        ]

        self.context_length = 4

    def test_input_target_shift(self):
        dataset = VyasTextDataset(
            self.documents,
            self.tokenizer,
            context_length=self.context_length,
        )

        input_ids, target_ids = dataset[0]

        self.assertEqual(
            input_ids[1:].tolist(),
            target_ids[:-1].tolist(),
        )

    def test_tensor_shapes(self):
        dataset = VyasTextDataset(
            self.documents,
            self.tokenizer,
            context_length=self.context_length,
        )

        input_ids, target_ids = dataset[0]

        self.assertEqual(
            input_ids.shape,
            (self.context_length,),
        )

        self.assertEqual(
            target_ids.shape,
            (self.context_length,),
        )

        self.assertEqual(input_ids.dtype, torch.long)
        self.assertEqual(target_ids.dtype, torch.long)

    def test_padding_uses_pad_token(self):
        dataset = VyasTextDataset(
            self.documents,
            self.tokenizer,
            context_length=8,
        )

        input_ids, target_ids = dataset[0]

        self.assertEqual(
            input_ids[-1].item(),
            self.tokenizer.token_to_id("[PAD]"),
        )

        self.assertEqual(
            target_ids[-1].item(),
            self.tokenizer.token_to_id("[PAD]"),
        )

    def test_special_token_ids_match_config(self):
        config = VyasConfig()
        config.validate()

        self.assertEqual(
            self.tokenizer.token_to_id("[PAD]"),
            config.pad_token_id,
        )

        self.assertEqual(
            self.tokenizer.token_to_id("[UNK]"),
            config.unk_token_id,
        )

        self.assertEqual(
            self.tokenizer.token_to_id("[BOS]"),
            config.bos_token_id,
        )

        self.assertEqual(
            self.tokenizer.token_to_id("[EOS]"),
            config.eos_token_id,
        )

    def test_empty_documents_produce_no_samples(self):
        dataset = VyasTextDataset(
            [
                {
                    "file": "empty.txt",
                    "language": "english",
                    "text": "",
                }
            ],
            self.tokenizer,
            context_length=self.context_length,
        )

        self.assertEqual(len(dataset), 0)

    def test_invalid_context_length(self):
        with self.assertRaises(ValueError):
            VyasTextDataset(
                self.documents,
                self.tokenizer,
                context_length=0,
            )

    def test_default_model_context_length_is_accepted(self):
        config = VyasConfig(context_length=256)

        dataset = VyasTextDataset(
            self.documents,
            self.tokenizer,
            context_length=256,
            model_config=config,
        )

        self.assertEqual(dataset.context_length, 256)

    def test_smaller_context_length_is_accepted(self):
        config = VyasConfig(context_length=256)

        dataset = VyasTextDataset(
            self.documents,
            self.tokenizer,
            context_length=128,
            model_config=config,
        )

        self.assertEqual(dataset.context_length, 128)

    def test_context_length_exceeding_model_limit_is_rejected(self):
        config = VyasConfig(context_length=256)

        with self.assertRaisesRegex(
            ValueError,
            "cannot exceed model context length",
        ):
            VyasTextDataset(
                self.documents,
                self.tokenizer,
                context_length=512,
                model_config=config,
            )

    def test_boolean_context_length_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "positive integer",
        ):
            VyasTextDataset(
                self.documents,
                self.tokenizer,
                context_length=True,
            )

    def test_float_context_length_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "positive integer",
        ):
            VyasTextDataset(
                self.documents,
                self.tokenizer,
                context_length=4.5,
            )

    def test_negative_context_length_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "positive integer",
        ):
            VyasTextDataset(
                self.documents,
                self.tokenizer,
                context_length=-1,
            )

    def test_tokenizer_config_compatibility(self):
        tokenizer = validate_tokenizer_compatibility(
            self.tokenizer
        )

        self.assertIs(tokenizer, self.tokenizer)

    def test_tokenizer_vocab_size_matches_config(self):
        config = VyasConfig(vocab_size=8000)

        tokenizer = validate_tokenizer_compatibility(
            self.tokenizer,
            model_config=config,
        )

        self.assertIs(tokenizer, self.tokenizer)

    def test_tokenizer_vocab_size_mismatch_is_rejected(self):
        config = VyasConfig(vocab_size=7999)

        with self.assertRaisesRegex(
            ValueError,
            "vocabulary size mismatch",
        ):
            validate_tokenizer_compatibility(
                self.tokenizer,
                model_config=config,
            )

    def test_tokenizer_id_mismatch_is_rejected(self):

        class IncorrectTokenizer(FakeTokenizer):

            def token_to_id(self, token):
                if token == "[PAD]":
                    return 5

                return super().token_to_id(token)

        tokenizer = IncorrectTokenizer()

        with self.assertRaisesRegex(
            ValueError,
            "Token ID mismatch",
        ):
            validate_tokenizer_compatibility(tokenizer)


class TestDocumentGrouping(unittest.TestCase):

    def setUp(self):

        self.documents = [
            {
                "file": "document_one.txt",
                "case_id": "SC:2024:INSC:100",
                "sha256": "a" * 64,
            },
            {
                "file": "document_two.txt",
                "case_id": "SC:2024:INSC:100",
                "sha256": "b" * 64,
            },
            {
                "file": "document_three.txt",
                "case_id": "SC:2024:INSC:200",
                "sha256": "c" * 64,
            },
        ]

    def test_documents_with_same_case_id_are_grouped(self):

        groups = group_documents(self.documents)

        self.assertEqual(len(groups), 2)

        grouped_files = [
            {document["file"] for document in group}
            for group in groups
        ]

        self.assertIn(
            {"document_one.txt", "document_two.txt"},
            grouped_files,
        )

    def test_documents_with_same_sha256_are_grouped(self):

        documents = [
            {
                "file": "original.txt",
                "sha256": "a" * 64,
            },
            {
                "file": "duplicate.txt",
                "sha256": "a" * 64,
            },
            {
                "file": "other.txt",
                "sha256": "b" * 64,
            },
        ]

        groups = group_documents(documents)

        self.assertEqual(len(groups), 2)

        grouped_files = [
            {document["file"] for document in group}
            for group in groups
        ]

        self.assertIn(
            {"original.txt", "duplicate.txt"},
            grouped_files,
        )

    def test_transitive_relationships_are_grouped(self):

        documents = [
            {
                "file": "document_a.txt",
                "case_id": "CASE-A",
                "sha256": "a" * 64,
            },
            {
                "file": "document_b.txt",
                "case_id": "CASE-B",
                "sha256": "a" * 64,
            },
            {
                "file": "document_c.txt",
                "case_id": "CASE-B",
                "sha256": "c" * 64,
            },
            {
                "file": "document_d.txt",
                "case_id": "CASE-D",
                "sha256": "d" * 64,
            },
        ]

        groups = group_documents(documents)

        self.assertEqual(len(groups), 2)

        grouped_files = [
            {document["file"] for document in group}
            for group in groups
        ]

        self.assertIn(
            {
                "document_a.txt",
                "document_b.txt",
                "document_c.txt",
            },
            grouped_files,
        )

    def test_case_id_comparison_is_case_insensitive(self):

        documents = [
            {
                "file": "document_a.txt",
                "case_id": "SC:2024:INSC:100",
            },
            {
                "file": "document_b.txt",
                "case_id": "sc:2024:insc:100",
            },
        ]

        groups = group_documents(documents)

        self.assertEqual(len(groups), 1)

    def test_different_case_ids_remain_separate(self):

        groups = group_documents(self.documents)

        self.assertEqual(len(groups), 2)

    def test_blank_case_id_is_rejected(self):

        documents = [
            {
                "file": "invalid.txt",
                "case_id": " ",
            }
        ]

        with self.assertRaisesRegex(
            ValueError,
            "case_id must be a non-empty string",
        ):
            group_documents(documents)

    def test_non_string_case_id_is_rejected(self):

        documents = [
            {
                "file": "invalid.txt",
                "case_id": 12345,
            }
        ]

        with self.assertRaisesRegex(
            ValueError,
            "case_id must be a non-empty string",
        ):
            group_documents(documents)

    def test_blank_sha256_is_rejected(self):

        documents = [
            {
                "file": "invalid.txt",
                "sha256": " ",
            }
        ]

        with self.assertRaisesRegex(
            ValueError,
            "SHA-256 must be a non-empty string",
        ):
            group_documents(documents)


class TestDocumentGroupSplitting(unittest.TestCase):

    def setUp(self):

        self.documents = [
            {
                "file": "case_a_original.txt",
                "case_id": "CASE-A",
                "sha256": "a" * 64,
            },
            {
                "file": "case_a_copy.txt",
                "case_id": "CASE-A",
                "sha256": "b" * 64,
            },
            {
                "file": "case_b_original.txt",
                "case_id": "CASE-B",
                "sha256": "c" * 64,
            },
            {
                "file": "case_b_copy.txt",
                "case_id": "CASE-B",
                "sha256": "d" * 64,
            },
            {
                "file": "case_c_original.txt",
                "case_id": "CASE-C",
                "sha256": "e" * 64,
            },
            {
                "file": "case_d_original.txt",
                "case_id": "CASE-D",
                "sha256": "f" * 64,
            },
        ]

    def test_no_case_group_leakage_between_splits(self):

        (
            training,
            validation,
            training_groups,
            validation_groups,
        ) = split_document_groups(
            self.documents,
            validation_ratio=0.5,
            seed=42,
        )

        training_cases = {
            document["case_id"]
            for document in training
        }

        validation_cases = {
            document["case_id"]
            for document in validation
        }

        self.assertTrue(training)
        self.assertTrue(validation)

        self.assertEqual(
            training_cases.intersection(validation_cases),
            set(),
        )

        self.assertEqual(
            training_groups + validation_groups,
            4,
        )

    def test_all_documents_are_preserved(self):

        training, validation, _, _ = split_document_groups(
            self.documents,
            validation_ratio=0.5,
            seed=42,
        )

        original_files = {
            document["file"]
            for document in self.documents
        }

        split_files = {
            document["file"]
            for document in training + validation
        }

        self.assertEqual(original_files, split_files)

    def test_splitting_is_deterministic(self):

        first = split_document_groups(
            self.documents,
            validation_ratio=0.5,
            seed=42,
        )

        second = split_document_groups(
            self.documents,
            validation_ratio=0.5,
            seed=42,
        )

        first_training = [
            document["file"]
            for document in first[0]
        ]

        second_training = [
            document["file"]
            for document in second[0]
        ]

        first_validation = [
            document["file"]
            for document in first[1]
        ]

        second_validation = [
            document["file"]
            for document in second[1]
        ]

        self.assertEqual(first_training, second_training)
        self.assertEqual(first_validation, second_validation)

    def test_zero_validation_ratio_uses_all_training_groups(self):

        training, validation, train_count, val_count = (
            split_document_groups(
                self.documents,
                validation_ratio=0,
                seed=42,
            )
        )

        self.assertEqual(len(training), len(self.documents))
        self.assertEqual(validation, [])
        self.assertEqual(train_count, 4)
        self.assertEqual(val_count, 0)

    def test_single_group_has_no_validation_split(self):

        documents = [
            {
                "file": "one.txt",
                "case_id": "CASE-A",
                "sha256": "a" * 64,
            },
            {
                "file": "two.txt",
                "case_id": "CASE-A",
                "sha256": "b" * 64,
            },
        ]

        training, validation, train_count, val_count = (
            split_document_groups(
                documents,
                validation_ratio=0.2,
                seed=42,
            )
        )

        self.assertEqual(len(training), 2)
        self.assertEqual(validation, [])
        self.assertEqual(train_count, 1)
        self.assertEqual(val_count, 0)


class TestCreateDatasets(unittest.TestCase):

    def setUp(self):
        self.documents = [
            {
                "file": "document_one.txt",
                "language": "english",
                "text": "First legal document.",
            },
            {
                "file": "document_two.txt",
                "language": "hindi",
                "text": "Second legal document.",
            },
        ]

        self.tokenizer = FakeTokenizer()

    @patch("model.training.dataset.load_tokenizer")
    @patch("model.training.dataset.load_approved_documents")
    def test_default_context_length(
        self,
        mock_load_documents,
        mock_load_tokenizer,
    ):
        mock_load_documents.return_value = self.documents
        mock_load_tokenizer.return_value = self.tokenizer

        training, validation = create_datasets()

        self.assertEqual(training.context_length, 256)
        self.assertEqual(validation.context_length, 256)

        mock_load_documents.assert_called_once()
        mock_load_tokenizer.assert_called_once()

    @patch("model.training.dataset.load_tokenizer")
    @patch("model.training.dataset.load_approved_documents")
    def test_smaller_context_length(
        self,
        mock_load_documents,
        mock_load_tokenizer,
    ):
        mock_load_documents.return_value = self.documents
        mock_load_tokenizer.return_value = self.tokenizer

        config = VyasConfig(context_length=256)

        training, validation = create_datasets(
            context_length=128,
            validation_ratio=0.5,
            model_config=config,
        )

        self.assertEqual(training.context_length, 128)
        self.assertEqual(validation.context_length, 128)

        self.assertGreater(len(training), 0)
        self.assertGreater(len(validation), 0)

    def test_invalid_context_lengths(self):

        invalid_lengths = [
            0,
            -1,
            4.5,
            True,
        ]

        for context_length in invalid_lengths:

            with self.subTest(
                context_length=context_length
            ):

                with patch(
                    "model.training.dataset.load_approved_documents"
                ) as mock_load:

                    with self.assertRaisesRegex(
                        ValueError,
                        "Context length must be a positive integer",
                    ):
                        create_datasets(
                            context_length=context_length
                        )

                    mock_load.assert_not_called()

    def test_context_length_exceeding_model_limit(self):

        config = VyasConfig(context_length=256)

        with patch(
            "model.training.dataset.load_approved_documents"
        ) as mock_load:

            with self.assertRaisesRegex(
                ValueError,
                "cannot exceed model context length",
            ):
                create_datasets(
                    context_length=512,
                    model_config=config,
                )

            mock_load.assert_not_called()

    @patch("model.training.dataset.load_tokenizer")
    @patch("model.training.dataset.load_approved_documents")
    def test_empty_training_sequences_are_rejected(
        self,
        mock_load_documents,
        mock_load_tokenizer,
    ):
        mock_load_documents.return_value = [
            {
                "file": "empty.txt",
                "language": "english",
                "text": "",
            }
        ]

        mock_load_tokenizer.return_value = self.tokenizer

        with self.assertRaisesRegex(
            ValueError,
            "Training dataset contains no usable sequences",
        ):
            create_datasets(validation_ratio=0)

    def test_invalid_validation_ratios(self):

        invalid_ratios = [
            -0.1,
            1.0,
            1.1,
            True,
            False,
            float("nan"),
            float("inf"),
            "0.1",
            None,
        ]

        for ratio in invalid_ratios:

            with self.subTest(ratio=ratio):

                with patch(
                    "model.training.dataset.load_approved_documents"
                ) as mock_load:

                    with self.assertRaisesRegex(
                        ValueError,
                        "Validation ratio must be a finite number",
                    ):
                        create_datasets(
                            validation_ratio=ratio
                        )

                    mock_load.assert_not_called()

    def test_invalid_seeds(self):

        invalid_seeds = [
            True,
            False,
            42.5,
            "42",
            None,
        ]

        for seed in invalid_seeds:

            with self.subTest(seed=seed):

                with patch(
                    "model.training.dataset.load_approved_documents"
                ) as mock_load:

                    with self.assertRaisesRegex(
                        ValueError,
                        "Seed must be an integer",
                    ):
                        create_datasets(seed=seed)

                    mock_load.assert_not_called()

    @patch("model.training.dataset.load_tokenizer")
    @patch("model.training.dataset.load_approved_documents")
    def test_zero_validation_ratio(
        self,
        mock_load_documents,
        mock_load_tokenizer,
    ):
        mock_load_documents.return_value = self.documents
        mock_load_tokenizer.return_value = self.tokenizer

        training, validation = create_datasets(
            validation_ratio=0
        )

        self.assertGreater(len(training), 0)
        self.assertEqual(len(validation), 0)

    @patch("model.training.dataset.load_tokenizer")
    @patch("model.training.dataset.load_approved_documents")
    def test_integer_seed_is_accepted(
        self,
        mock_load_documents,
        mock_load_tokenizer,
    ):
        mock_load_documents.return_value = self.documents
        mock_load_tokenizer.return_value = self.tokenizer

        training, validation = create_datasets(
            seed=42,
            validation_ratio=0.5,
        )

        self.assertGreater(len(training), 0)
        self.assertGreater(len(validation), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)