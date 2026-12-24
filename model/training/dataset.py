
import json
import math
import random

from model.architecture.config import VyasConfig
from pathlib import Path

import torch
from torch.utils.data import Dataset

from tokenizers import Tokenizer

from model.training.validate_dataset import (
    PROJECT_ROOT,
    REGISTRY_PATH,
    validate_record,
)


TOKENIZER_PATH = (
    PROJECT_ROOT
    / "model"
    / "tokenizer"
    / "vocab"
    / "vyas_bpe_tokenizer.json"
)

TOKENIZER_CONFIG_PATH = (
    PROJECT_ROOT
    / "model"
    / "tokenizer"
    / "vocab"
    / "tokenizer_config.json"
)

SUPPORTED_LANGUAGES = {
    "english",
    "hindi",
    "gujarati",
}


def validate_tokenizer_compatibility(
    tokenizer,
    model_config=None,
):
    config = model_config or VyasConfig()
    config.validate()

    actual_vocab_size = tokenizer.get_vocab_size()

    if actual_vocab_size != config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary size mismatch: "
            f"expected {config.vocab_size}, "
            f"got {actual_vocab_size}."
        )

    expected_tokens = {
        "[PAD]": config.pad_token_id,
        "[UNK]": config.unk_token_id,
        "[BOS]": config.bos_token_id,
        "[EOS]": config.eos_token_id,
    }

    for token, expected_id in expected_tokens.items():

        actual_id = tokenizer.token_to_id(token)

        if actual_id is None:
            raise ValueError(
                f"Required tokenizer token missing: {token}"
            )

        if actual_id != expected_id:
            raise ValueError(
                f"Token ID mismatch for {token}: "
                f"expected {expected_id}, got {actual_id}."
            )

    return tokenizer


def load_tokenizer(model_config=None):

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(
            "Vyas tokenizer not found. Train the tokenizer first."
        )

    if not TOKENIZER_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "Tokenizer configuration not found."
        )

    with open(
        TOKENIZER_CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        config = json.load(file)

    if config.get("pretrained_tokenizer") is not False:
        raise ValueError(
            "Expected an independently trained Vyas tokenizer."
        )

    languages = set(config.get("languages", []))

    if not SUPPORTED_LANGUAGES.issubset(languages):
        raise ValueError(
            "Tokenizer does not support all required languages."
        )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    return validate_tokenizer_compatibility(
        tokenizer,
        model_config,
    )


def load_approved_documents():

    if not REGISTRY_PATH.is_file():
        raise FileNotFoundError(
            "Dataset registry not found."
        )

    with open(
        REGISTRY_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        registry = json.load(file)

    if not isinstance(registry, dict):
        raise ValueError(
            "Dataset registry must be a JSON object."
        )

    records = registry.get("records", [])

    if not isinstance(records, list):
        raise ValueError(
            "Dataset records must be a list."
        )

    documents = []
    seen_files = set()

    for index, record in enumerate(records, start=1):

        errors = validate_record(record)

        if errors:
            raise ValueError(
                f"Dataset record {index} failed validation: "
                + "; ".join(errors)
            )

        language = record["language"]

        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language in record {index}."
            )

        file_path = (
            PROJECT_ROOT / record["file"]
        ).resolve()

        if file_path in seen_files:
            raise ValueError(
                f"Duplicate dataset file: {record['file']}"
            )

        seen_files.add(file_path)

        text = file_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not text:
            raise ValueError(
                f"Empty document: {record['file']}"
            )

        documents.append({
            "file": file_path,
            "language": language,
            "text": text,
            "sha256": record["sha256"].lower(),
            "case_id": (
                record.get("case_id", "").strip()
                or None
            ),
        })

    if not documents:
        raise ValueError(
            "No approved training documents are available."
        )

    return documents


class VyasTextDataset(Dataset):

    def __init__(
        self,
        documents,
        tokenizer,
        context_length=256,
        model_config=None,
    ):

        config = model_config or VyasConfig()
        config.validate()

        if (
            not isinstance(context_length, int)
            or isinstance(context_length, bool)
            or context_length <= 0
        ):
            raise ValueError(
                "Context length must be a positive integer."
            )

        if context_length > config.context_length:
            raise ValueError(
                f"Dataset context length ({context_length}) "
                f"cannot exceed model context length "
                f"({config.context_length})."
            )

        self.context_length = context_length

        self.pad_token_id = tokenizer.token_to_id("[PAD]")
        self.bos_token_id = tokenizer.token_to_id("[BOS]")
        self.eos_token_id = tokenizer.token_to_id("[EOS]")

        if None in (
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
        ):
            raise ValueError(
                "Tokenizer is missing required special tokens."
            )

        self.samples = []

        for document in documents:

            text = document.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            encoded = tokenizer.encode(text)

            token_ids = [
                self.bos_token_id,
                *encoded.ids,
                self.eos_token_id,
            ]

            for start in range(
                0,
                len(token_ids) - 1,
                context_length,
            ):

                chunk = token_ids[
                    start:start + context_length + 1
                ]

                if len(chunk) < 2:
                    continue

                input_ids = chunk[:-1]
                target_ids = chunk[1:]

                padding_length = (
                    context_length - len(input_ids)
                )

                input_ids += (
                    [self.pad_token_id] * padding_length
                )

                target_ids += (
                    [self.pad_token_id] * padding_length
                )

                self.samples.append({
                    "input_ids": torch.tensor(
                        input_ids,
                        dtype=torch.long,
                    ),
                    "target_ids": torch.tensor(
                        target_ids,
                        dtype=torch.long,
                    ),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        return (
            sample["input_ids"],
            sample["target_ids"],
        )


def group_documents(documents):
    """
    Group documents connected by case IDs or identical SHA-256 hashes.

    Connected components ensure that indirect relationships
    are also kept in the same split.
    """

    parent = list(range(len(documents)))

    def find(index):

        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]

        return index

    def union(first, second):

        root_first = find(first)
        root_second = find(second)

        if root_first != root_second:
            parent[root_second] = root_first

    seen_keys = {}

    for index, document in enumerate(documents):

        case_id = document.get("case_id")
        sha256 = document.get("sha256")

        if case_id is not None:

            if (
                not isinstance(case_id, str)
                or not case_id.strip()
            ):
                raise ValueError(
                    "Document case_id must be a non-empty string."
                )

            key = (
                "case_id",
                case_id.strip().casefold(),
            )

            if key in seen_keys:
                union(index, seen_keys[key])
            else:
                seen_keys[key] = index

        if sha256 is not None:

            if (
                not isinstance(sha256, str)
                or not sha256.strip()
            ):
                raise ValueError(
                    "Document SHA-256 must be a non-empty string."
                )

            key = (
                "sha256",
                sha256.strip().lower(),
            )

            if key in seen_keys:
                union(index, seen_keys[key])
            else:
                seen_keys[key] = index

    grouped = {}

    for index, document in enumerate(documents):

        root = find(index)

        if root not in grouped:
            grouped[root] = []

        grouped[root].append(document)

    return list(grouped.values())


def split_document_groups(
    documents,
    validation_ratio=0.1,
    seed=42,
):
    """
    Split complete document groups without identity leakage.
    """

    groups = group_documents(documents)

    shuffled_groups = groups.copy()

    random.Random(seed).shuffle(shuffled_groups)

    if validation_ratio == 0 or len(groups) < 2:

        training_groups = shuffled_groups
        validation_groups = []

    else:

        validation_count = max(
            1,
            int(len(groups) * validation_ratio),
        )

        validation_count = min(
            validation_count,
            len(groups) - 1,
        )

        validation_groups = shuffled_groups[
            :validation_count
        ]

        training_groups = shuffled_groups[
            validation_count:
        ]

    training_documents = [
        document
        for group in training_groups
        for document in group
    ]

    validation_documents = [
        document
        for group in validation_groups
        for document in group
    ]

    return (
        training_documents,
        validation_documents,
        len(training_groups),
        len(validation_groups),
    )


def create_datasets(
    context_length=None,
    validation_ratio=0.1,
    seed=42,
    model_config=None,
):

    config = model_config or VyasConfig()
    config.validate()

    if context_length is None:
        context_length = config.context_length

    if (
        not isinstance(context_length, int)
        or isinstance(context_length, bool)
        or context_length <= 0
    ):
        raise ValueError(
            "Context length must be a positive integer."
        )

    if context_length > config.context_length:
        raise ValueError(
            f"Dataset context length ({context_length}) "
            f"cannot exceed model context length "
            f"({config.context_length})."
        )

    if (
        not isinstance(validation_ratio, (int, float))
        or isinstance(validation_ratio, bool)
        or not math.isfinite(validation_ratio)
        or not 0.0 <= validation_ratio < 1.0
    ):
        raise ValueError(
            "Validation ratio must be a finite number "
            "between 0 (inclusive) and 1 (exclusive)."
        )

    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
    ):
        raise ValueError(
            "Seed must be an integer."
        )

    documents = load_approved_documents()
    tokenizer = load_tokenizer(config)

    (
        training_documents,
        validation_documents,
        training_group_count,
        validation_group_count,
    ) = split_document_groups(
        documents,
        validation_ratio=validation_ratio,
        seed=seed,
    )

    if not validation_documents:
        print(
            "WARNING: No separate validation set available."
        )

    training_dataset = VyasTextDataset(
        training_documents,
        tokenizer,
        context_length,
        config,
    )

    validation_dataset = VyasTextDataset(
        validation_documents,
        tokenizer,
        context_length,
        config,
    )

    if len(training_dataset) == 0:
        raise ValueError(
            "Training dataset contains no usable sequences."
        )

    print("VYAS AI DATASET")
    print("-" * 35)

    print("Documents:", len(documents))
    print("Training documents:", len(training_documents))
    print("Validation documents:", len(validation_documents))

    print("Training groups:", training_group_count)
    print("Validation groups:", validation_group_count)

    print("Training sequences:", len(training_dataset))
    print("Validation sequences:", len(validation_dataset))

    print("Context length:", context_length)
    print("Model context limit:", config.context_length)

    return training_dataset, validation_dataset


if __name__ == "__main__":

    training_dataset, validation_dataset = create_datasets()

    print("\nDataset preparation completed.")