
import json
import sys
from pathlib import Path

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.training.validate_dataset import (
    REGISTRY_PATH,
    validate_record,
)


CORPUS_DIR = (
    PROJECT_ROOT
    / "legal_data"
    / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "model"
    / "tokenizer"
    / "vocab"
)

LANGUAGES = ["english", "hindi", "gujarati"]

VOCAB_SIZE = 8000

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
    "[SEP]",
    "[MASK]",
]


def collect_corpus_files():

    if not REGISTRY_PATH.is_file():
        raise SystemExit("Dataset registry not found.")

    with open(
        REGISTRY_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        registry = json.load(file)

    records = registry.get("records", [])

    if not isinstance(records, list) or not records:
        raise SystemExit(
            "Training stopped: no approved dataset records found."
        )

    approved_files = []
    rejected_records = []
    seen_files = set()
    for index, record in enumerate(records, start=1):

        if not isinstance(record, dict):
            rejected_records.append(
                f"Record {index}: Invalid record format."
            )
            continue

        errors = validate_record(record, seen_files)

        if errors:
            rejected_records.extend(
                f"Record {index}: {error}"
                for error in errors
            )
            continue

        language = record["language"]
        file_path = (
            PROJECT_ROOT / record["processed_file"]
        ).resolve()

        try:
            file_path.relative_to(CORPUS_DIR.resolve())
        except ValueError:
            rejected_records.append(
                f"Record {index}: File is outside tokenizer corpus."
            )
            continue

        if file_path.suffix.lower() != ".txt":
            rejected_records.append(
                f"Record {index}: Only .txt files are accepted."
            )
            continue

        if file_path.parent.name != language:
            rejected_records.append(
                f"Record {index}: File language folder mismatch."
            )
            continue

        if language not in LANGUAGES:
            rejected_records.append(
                f"Record {index}: Unsupported language."
            )
            continue

        approved_files.append(file_path)

    if rejected_records:
        print("Dataset validation failed:")

        for error in rejected_records:
            print("-", error)

        raise SystemExit(
            "Training stopped because dataset records failed validation."
        )

    if not approved_files:
        raise SystemExit(
            "Training stopped: no usable approved corpus files."
        )

    return sorted(set(approved_files))


def main():

    corpus_files = collect_corpus_files()

    print("Approved corpus files:", len(corpus_files))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer = Tokenizer(
        models.BPE(
            unk_token="[UNK]"
        )
    )

    tokenizer.pre_tokenizer = (
        pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )
    )

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train(
        files=[
            str(path)
            for path in corpus_files
        ],
        trainer=trainer,
    )

    tokenizer_path = (
        OUTPUT_DIR / "vyas_bpe_tokenizer.json"
    )

    tokenizer.save(str(tokenizer_path))

    metadata = {
        "tokenizer_name": "VyasBPE",
        "version": "0.1.0",
        "algorithm": "Byte-Level BPE",
        "vocabulary_target": VOCAB_SIZE,
        "actual_vocabulary_size": tokenizer.get_vocab_size(),
        "languages": LANGUAGES,
        "special_tokens": SPECIAL_TOKENS,
        "training_files": [
            str(path.relative_to(PROJECT_ROOT))
            for path in corpus_files
        ],
        "pretrained_tokenizer": False,
    }

    metadata_path = (
        OUTPUT_DIR / "tokenizer_config.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nTokenizer training completed.")
    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("Saved:", tokenizer_path)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()