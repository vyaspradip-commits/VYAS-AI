from pathlib import Path


SOURCE = Path(
    "legal_data/processed/english/"
    "constitution_of_india_unsorted_clean.txt"
)

OUTPUT = Path(
    "legal_data/processed/english/"
    "constitution_of_india_unsorted_clean_symbols.txt"
)

SYMBOL_MAP = {
    "\uf02a": "*",
}


def correct_symbols(text: str) -> tuple[str, dict[str, int]]:
    counts = {}

    for source_symbol, replacement in SYMBOL_MAP.items():
        count = text.count(source_symbol)
        counts[source_symbol] = count
        text = text.replace(source_symbol, replacement)

    return text, counts


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source file not found: {SOURCE}")

    original = SOURCE.read_text(encoding="utf-8")
    corrected, counts = correct_symbols(original)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(corrected, encoding="utf-8")

    print("Symbol correction completed.")
    print("Source:", SOURCE)
    print("Output:", OUTPUT)
    print("Original characters:", len(original))
    print("Corrected characters:", len(corrected))

    for symbol, count in counts.items():
        print(f"Replaced {symbol.encode('unicode_escape').decode()}: {count}")

    print("Remaining private-use glyph:", corrected.count("\uf02a"))


if __name__ == "__main__":
    main()
