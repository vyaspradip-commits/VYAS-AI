import sys
import sqlite3

sys.path.insert(0, "backend")

from legal_research.processor import process_legal_document
from legal_research.database import (
    DATABASE_PATH,
    generate_content_hash
)

pdf_path = (
    r"C:\Users\Pradip\Downloads"
    r"\c90fc30cc89d07b3562171d37d936f0647bb50b701511bba1f395e88ed6ce7211796732668.pdf"
)

document_id = 6

# Extract metadata from the PDF.
result = process_legal_document(pdf_path)

if result["status"] != "processed":
    raise RuntimeError("PDF text extraction failed.")

metadata = result["metadata"]
content_hash = generate_content_hash(result["full_text"])

# Verify the document fingerprint before updating.
connection = sqlite3.connect(DATABASE_PATH)

try:
    row = connection.execute(
        "SELECT content_hash FROM legal_documents WHERE id = ?",
        (document_id,)
    ).fetchone()

    if not row:
        raise RuntimeError("Document ID not found.")

    if row[0] != content_hash:
        raise RuntimeError(
            "Fingerprint mismatch. Database record was not changed."
        )

    connection.execute("""
        UPDATE legal_documents
        SET title = ?,
            court = ?,
            case_citation = ?,
            judgment_date = ?,
            case_number = ?,
            judges = ?,
            jurisdiction = ?
        WHERE id = ?
    """, (
        metadata["title"],
        metadata["court"],
        metadata["case_citation"],
        metadata["judgment_date"],
        metadata["case_number"],
        metadata["judges"],
        metadata["jurisdiction"],
        document_id
    ))

    connection.commit()

    print("METADATA UPDATED SUCCESSFULLY")
    print("DOCUMENT ID:", document_id)

    for key, value in metadata.items():
        print(f"{key}: {value}")

finally:
    connection.close()
