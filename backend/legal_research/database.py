import sqlite3
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATA_DIR / "legal_research.db"

def get_connection():
    """Create a database connection."""
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_database():
    """Create or safely update the legal documents table."""
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS legal_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                document_type TEXT NOT NULL,
                court TEXT,
                case_citation TEXT,
                case_number TEXT,
                judges TEXT,
                judgment_date TEXT,
                publication_date TEXT,
                jurisdiction TEXT,
                source_name TEXT NOT NULL,
                source_url TEXT NOT NULL,
                full_text TEXT,
                last_verified TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                content_hash TEXT
            )
        """)

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(legal_documents)"
            ).fetchall()
        }

        if "content_hash" not in columns:
            connection.execute("""
                ALTER TABLE legal_documents
                ADD COLUMN content_hash TEXT
            """)
        if "case_number" not in columns:
            connection.execute("""
                ALTER TABLE legal_documents
                ADD COLUMN case_number TEXT
            """)

        if "judges" not in columns:
            connection.execute("""
                ALTER TABLE legal_documents
                ADD COLUMN judges TEXT
            """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_legal_documents_content_hash
            ON legal_documents(content_hash)
        """)

        connection.commit()

    print("VYAS AI legal database initialized successfully.")


def generate_content_hash(full_text):
    """Generate a SHA-256 fingerprint for document text."""
    normalized_text = " ".join((full_text or "").split())
    return hashlib.sha256(
        normalized_text.encode("utf-8")
    ).hexdigest()


def backfill_document_hashes():
    """Generate fingerprints for existing documents."""

    updated_count = 0

    with get_connection() as connection:
        documents = connection.execute("""
            SELECT id, full_text
            FROM legal_documents
            WHERE content_hash IS NULL
              AND full_text IS NOT NULL
              AND TRIM(full_text) != ''
        """).fetchall()

        for document in documents:
            content_hash = generate_content_hash(
                document["full_text"]
            )

            connection.execute("""
                UPDATE legal_documents
                SET content_hash = ?
                WHERE id = ?
            """, (content_hash, document["id"]))

            updated_count += 1

        connection.commit()

    return updated_count


def add_document(
    title,
    document_type,
    source_name,
    source_url,
    court=None,
    case_citation=None,
    judgment_date=None,
    publication_date=None,
    jurisdiction=None,
    case_number=None,
    judges=None,
    full_text=None
):
    """Save a document while preventing identical text duplicates."""

    content_hash = generate_content_hash(full_text)

    with get_connection() as connection:

        existing = connection.execute("""
            SELECT id
            FROM legal_documents
            WHERE content_hash = ?
            LIMIT 1
        """, (content_hash,)).fetchone()

        if existing:
            return {
                "status": "duplicate",
                "document_id": existing["id"]
            }

        cursor = connection.execute("""
            INSERT INTO legal_documents (
                title,
                document_type,
                court,
                case_citation,
                judgment_date,
                publication_date,
                jurisdiction,
                case_number,
                judges,
                source_name,
                source_url,
                full_text,
                content_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            title,
            document_type,
            court,
            case_citation,
            judgment_date,
            publication_date,
            jurisdiction,
            case_number,
            judges,
            source_name,
            source_url,
            full_text,
            content_hash
        ))

        connection.commit()

        return {
            "status": "saved",
            "document_id": cursor.lastrowid
        }


def get_all_documents():
    """Return all stored legal documents."""
    with get_connection() as connection:
        return connection.execute("""
            SELECT * FROM legal_documents
            ORDER BY id DESC
        """).fetchall()

def initialize_paragraph_table():
    """Create a separate table for judgment paragraphs."""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS legal_paragraphs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                paragraph_index INTEGER NOT NULL,
                paragraph_number TEXT,
                page_number INTEGER,
                paragraph_text TEXT NOT NULL,
                content_hash TEXT,
                UNIQUE(document_id, paragraph_index),
                FOREIGN KEY(document_id)
                    REFERENCES legal_documents(id)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_legal_paragraphs_document
            ON legal_paragraphs(document_id)
        """)

        connection.commit()

    print("VYAS AI paragraph table initialized successfully.")

def save_judgment_paragraphs(document_id, paragraphs):
    """Save extracted judgment paragraphs into SQLite."""

    with get_connection() as connection:

        for paragraph in paragraphs:

            connection.execute("""
                INSERT INTO legal_paragraphs (
                    document_id,
                    paragraph_index,
                    paragraph_number,
                    page_number,
                    paragraph_text,
                    content_hash
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id, paragraph_index)
                DO UPDATE SET
                    paragraph_number = excluded.paragraph_number,
                    page_number = excluded.page_number,
                    paragraph_text = excluded.paragraph_text,
                    content_hash = excluded.content_hash
            """, (
                document_id,
                paragraph["paragraph_index"],
                paragraph["paragraph_number"],
                paragraph["page_number"],
                paragraph["paragraph_text"],
                generate_content_hash(paragraph["paragraph_text"])
            ))

        connection.commit()

    return len(paragraphs)