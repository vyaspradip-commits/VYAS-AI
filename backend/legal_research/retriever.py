
from legal_research.database import get_connection


def search_documents(query):
    """Search legal documents across metadata and full text."""

    if not query or not query.strip():
        return []

    search_term = f"%{query.strip()}%"

    with get_connection() as connection:

        results = connection.execute("""
            SELECT
                id,
                title,
                document_type,
                court,
                case_citation,
                judgment_date,
                jurisdiction,
                case_number,
                judges,
                source_name,
                source_url,
                full_text,

                CASE
                    WHEN title LIKE ? THEN 1
                    WHEN case_citation LIKE ? THEN 2
                    WHEN case_number LIKE ? THEN 3
                    WHEN court LIKE ? THEN 4
                    WHEN judges LIKE ? THEN 5
                    ELSE 6
                END AS relevance

            FROM legal_documents

            WHERE
                title LIKE ?
                OR full_text LIKE ?
                OR court LIKE ?
                OR case_citation LIKE ?
                OR case_number LIKE ?
                OR judges LIKE ?
                OR judgment_date LIKE ?
                OR jurisdiction LIKE ?

            ORDER BY relevance ASC, id DESC

        """, (
            search_term,
            search_term,
            search_term,
            search_term,
            search_term,

            search_term,
            search_term,
            search_term,
            search_term,
            search_term,
            search_term,
            search_term,
            search_term
        )).fetchall()

    return results


def get_document_by_id(document_id):
    """Retrieve one complete document using its ID."""

    with get_connection() as connection:

        result = connection.execute("""
            SELECT *
            FROM legal_documents
            WHERE id = ?
        """, (document_id,)).fetchone()

    return result