import legal_research.database as database
def test_add_document_and_retrieve(tmp_path, monkeypatch):
    test_db =tmp_path / "test_legal_research.db"
    monkeypatch.setattr(database, "DATABASE_PATH", test_db)
    database.initialize_database()
    result=database.add_document(
        title="Sample Legal Document",
        document_type="test",
        source_name="VYAS AI",
        source_url="https://example.com",
        jurisdiction="India",
        full_text="This is a test document."
    )
    assert result["status"] == "saved"
    documents = database.get_all_documents()
    assert len(documents) == 1
    assert documents[0]["title"] == "Sample Legal Document"
    assert documents[0]["jurisdiction"] == "India"

def test_duplicate_document_is_not_saved(tmp_path, monkeypatch):
    test_db = tmp_path / "test_legal_research.db"
    monkeypatch.setattr(database, "DATABASE_PATH", test_db)
    database.initialize_database()
    first = database.add_document(
        title="First Document",
        document_type="test",
        source_name="VYAS AI",
        source_url="https://example.com/first",
        jurisdiction="India",
        full_text="Identical legal document content."
    )
    second = database.add_document(
        title="Second Document",
        document_type="test",
        source_name="VYAS AI",
        source_url="https://example.com/second",
        jurisdiction="India",
        full_text="Identical legal document content."
    )
    assert first["status"]=="saved"
    assert second["status"]=="duplicate"
    assert len(database.get_all_documents()) == 1