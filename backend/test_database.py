from legal_research.database import(
    initialize_database,
    add_document,
    get_all_documents
)

initialize_database()

add_document(
    title="Sample Legal Document",
    document_type="test",
    source_name="VYAS AI",
    source_url="https://example.com",
    jurisdoction="India",
    full_text="This is a test document."
)

print("\nDATABASE DOCUMENTS:")

for document in get_all_documents():
    print(dict(document))