from legal_research.retriever import (
    search_documents,
    get_document_by_id
)
def main():
    query = input("Search legal documents: ")
    results = search_documents(query)
    print("\nVYAS AI - LEGAL SEARCH")
    if not results:
        print("No documents found.")
    else:
        print("Documents found:", len(results))
        for document in results:
            print("\nID:", document["id"])
            print("Title:", document["title"])
            print("Source:", document["source_name"])
            print("Jurisdiction:", document["jurisdiction"])
            print("\nText preview:")
            print((document["full_text"] or "")[:300])
    document_id = input("\nEnter document ID to view full text (or press Enter to skip): ")
    if document_id.strip():
        document = get_document_by_id(int(document_id))
        if document:
            print("\nFULL DOCUMENT:")
            print(document["full_text"])
        else:
            print("Document not found.")
if __name__ == "__main__":
    main()