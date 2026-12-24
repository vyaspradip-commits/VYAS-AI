from legal_research.processor import process_and_save_legal_document
from legal_research.database import get_all_documents

def main():
    file_path = input("Enter PDF file path: ")
    try:
        result = process_and_save_legal_document(file_path)
        print("\nVYAS AI - DOCUMENT STORAGE TEST")
        print("File:", result["file_name"])
        print("Processing:", result["status"])
        if "classification" in result:
            print("Classification:", result["classification"])
        database_status = result.get("database_status", "Not saved")
        print("Database:", database_status)
        if database_status == "saved":
            print("Document ID:", result["document_id"])
            print("New document saved successfully.")
        elif database_status == "duplicate":
            print("Existing Document ID:", result["document_id"])
            print("Duplicate detected. Document was not saved again.")
        print("\nSAVED DOCUMENTS:")
        for document in get_all_documents():
            print("ID:", document["id"])
            print("Title:", document["title"])
            print("Source:", document["source_name"])
            print("-------------------------")
    except Exception as error:
        print("\nERROR:", error)
if __name__ == "__main__":
    main()