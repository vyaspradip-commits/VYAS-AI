from legal_research.processor import process_legal_document
def main():
    file_path = input("Enter PDF file path: ")
    result = process_legal_document(file_path)
    print("\nVYAS AI - DOCUMENT PROCESSOR")
    print("File:", result["file_name"])
    print("Status:", result["status"])
    print("Characters:", result["character_count"])
    print("\nEXTRACTED TEXT:")
    print(result["full_text"][:2000])
if __name__ == "__main__":
    main()