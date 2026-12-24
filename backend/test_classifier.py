
from legal_research.classifier import classify_document

sample_text = """
IN THE SUPREME COURT OF INDIA

CIVIL APPEAL

The petitioner submits this appeal
against the judgment of the High Court.
"""

result = classify_document(sample_text)

print("\nVYAS AI — DOCUMENT CLASSIFIER")

print("Document Type:", result["document_type"])
print("Confidence:", result["confidence"], "%")
print("Status:", result["status"])