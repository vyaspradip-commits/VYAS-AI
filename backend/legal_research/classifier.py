import re
DOCUMENT_TYPES = {
    "judgment": [
        "judgment",
        "judgement",
        "high court",
        "supreme court",
        "court of",
        "case citation",
        "appeal",
        "petitioner",
        "respondent"
    ],
    "bare_act": [
        "act no.",
        "section",
        "sub-section",
        "chapter",
        "enacted by parliament",
        "assent of the president",
        "the gazette of india"
    ],
    "legal_notice": [
        "legal notice",
        "notice is hereby given",
        "hereby called upon",
        "under instructions from my client"
    ],
    "petition": [
        "writ petition",
        "civil application",
        "criminal application",
        "prayer clause",
        "petition under article"
    ],
    "contract": [
        "agreement",
        "contract",
        "terms and conditions",
        "party of the first part",
        "party of the second part",
        "whereas"
    ],
    "affidevit": [
        "affidevit",
        "solemnly affirmed",
        "verification",
        "deponent"
    ]
}

def classify_document(text):
    """Identify a possible document type using keyword matchiing."""
    if not text or not text.strip():
        return {
            "document_type": "unknown",
            "confidence": 0,
            "status": "insufficient_text"
        }
    normalized_text = re.sub(
        r"\s+",
        " ",
        text.lower()
    )
    scores = {}
    for document_type, keywords in DOCUMENT_TYPES.items():
        score = sum(
            1 for keyword in keywords
            if keyword in normalized_text
        )
        scores[document_type] = score
    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]
    if best_score == 0:
        return {
            "document_type": "general_document",
            "confidence": 0,
            "status": "unclassified"
        }
    confidence = min(
        round(best_score / len(DOCUMENT_TYPES[best_type]) * 100),100
    )
    return {
        "document_type": best_type,
        "confidence": confidence,
        "status": "classified",
        "keyword_matches": best_score
    }