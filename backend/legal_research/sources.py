
"""
VYAS AI — National Legal Research Source Registry

Central registry for Indian legal information sources.

Primary legal materials are prioritized.
Secondary sources are used as research aids.

Registration does not mean that documents have been
collected, verified, or indexed.
"""

SOURCE_REGISTRY = {

    # -----------------------------------------
    # CENTRAL LEGISLATION
    # -----------------------------------------

    "india_code": {
        "name": "India Code",
        "url": "https://www.indiacode.nic.in/",
        "jurisdiction": "India",
        "category": "legislation",
        "authority": "primary",
        "source_type": "official_legislation_portal",
        "coverage": ["central_legislation", "state_legislation"],
        "description": "Central and State legislation."
    },

    # -----------------------------------------
    # SUPREME COURT
    # -----------------------------------------

    "supreme_court": {
        "name": "Supreme Court of India",
        "url": "https://www.sci.gov.in/",
        "jurisdiction": "India",
        "category": "judgments",
        "authority": "primary",
        "source_type": "official_court_website",
        "coverage": ["supreme_court_judgments", "orders"],
        "description": "Official Supreme Court information and published court materials."
    },

    "supreme_court_reports": {
        "name": "Supreme Court Reports (SCR)",
        "url": "https://scr.sci.gov.in/scrsearch/",
        "jurisdiction": "India",
        "category": "judgments",
        "authority": "primary",
        "source_type": "official_supreme_court_reporter",
        "coverage": [
            "reported_supreme_court_judgments",
            "supreme_court_reports",
            "neutral_citations",
            "case_summaries"
        ],
        "description": (
            "Official Supreme Court Reports portal. "
            "Judgment availability and metadata must be "
            "verified against each individual record."
        )
    },

    # -----------------------------------------
    # HIGH COURTS
    # -----------------------------------------

    "gujarat_high_court": {
        "name": "Gujarat High Court",
        "url": "https://gujarathighcourt.nic.in/",
        "jurisdiction": "Gujarat, India",
        "category": "judgments",
        "authority": "primary",
        "source_type": "official_court_website",
        "coverage": ["high_court_judgments", "orders"],
        "description": "Official Gujarat High Court information and published court materials."
    },

    # -----------------------------------------
    # NATIONAL JUDGMENT SEARCH
    # -----------------------------------------

    "ecourts": {
        "name": "eCourts Judgments",
        "url": "https://judgments.ecourts.gov.in/",
        "jurisdiction": "India",
        "category": "judgments",
        "authority": "primary",
        "source_type": "official_judgment_search_portal",
        "coverage": [
            "participating_courts",
            "available_judgments"
        ],
        "description": (
            "Official judgment search portal. "
            "Actual court coverage and document availability "
            "must be checked for each search."
        )
    },

    # -----------------------------------------
    # OFFICIAL GAZETTE
    # -----------------------------------------

    "egazette": {
        "name": "eGazette of India",
        "url": "https://egazette.gov.in/",
        "jurisdiction": "India",
        "category": "notifications",
        "authority": "primary",
        "source_type": "official_gazette",
        "coverage": ["central_notifications", "official_publications"],
        "description": "Official Gazette of India publications."
    },

    # -----------------------------------------
    # SECONDARY LEGAL RESEARCH SOURCES
    # -----------------------------------------

    "lawidea": {
        "name": "LawIdea",
        "url": "https://lawidea.in/english/",
        "jurisdiction": "India",
        "category": "legal_research",
        "authority": "secondary",
        "source_type": "legal_research_service",
        "coverage": ["legal_information", "research_material"],
        "description": "Legal information and research resources."
    },

    "indian_kanoon": {
        "name": "Indian Kanoon",
        "url": "https://indiankanoon.org/",
        "jurisdiction": "India",
        "category": "legal_research",
        "authority": "secondary",
        "source_type": "legal_search_service",
        "coverage": ["case_law_search", "legislation_search"],
        "description": "Searchable Indian case law and legislation."
    }
}


# -----------------------------------------
# TARGET JUDICIAL SYSTEM COVERAGE
# -----------------------------------------

JUDICIAL_COVERAGE = {
    "supreme_court": {
        "name": "Supreme Court of India",
        "status": "planned"
    },

    "high_courts": {
        "name": "All High Courts of India",
        "target_count": 25,
        "status": "planned"
    },

    "district_courts": {
        "name": "District Courts",
        "status": "planned"
    },

    "subordinate_courts": {
        "name": "Subordinate Courts",
        "status": "planned"
    },

    "tribunals": {
        "name": "Tribunals and Specialised Forums",
        "status": "planned"
    }
}


# -----------------------------------------
# REGISTRY FUNCTIONS
# -----------------------------------------

def get_all_sources():
    """Return all registered sources."""
    return SOURCE_REGISTRY


def get_source(source_id):
    """Find a source using its unique ID."""
    return SOURCE_REGISTRY.get(source_id)


def get_source_by_category(category):
    """Return sources belonging to a category."""
    return {
        source_id: source
        for source_id, source in SOURCE_REGISTRY.items()
        if source["category"] == category
    }


def get_sources_by_authority(authority):
    """Return sources by authority classification."""
    return {
        source_id: source
        for source_id, source in SOURCE_REGISTRY.items()
        if source["authority"] == authority
    }


def get_primary_sources():
    """Return registered primary legal sources."""
    return get_sources_by_authority("primary")


def get_secondary_sources():
    """Return registered secondary research sources."""
    return get_sources_by_authority("secondary")


def get_judicial_coverage():
    """Return the planned judicial system coverage."""
    return JUDICIAL_COVERAGE