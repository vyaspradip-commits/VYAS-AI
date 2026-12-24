
"""
VYAS AI — National Court Directory

Initial directory of India's Supreme Court and High Courts.
District and subordinate court discovery uses the official
eCourts portal.

A listed court is not proof that its judgments have been collected.
"""

COURT_DIRECTORY = {
    "supreme_court": {
        "name": "Supreme Court of India",
        "level": "apex",
        "jurisdiction": "India",
        "official_url": "https://www.sci.gov.in/",
        "status": "registered"
    }
}


HIGH_COURTS = [
    ("allahabad", "Allahabad High Court", "Uttar Pradesh",
     "https://www.allahabadhighcourt.in/"),

    ("andhra_pradesh", "High Court of Andhra Pradesh", "Andhra Pradesh",
     "https://aphc.gov.in/"),

    ("bombay", "Bombay High Court",
     "Maharashtra, Goa, Dadra and Nagar Haveli and Daman and Diu",
     "https://bombayhighcourt.gov.in/"),

    ("calcutta", "Calcutta High Court",
     "West Bengal and Andaman and Nicobar Islands",
     "https://www.calcuttahighcourt.gov.in/"),

    ("chhattisgarh", "Chhattisgarh High Court", "Chhattisgarh",
     "https://highcourt.cg.gov.in/"),

    ("delhi", "Delhi High Court", "Delhi",
     "https://delhihighcourt.nic.in/"),

    ("gauhati", "Gauhati High Court",
     "Assam, Nagaland, Mizoram and Arunachal Pradesh",
     "https://ghconline.gov.in/"),

    ("gujarat", "Gujarat High Court", "Gujarat",
     "https://gujarathighcourt.nic.in/"),

    ("himachal_pradesh", "Himachal Pradesh High Court",
     "Himachal Pradesh",
     "https://www.hphighcourt.nic.in/"),

    ("jammu_kashmir_ladakh",
     "High Court of Jammu and Kashmir and Ladakh",
     "Jammu and Kashmir and Ladakh",
     "https://jkhighcourt.nic.in/"),

    ("jharkhand", "Jharkhand High Court", "Jharkhand",
     "https://www.jharkhandhighcourt.nic.in/"),

    ("karnataka", "Karnataka High Court", "Karnataka",
     "https://judiciary.karnataka.gov.in/"),

    ("kerala", "Kerala High Court", "Kerala and Lakshadweep",
     "https://highcourt.kerala.gov.in/"),

    ("madhya_pradesh", "Madhya Pradesh High Court",
     "Madhya Pradesh",
     "https://mphc.gov.in/"),

    ("madras", "Madras High Court", "Tamil Nadu and Puducherry",
     "https://www.hcmadras.tn.gov.in/"),

    ("manipur", "Manipur High Court", "Manipur",
     "https://hcmimphal.nic.in/"),

    ("meghalaya", "Meghalaya High Court", "Meghalaya",
     "https://meghalayahighcourt.nic.in/"),

    ("orissa", "Orissa High Court", "Odisha",
     "https://www.orissahighcourt.nic.in/"),

    ("patna", "Patna High Court", "Bihar",
     "https://patnahighcourt.gov.in/"),

    ("punjab_haryana", "Punjab and Haryana High Court",
     "Punjab, Haryana and Chandigarh",
     "https://highcourtchd.gov.in/"),

    ("rajasthan", "Rajasthan High Court", "Rajasthan",
     "https://hcraj.nic.in/"),

    ("sikkim", "Sikkim High Court", "Sikkim",
     "https://hcs.gov.in/"),

    ("telangana", "Telangana High Court", "Telangana",
     "https://tshc.gov.in/"),

    ("tripura", "Tripura High Court", "Tripura",
     "https://thc.nic.in/"),

    ("uttarakhand", "Uttarakhand High Court", "Uttarakhand",
     "https://highcourtofuttarakhand.gov.in/")
]



for court_id, name, jurisdiction, official_url in HIGH_COURTS:
    COURT_DIRECTORY[court_id] = {
        "name": name,
        "level": "high_court",
        "jurisdiction": jurisdiction,
        "official_url": official_url,
        "official_url_source": "Allahabad High Court official links page",
        "status": "listed_in_official_court_directory"
    }


DISTRICT_COURT_DIRECTORY = {
    "name": "District and Subordinate Courts of India",
    "level": "district_and_subordinate",
    "jurisdiction": "India",
    "official_directory_url": "https://ecourts.gov.in/",
    "judgment_search_url": "https://judgments.ecourts.gov.in/",
    "status": "official_directory_registered"
}


def get_all_courts():
    """Return the Supreme Court and all registered High Courts."""
    return COURT_DIRECTORY


def get_court(court_id):
    """Find a court using its unique ID."""
    return COURT_DIRECTORY.get(court_id)


def get_high_courts():
    high_courts = {}
    for court_id, court in COURT_DIRECTORY.items():
        if court.get("level") == "high_court":
            high_courts[court_id] = court
    return high_courts

def get_district_court_directory():
    """Return the official district-court directory information."""
    return DISTRICT_COURT_DIRECTORY