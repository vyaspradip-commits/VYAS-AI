
from legal_research.court_directory import (
    get_all_courts,
    get_high_courts,
    get_district_court_directory
)

all_courts = get_all_courts()
high_courts = get_high_courts()

print("\nVYAS AI - NATIONAL COURT DIRECTORY")

print("\nTOTAL REGISTERED COURTS:", len(all_courts))
print("HIGH COURTS:", len(high_courts))
print("SUPREME COURTS:", sum(
    1 for court in all_courts.values()
    if court.get("level") == "apex"
))

print("\nHIGH COURT LIST:")

for court_id, court in high_courts.items():
    print(
        court_id,
        "-",
        court["name"],
        "|",
        court["jurisdiction"]
    )

print("\nDISTRICT COURT DIRECTORY:")
print(get_district_court_directory())

print("\nINDEPENDENT HIGH COURT COUNT:")
print(sum(
    1 for court in all_courts.values()
    if court.get("level") == "high_court"
))

print("\nHIGH COURT WEBSITE URL CHECK:")

registered_urls = 0

for court_id, court in get_high_courts().items():
    url = court.get("official_url")
    if url:
        registered_urls += 1
        print("[URL REGISTERED]", court["name"], "=>", url)
    else:
        print("[MISSING URL]", court["name"])

print("\nTOTAL HIGH COURT URLs:", registered_urls)
print("MISSING HIGH COURT URLS:", 25 - registered_urls)