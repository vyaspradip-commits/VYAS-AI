
from legal_research.sources import (
    get_all_sources,
    get_primary_sources,
    get_secondary_sources,
    get_judicial_coverage
)

print("\nVYAS AI — NATIONAL SOURCE REGISTRY")

print("\nREGISTERED SOURCES:")
for source_id, source in get_all_sources().items():
    print(source_id, "-", source["name"])

print("\nPRIMARY SOURCES:")
for source in get_primary_sources().values():
    print(source["name"])

print("\nSECONDARY SOURCES:")
for source in get_secondary_sources().values():
    print(source["name"])

print("\nTARGET JUDICIAL COVERAGE:")
for court_id, court in get_judicial_coverage().items():
    print(court["name"], "-", court["status"])