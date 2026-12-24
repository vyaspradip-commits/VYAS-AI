import urllib.request
import urllib.error
import ssl
import certifi

from legal_research.court_directory import get_high_courts

SSL_CONTEXT = ssl.create_default_context(
    cafile=certifi.where()
)

def check_website(url):
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(
            request,
            timeout=30,
            context=SSL_CONTEXT
        ) as response:
            return response.status, response.geturl()

    except urllib.error.HTTPError as error:
        # The server responded, but returned an HTTP error.
        return error.code, url

    except Exception as error:
        return None, str(error)


def main():
    courts = get_high_courts()

    print("\nVYAS AI - HIGH COURT WEBSITE CONNECTIVITY TEST")
    print("=" * 60)

    reachable = 0
    failed = 0

    for court_id, court in courts.items():
        url = court.get("official_url")

        if not url:
            print("[MISSING URL]", court["name"])
            failed += 1
            continue

        status, result = check_website(url)

        if status is not None and 200 <= status < 400:
            reachable += 1
            print(
                "[REACHABLE]",
                court["name"],
                "| HTTP:",
                status
            )
        elif status is not None:
            failed += 1
            print(
                "[HTTP RESPONSE]",
                court["name"],
                "| HTTP:",
                status
            )
        else:
            failed += 1
            print(
                "[CONNECTION FAILED]",
                court["name"],
                "|",
                result
            )

    print("\n" + "=" * 60)
    print("TOTAL HIGH COURTS:", len(courts))
    print("REACHABLE WEBSITES:", reachable)
    print("UNCONFIRMED / FAILED:", failed)


if __name__ == "__main__":
    main()