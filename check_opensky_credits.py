"""Print the remaining OpenSky aircraft snapshot credits after a one-credit query."""

import json
from pathlib import Path

import requests


def main():
    credentials_path = Path(__file__).with_name("credentials.json")
    try:
        keys = json.loads(credentials_path.read_text())
        client_id = keys.get("clientId") or keys["client_id"]
        client_secret = keys.get("clientSecret") or keys["client_secret"]
    except (OSError, ValueError, KeyError, AttributeError):
        raise SystemExit(
            "Could not read the OpenSky client ID and secret from credentials.json."
        ) from None

    try:
        auth = requests.post(
            "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token",
            data={
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
            },
            timeout=15,
            allow_redirects=False,
        )
        if auth.status_code != 200:
            raise SystemExit(f"OpenSky sign-in failed (HTTP {auth.status_code}).") from None
        token = auth.json()["access_token"]
        result = requests.get(
            "https://opensky-network.org/api/states/all",
            headers={"Authorization": f"Bearer {token}"},
            params={"lamin": 48.8, "lamax": 49.1, "lomin": 2.2, "lomax": 2.8},
            timeout=15,
            allow_redirects=False,
        )
    except (requests.RequestException, ValueError, KeyError):
        raise SystemExit("Could not complete the credit check with OpenSky.") from None

    if result.status_code == 429:
        print("OpenSky reports that your snapshot quota is exhausted right now.")
    elif result.status_code != 200:
        raise SystemExit(
            f"OpenSky rejected the credit check (HTTP {result.status_code})."
        ) from None
    elif remaining := result.headers.get("X-Rate-Limit-Remaining"):
        print(f"Credits left: {remaining}")
    else:
        print("OpenSky did not report a credit balance.")


if __name__ == "__main__":
    main()
