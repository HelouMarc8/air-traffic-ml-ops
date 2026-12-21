"""Collect OpenSky aircraft snapshots for the project's France bounding box."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parent
AUTH_ENDPOINT = (
    "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
)
STATES_URL = "https://opensky-network.org/api/states/all"
BOUNDS = {"lamin": 41.3, "lomin": -5.2, "lamax": 51.1, "lomax": 9.6}
INTERVAL_SECONDS = 150


def credentials():
    try:
        keys = json.loads((PROJECT / "credentials.json").read_text())
        return keys.get("clientId") or keys["client_id"], keys.get("clientSecret") or keys[
            "client_secret"
        ]
    except (OSError, ValueError, KeyError, AttributeError):
        raise SystemExit(
            "Could not read the OpenSky client ID and secret from credentials.json."
        ) from None


def sign_in(session, client_id, client_secret):
    response = session.post(
        AUTH_ENDPOINT,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        timeout=15,
        allow_redirects=False,
    )
    if response.status_code in {400, 401, 403}:
        raise SystemExit(f"OpenSky sign-in failed (HTTP {response.status_code}).")
    response.raise_for_status()
    payload = response.json()
    return payload["access_token"], time.monotonic() + int(payload.get("expires_in", 1800)) - 30


def get_snapshot(session, token):
    return session.get(
        STATES_URL,
        params=BOUNDS,
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
        allow_redirects=False,
    )


def save_snapshot(response, folder):
    data = response.json()
    stamp = datetime.fromtimestamp(data["time"], UTC)
    count = len(data["states"] or [])
    path = folder / f"opensky_fr_{stamp:%Y%m%dT%H%M%SZ}.json"
    if path.exists():
        print(f"Snapshot already saved: {path.relative_to(PROJECT)}", flush=True)
        return
    temp = path.with_suffix(".tmp")
    temp.write_bytes(response.content)
    temp.replace(path)
    remaining = response.headers.get("X-Rate-Limit-Remaining")
    quota = f" | {remaining} credits left" if remaining and remaining.isdecimal() else ""
    print(f"Saved {path.relative_to(PROJECT)} | {count} aircraft{quota}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Save one snapshot and exit.")
    args = parser.parse_args()
    client_id, client_secret = credentials()
    folder = PROJECT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    token, refresh_at = "", 0

    with requests.Session() as session:
        while True:
            delay = INTERVAL_SECONDS
            try:
                if time.monotonic() >= refresh_at:
                    token, refresh_at = sign_in(session, client_id, client_secret)
                response = get_snapshot(session, token)
                if response.status_code == 401:
                    token, refresh_at = sign_in(session, client_id, client_secret)
                    response = get_snapshot(session, token)
                if response.status_code == 429:
                    retry = response.headers.get("X-Rate-Limit-Retry-After-Seconds", "")
                    delay = max(delay, int(retry)) if retry.isdecimal() else 3600
                    if args.once:
                        raise SystemExit(f"OpenSky quota reached. Try again in {delay} seconds.")
                    print(f"OpenSky quota reached. Waiting {delay} seconds.", flush=True)
                elif response.status_code == 200:
                    save_snapshot(response, folder)
                    if args.once:
                        return
                else:
                    response.raise_for_status()
                    raise ValueError(f"Unexpected HTTP status {response.status_code}")
            except (requests.RequestException, ValueError, KeyError, OSError) as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                details = f"HTTP {status}" if status else type(error).__name__
                if args.once:
                    raise SystemExit(f"Could not save an OpenSky snapshot ({details}).") from None
                print(
                    f"OpenSky snapshot failed ({details}). Retrying in {delay} seconds.", flush=True
                )
            time.sleep(delay)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOpenSky collector stopped.")
