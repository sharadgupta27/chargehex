"""Send sample requests to a running service and check the answers.

Usage: uv run python scripts/test_api.py [URL]    (default: http://localhost:9696)
"""

from __future__ import annotations

import sys

import requests

CASES = [
    ("Hamburg", {"lat": 53.5511, "lon": 9.9937}, 200),
    ("Bavarian Forest", {"lat": 48.95, "lon": 13.40}, 200),
    ("Paris (outside Germany)", {"lat": 48.8566, "lon": 2.3522}, 404),
    ("Invalid latitude", {"lat": 95, "lon": 9.9937}, 422),
]


def main() -> int:
    url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9696").rstrip("/")
    # A free cloud service may need a minute to wake up.
    health = requests.get(f"{url}/health", timeout=120)
    health.raise_for_status()
    print("GET /health ->", health.json())

    failures = 0
    for name, payload, expected in CASES:
        response = requests.post(f"{url}/predict", json=payload, timeout=30)
        failures += response.status_code != expected
        line = f"POST /predict {name} -> {response.status_code}"
        if response.ok:
            body = response.json()
            line += f", probability {body['probability']}, devices {body['existing_devices']}"
        print(line, "" if response.status_code == expected else f"(expected {expected})")
    print("all checks passed" if not failures else f"{failures} checks failed")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
