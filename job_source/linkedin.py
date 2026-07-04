"""LinkedIn job-source providers.

We deliberately do NOT scrape LinkedIn directly: it means fighting anti-bot
defenses and is brittle. Instead, the first hop of the pipeline (listing
-> company name + company website) is hidden behind a `LinkedInProvider`
protocol with two implementations:

  * FixtureProvider (default): reads a saved JSON listing from fixtures/.
    Runs fully offline, needs no paid key. This is what the tests use.
  * ApiProvider: a thin adapter shaped for a third-party LinkedIn data API
    (e.g. a RapidAPI "LinkedIn Jobs / Data" endpoint). The API key lives in
    config. This is the path you'd flip on in production.

Both return the same `Listing` shape, so the rest of the pipeline never knows
or cares which source produced it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from common.config import Settings, get_settings

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@dataclass(frozen=True)
class Listing:
    """The crawled output of a LinkedIn job listing — the first pipeline hop."""

    company_name: str
    company_website: str
    job_title: str | None = None
    listing_url: str | None = None


class LinkedInProvider(Protocol):
    """Resolve a listing reference to a `Listing`."""

    def fetch(self, ref: str) -> Listing: ...


class FixtureProvider:
    """Reads saved listing JSON from fixtures/. `ref` is a fixture name
    ("vanta") or a path to a .json file. Offline, zero keys."""

    def __init__(self, fixtures_dir: Path = FIXTURES_DIR) -> None:
        self._dir = fixtures_dir

    def fetch(self, ref: str) -> Listing:
        path = Path(ref)
        if not path.suffix:
            path = self._dir / f"{ref}.json"
        if not path.exists():
            available = ", ".join(sorted(p.stem for p in self._dir.glob("*.json")))
            raise FileNotFoundError(
                f"No fixture listing {ref!r} (looked for {path}). Available: {available or 'none'}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return Listing(
            company_name=data["company_name"],
            company_website=data["company_website"],
            job_title=data.get("job_title"),
            listing_url=data.get("listing_url"),
        )


class ApiProvider:
    """Thin adapter for a third-party LinkedIn data API.

    Targets a RapidAPI-style endpoint that, given a LinkedIn job URL or id,
    returns the job with its company name and company website. The exact host
    and field names vary by vendor; the `_parse` method is the single place to
    adapt. This path is documented but not exercised by the default demo/tests.
    """

    # Example shape — adjust host/path/headers to your chosen vendor.
    BASE_URL = "https://linkedin-data-api.p.rapidapi.com/get-job-details"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        if not self._settings.linkedin_api_key:
            raise RuntimeError(
                "LINKEDIN_PROVIDER=api but LINKEDIN_API_KEY is not set. "
                "Use the fixture provider for offline runs."
            )

    def fetch(self, ref: str) -> Listing:
        headers = {
            "x-rapidapi-key": self._settings.linkedin_api_key or "",
            "x-rapidapi-host": httpx.URL(self.BASE_URL).host,
        }
        resp = httpx.get(self.BASE_URL, params={"job": ref}, headers=headers, timeout=20.0)
        resp.raise_for_status()
        return self._parse(resp.json(), ref)

    @staticmethod
    def _parse(payload: dict[str, Any], ref: str) -> Listing:
        company = payload.get("company", {})
        return Listing(
            company_name=company.get("name") or payload.get("companyName", ""),
            company_website=company.get("website") or payload.get("companyWebsite", ""),
            job_title=payload.get("title"),
            listing_url=payload.get("url") or ref,
        )


def get_provider(settings: Settings | None = None) -> LinkedInProvider:
    """Select the provider from config. Defaults to the offline fixture provider."""
    settings = settings or get_settings()
    if settings.linkedin_provider.lower() == "api":
        return ApiProvider(settings)
    return FixtureProvider()
