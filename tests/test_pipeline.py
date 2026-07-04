"""End-to-end pipeline: exact output format, heuristic path, and LLM fallback.

Network is fully mocked: `fetch_html` is monkeypatched to serve saved HTML, so
these run offline with no keys.
"""

from __future__ import annotations

import pytest
from conftest import load_html, make_llm

from job_source import pipeline as pipeline_mod
from job_source.fetch import FetchResult
from job_source.linkedin import FixtureProvider, Listing
from job_source.pipeline import run_pipeline, run_pipeline_sync


def _router(pages: dict[str, tuple[str, str]]):
    """Build a fake fetch_html that serves (html, final_url) keyed by request URL."""

    async def fake_fetch(url: str, *, allow_browser: bool = True) -> FetchResult:
        if url not in pages:
            raise AssertionError(f"unexpected fetch for {url}")
        html, final_url = pages[url]
        return FetchResult(url=final_url, html=html, used_browser=False)

    return fake_fetch


def test_pipeline_heuristic_exact_line(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = {
        "https://www.acme.com": (load_html("company_home_ats.html"), "https://www.acme.com"),
        "https://boards.greenhouse.io/acme": (
            load_html("careers_greenhouse.html"),
            "https://boards.greenhouse.io/acme",
        ),
    }
    monkeypatch.setattr(pipeline_mod, "fetch_html", _router(pages))

    listing = Listing(company_name="Acme", company_website="https://www.acme.com")
    result = run_pipeline_sync(listing, allow_llm=False)

    # The exact required output format.
    assert result.as_line() == (
        "Acme, https://boards.greenhouse.io/acme, "
        "https://boards.greenhouse.io/acme/jobs/4012345"
    )
    assert result.careers_method == "ats"
    assert result.role_method == "ats"


async def test_pipeline_llm_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = {
        "https://www.globex.com": (
            load_html("company_home_nokeyword.html"),
            "https://www.globex.com",
        ),
        "https://www.globex.com/company/life-and-team": (
            '<a href="/jobs/staff-engineer">Staff Engineer — Platform</a>',
            "https://www.globex.com/company/life-and-team",
        ),
    }
    monkeypatch.setattr(pipeline_mod, "fetch_html", _router(pages))

    # Heuristics miss the careers link -> LLM picks index 5; the role is then
    # found heuristically, so only the careers hop uses the (mocked) LLM.
    llm, client = make_llm("5")
    listing = Listing(company_name="Globex", company_website="https://www.globex.com")
    result = await run_pipeline(listing, llm=llm)

    assert result.career_page_url == "https://www.globex.com/company/life-and-team"
    assert result.careers_method == "llm"
    assert result.open_position_url == "https://www.globex.com/jobs/staff-engineer"
    assert result.role_method == "generic"
    assert client.prompts, "LLM fallback should have been invoked for careers"


def test_pipeline_company_site_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(url: str, *, allow_browser: bool = True) -> FetchResult:
        raise RuntimeError("dns failure")

    monkeypatch.setattr(pipeline_mod, "fetch_html", boom)
    listing = Listing(company_name="Nope", company_website="https://nope.invalid")
    result = run_pipeline_sync(listing, allow_llm=False)

    assert result.career_page_url is None
    assert result.open_position_url is None
    assert "(careers page not found)" in result.as_line()
    assert result.notes


def test_fixture_provider_roundtrip() -> None:
    """The default LinkedIn provider reads a bundled fixture offline."""
    listing = FixtureProvider().fetch("anthropic")
    assert listing.company_name == "Anthropic"
    assert listing.company_website.startswith("https://")
