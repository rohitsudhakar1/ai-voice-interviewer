"""Live end-to-end integration tests — these fetch REAL company websites.

Opt-in only: excluded from the default offline suite. Run with:

    uv run pytest -m live -v

They prove the full pipeline (company website -> careers page -> one open
position) works against real, untuned sites using pure heuristics (no LLM, no
API key). Job IDs change over time, so we assert on the URL *structure* of the
result, not exact ids. A site can legitimately change or block traffic, so a
network failure skips rather than hard-fails.
"""

from __future__ import annotations

import httpx
import pytest

from job_source.linkedin import Listing
from job_source.pipeline import run_pipeline_sync

pytestmark = pytest.mark.live


# (company, website, expected careers-URL substring, expected role-URL substring)
LIVE_CASES = [
    (
        "Cloudflare",
        "https://www.cloudflare.com",
        "cloudflare.com/careers",
        "greenhouse.io/cloudflare",
    ),
    (
        "Hugging Face",
        "https://huggingface.co",
        "workable.com/huggingface",
        "workable.com/huggingface/j/",
    ),
    (
        "Anthropic",
        "https://www.anthropic.com",
        "anthropic.com/careers",
        "greenhouse.io/anthropic/jobs/",
    ),
]


@pytest.mark.parametrize(("company", "website", "careers_sub", "role_sub"), LIVE_CASES)
def test_live_pipeline_resolves_real_role(
    company: str, website: str, careers_sub: str, role_sub: str
) -> None:
    listing = Listing(company_name=company, company_website=website)
    try:
        result = run_pipeline_sync(listing, allow_llm=False, allow_browser=True)
    except httpx.HTTPError as exc:
        pytest.skip(f"network/site issue for {company}: {exc}")

    # Hop 1 always present (we supplied it).
    assert result.company_name == company

    # Hop 2: careers page found.
    assert result.career_page_url is not None, f"{company}: no careers page found"
    assert careers_sub in result.career_page_url, (
        f"{company}: careers URL {result.career_page_url!r} missing {careers_sub!r}"
    )

    # Hop 3: a single open position resolved, with the expected ATS shape.
    assert result.open_position_url is not None, f"{company}: no open position found"
    assert role_sub in result.open_position_url, (
        f"{company}: role URL {result.open_position_url!r} missing {role_sub!r}"
    )

    # The exact required output format is producible.
    line = result.as_line()
    assert line.startswith(f"{company}, ")
    assert line.count(", ") >= 2
