"""Orchestration: LinkedIn listing -> company -> careers page -> open position.

The pipeline is heuristics-first and only constructs the LLM client if a step
actually falls back, so the common path needs no API key. Every fallback or
failure emits a coverage note, and the result records which method answered
each hop so the run is honest about *how* it got there.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from common.config import Settings, get_settings
from common.llm import LLM, get_llm
from common.logging import coverage_note, get_logger
from job_source.careers import (
    CareersHit,
    RoleHit,
    find_careers_link,
    find_jobs_subindex,
    find_open_position,
    llm_pick_careers,
    llm_pick_role,
)
from job_source.fetch import FetchResult, fetch_html, fetch_rendered
from job_source.linkedin import Listing, get_provider

log = get_logger(__name__)


@dataclass
class JobSourceResult:
    company_name: str
    career_page_url: str | None
    open_position_url: str | None
    # Scraped evidence of the open position.
    open_position_title: str | None = None
    open_roles_found: int = 0
    # Coverage metadata — how each hop was resolved.
    careers_method: str | None = None
    role_method: str | None = None
    used_browser: bool = False
    notes: list[str] = field(default_factory=list)

    def as_line(self) -> str:
        """The exact required output: `company name, career page URL, open position URL`."""
        return ", ".join(
            [
                self.company_name,
                self.career_page_url or "(careers page not found)",
                self.open_position_url or "(open position not found)",
            ]
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _RoleFound:
    url: str
    method: str
    used_browser: bool
    title: str | None = None
    siblings: int = 0


async def _role_from_page(
    html: str, url: str, *, allow_browser: bool
) -> tuple[RoleHit | None, bool]:
    """Find a role directly on this page, or follow an ATS board link from it.

    Company careers pages frequently just link out to a Greenhouse/Lever/Ashby
    board where the individual postings actually live, so when the page itself
    has no role-detail link we follow that board and look there.
    Returns (role hit or None, whether a browser was used following the board).
    """
    role = find_open_position(html, url)
    if role is not None:
        return role, False

    # The careers page may just link out to an ATS board where the postings live.
    board = find_careers_link(html, url)
    if board is not None and board.method == "ats" and board.url != url:
        try:
            board_page = await fetch_html(board.url, allow_browser=allow_browser)
        except Exception as exc:  # noqa: BLE001 - report and move on
            coverage_note(log, "ats_board", outcome="fetch_failed", url=board.url, error=str(exc))
            return None, False
        coverage_note(log, "ats_board", outcome="followed", ats=board.ats, url=board.url)
        return find_open_position(board_page.html, board_page.url), board_page.used_browser

    # Or it may split into a landing page + a deeper same-site openings index
    # (e.g. /careers -> /careers/jobs). Follow that once and look there.
    subindex = find_jobs_subindex(html, url)
    if subindex is not None and subindex != url:
        try:
            sub_page = await fetch_html(subindex, allow_browser=allow_browser)
        except Exception as exc:  # noqa: BLE001
            coverage_note(log, "jobs_index", outcome="fetch_failed", url=subindex, error=str(exc))
            return None, False
        coverage_note(log, "jobs_index", outcome="followed", url=subindex)
        return find_open_position(sub_page.html, sub_page.url), sub_page.used_browser

    return None, False


async def _find_role(
    page: FetchResult,
    *,
    allow_browser: bool,
    get_llm_fn: Callable[[], LLM | None],
) -> _RoleFound | None:
    """Resolve one open position from a careers page: heuristics on the static
    page, then an ATS-board follow, then a browser re-render for SPA pages, then
    the LLM fallback — escalating only as far as needed."""
    role, board_browser = await _role_from_page(page.html, page.url, allow_browser=allow_browser)
    used_browser = page.used_browser or board_browser

    # SPA careers page: static fetch found nothing -> render and retry.
    if role is None and allow_browser and not page.used_browser:
        coverage_note(log, "role", outcome="render_retry", reason="static found no role")
        try:
            page = await fetch_rendered(page.url)
            used_browser = True
            role, board_browser = await _role_from_page(
                page.html, page.url, allow_browser=allow_browser
            )
            used_browser = used_browser or board_browser
        except Exception as exc:  # noqa: BLE001
            coverage_note(log, "role", outcome="render_failed", error=str(exc))

    if role is None:
        llm = get_llm_fn()
        if llm is not None:
            coverage_note(log, "role", outcome="llm_fallback", reason="no heuristic match")
            role = llm_pick_role(page.html, page.url, llm)

    if role is None:
        return None
    return _RoleFound(
        url=role.url,
        method=role.method,
        used_browser=used_browser,
        title=role.title,
        siblings=role.siblings,
    )


def resolve_listing(ref: str, settings: Settings | None = None) -> Listing:
    """First hop: turn a listing reference into company name + website."""
    return get_provider(settings).fetch(ref)


async def run_pipeline(
    listing: Listing,
    *,
    allow_llm: bool = True,
    allow_browser: bool = True,
    settings: Settings | None = None,
    llm: LLM | None = None,
) -> JobSourceResult:
    """Run the remaining hops: company website -> careers page -> one open role."""
    settings = settings or get_settings()
    result = JobSourceResult(
        company_name=listing.company_name,
        career_page_url=None,
        open_position_url=None,
    )

    def get_or_build_llm() -> LLM | None:
        nonlocal llm
        if not allow_llm:
            return None
        if llm is None:
            try:
                llm = get_llm(settings)
            except RuntimeError as exc:
                coverage_note(log, "llm", outcome="unavailable", reason=str(exc))
                return None
        return llm

    # ── Hop 2: company website -> careers page ──────────────────────────
    try:
        home = await fetch_html(listing.company_website, allow_browser=allow_browser)
    except Exception as exc:  # network/render failure — report and stop honestly
        coverage_note(log, "company_site", outcome="fetch_failed", error=str(exc))
        result.notes.append(f"could not fetch company website: {exc}")
        return result
    result.used_browser = home.used_browser

    careers: CareersHit | None = find_careers_link(home.html, home.url)
    if careers is None:
        active_llm = get_or_build_llm()
        if active_llm is not None:
            coverage_note(log, "careers", outcome="llm_fallback", reason="no heuristic match")
            careers = llm_pick_careers(home.html, home.url, active_llm)
    if careers is None:
        coverage_note(log, "careers", outcome="not_found", site=home.url)
        result.notes.append("careers page not found via heuristics or LLM")
        return result

    result.career_page_url = careers.url
    result.careers_method = careers.method
    if careers.method != "ats" or careers.ats is None:
        coverage_note(log, "careers", outcome="found", method=careers.method)
    else:
        coverage_note(log, "careers", outcome="found", method="ats", ats=careers.ats)

    # ── Hop 3: careers page -> one open position ────────────────────────
    try:
        careers_page = await fetch_html(careers.url, allow_browser=allow_browser)
    except Exception as exc:
        coverage_note(log, "careers_page", outcome="fetch_failed", error=str(exc))
        result.notes.append(f"could not fetch careers page: {exc}")
        return result
    result.used_browser = result.used_browser or careers_page.used_browser

    role = await _find_role(
        careers_page,
        allow_browser=allow_browser,
        get_llm_fn=get_or_build_llm,
    )
    if role is None:
        coverage_note(log, "role", outcome="not_found", careers=careers.url)
        result.notes.append("no individual open position found on careers page")
        return result

    result.open_position_url = role.url
    result.open_position_title = role.title
    result.open_roles_found = role.siblings
    result.role_method = role.method
    result.used_browser = result.used_browser or role.used_browser
    coverage_note(
        log,
        "role",
        outcome="found",
        method=role.method,
        title=role.title,
        roles_found=role.siblings,
    )
    return result


def run_pipeline_sync(listing: Listing, **kwargs: object) -> JobSourceResult:
    """Blocking wrapper for the CLI."""
    return asyncio.run(run_pipeline(listing, **kwargs))  # type: ignore[arg-type]
