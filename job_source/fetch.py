"""Page fetching: fast static httpx first, lazy Playwright only when needed.

Most company sites serve enough static HTML to find a careers link. JS-heavy
sites (SPAs, some ATS embeds) render their links client-side, so a static fetch
returns a near-empty shell. We detect that case by counting anchors and, only
then, pay the cost of a headless browser. Playwright is imported lazily so the
offline / static path never requires it to be installed.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import httpx
from selectolax.parser import HTMLParser

from common.logging import coverage_note, get_logger

log = get_logger(__name__)

# A realistic UA reduces trivial bot blocks without pretending to evade anything.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Below this many anchors, a static page is probably a JS shell -> try a browser.
_MIN_ANCHORS_FOR_STATIC = 5


@dataclass(frozen=True)
class FetchResult:
    url: str  # final URL after redirects
    html: str
    used_browser: bool


def _anchor_count(html: str) -> int:
    return len(HTMLParser(html).css("a"))


async def fetch_static(url: str, *, timeout: float = 15.0) -> FetchResult:
    """Plain async GET. Follows redirects."""
    async with httpx.AsyncClient(
        headers=_HEADERS, follow_redirects=True, timeout=timeout
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return FetchResult(url=str(resp.url), html=resp.text, used_browser=False)


async def fetch_rendered(url: str, *, timeout: float = 30.0) -> FetchResult:
    """Render with headless chromium. Playwright imported lazily."""
    try:
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError
        from playwright.async_api import async_playwright
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "Playwright is needed to render this JS-heavy page but is not installed. "
            "Run: uv run playwright install chromium"
        ) from exc

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page(user_agent=_HEADERS["User-Agent"])
            await page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
            # Many careers pages load their role list via XHR after first paint.
            # Wait for the network to settle so those links are in the DOM, but
            # don't fail the whole fetch if it never fully idles.
            with contextlib.suppress(PlaywrightTimeoutError):
                await page.wait_for_load_state("networkidle", timeout=8000)
            html = await page.content()
            final_url = page.url
        finally:
            await browser.close()
    return FetchResult(url=final_url, html=html, used_browser=True)


async def fetch_html(url: str, *, allow_browser: bool = True) -> FetchResult:
    """Fetch a page, escalating to a headless browser only if the static HTML
    looks like an empty JS shell (too few links to navigate from)."""
    try:
        result = await fetch_static(url)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        if not allow_browser:
            raise
        coverage_note(log, "fetch", outcome="static_failed", url=url, error=str(exc))
        return await fetch_rendered(url)

    if allow_browser and _anchor_count(result.html) < _MIN_ANCHORS_FOR_STATIC:
        coverage_note(
            log, "fetch", outcome="browser_fallback", url=url, reason="sparse static html"
        )
        return await fetch_rendered(url)

    return result
