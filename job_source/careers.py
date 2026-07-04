"""Careers-page and open-position finding — heuristics first, LLM only on a miss.

Strategy, in order:
  1. Heuristics. Scan a page's links for careers signals (keywords in the href
     or anchor text) and for embedded ATS platforms (Greenhouse, Lever, Ashby,
     Workday, ...). These are fast, free, deterministic, and cover the common
     case.
  2. LLM fallback. ONLY when heuristics find nothing, hand the page's link list
     to the LLM and ask it to pick the one careers link / one open role. We
     never let the LLM "browse" — it only chooses from links we already
     extracted, which keeps it fast and hard to hallucinate.

Every function reports the method it used so the pipeline can log an honest
coverage note.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from selectolax.parser import HTMLParser

from common.llm import LLM

# ── Heuristic vocabularies ──────────────────────────────────────────────
# Keyword -> weight. Matched against both href path and visible anchor text.
_CAREERS_KEYWORDS: dict[str, int] = {
    "careers": 10,
    "career": 8,
    "jobs": 8,
    "join-us": 9,
    "join our team": 9,
    "join": 5,
    "work-with-us": 8,
    "work with us": 8,
    "we're hiring": 7,
    "were-hiring": 7,
    "hiring": 5,
    "open-positions": 8,
    "open positions": 8,
    "opportunities": 6,
    "life at": 4,
}

# Known ATS platforms. A link to one of these from a company site is a very
# strong careers signal, and these are also where individual roles live.
_ATS_DOMAINS: dict[str, str] = {
    "boards.greenhouse.io": "greenhouse",
    "job-boards.greenhouse.io": "greenhouse",
    "greenhouse.io": "greenhouse",
    "grnh.se": "greenhouse",
    "jobs.lever.co": "lever",
    "lever.co": "lever",
    "jobs.ashbyhq.com": "ashby",
    "ashbyhq.com": "ashby",
    "myworkdayjobs.com": "workday",
    "smartrecruiters.com": "smartrecruiters",
    "jobvite.com": "jobvite",
    "apply.workable.com": "workable",
    "workable.com": "workable",
    "recruitee.com": "recruitee",
    "breezy.hr": "breezy",
    "bamboohr.com": "bamboohr",
    "teamtailor.com": "teamtailor",
    "icims.com": "icims",
}

# Patterns that identify a *single role* detail page on a given ATS board.
_ATS_ROLE_PATTERNS: dict[str, re.Pattern[str]] = {
    "greenhouse": re.compile(r"/jobs?/\d+"),
    "lever": re.compile(r"/[0-9a-f]{8}-[0-9a-f]{4}-", re.I),  # lever uses UUIDs
    "ashby": re.compile(r"/[0-9a-f]{8}-[0-9a-f]{4}-", re.I),  # ashby uses UUIDs
    "workday": re.compile(r"/job/"),
    "smartrecruiters": re.compile(r"/job/|/\d{6,}"),
    "workable": re.compile(r"/j/[0-9A-F]{6,}", re.I),
    "jobvite": re.compile(r"/job/|/jobs?/[A-Za-z0-9]+"),
    "recruitee": re.compile(r"/o/"),
    "breezy": re.compile(r"/p/[0-9a-f]+", re.I),
    "teamtailor": re.compile(r"/jobs/\d+"),
    "icims": re.compile(r"/jobs/\d+"),
}

# Generic "this looks like a specific job posting" signals for non-ATS pages.
_ROLE_PATH_HINTS = re.compile(r"/(job|position|opening|vacanc|role)s?/", re.I)
# Paths that are indexes/categories, not a single role.
_ROLE_INDEX_BLOCKLIST = re.compile(
    r"/(careers|jobs|openings|positions|search|departments?|teams?|locations?)/?$", re.I
)
# Marketing / informational pages that live under /jobs|/careers but are NOT a
# specific posting (e.g. stripe.com/jobs/life-at-stripe). Reject these so the
# generic matcher doesn't return a culture page as if it were an open role.
_ROLE_SLUG_BLOCKLIST = re.compile(
    r"(life-at|/life/|search|benefits|culture|perks|why-|how-we-hire|hiring-process"
    r"|compatibility|/faq|/students?|/university|/teams?/|/locations?/|/departments?/)",
    re.I,
)


@dataclass(frozen=True)
class Link:
    url: str
    text: str


@dataclass(frozen=True)
class CareersHit:
    url: str
    method: str  # "ats" | "keyword" | "llm"
    ats: str | None = None


@dataclass(frozen=True)
class RoleHit:
    url: str
    method: str  # "ats" | "generic" | "llm"
    title: str | None = None  # scraped role title (anchor text)
    siblings: int = 0  # how many open roles were detected on the page


def detect_ats(url: str) -> str | None:
    """Return the ATS platform name if the URL points at a known ATS, else None."""
    host = (urlparse(url).hostname or "").lower()
    for domain, name in _ATS_DOMAINS.items():
        if host == domain or host.endswith("." + domain) or host.endswith(domain):
            return name
    return None


def extract_links(html: str, base_url: str) -> list[Link]:
    """All anchors as (absolute url, normalised text), de-duplicated by URL."""
    tree = HTMLParser(html)
    seen: set[str] = set()
    links: list[Link] = []
    for node in tree.css("a"):
        href = node.attributes.get("href")
        if not href:
            continue
        href = href.strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absolute = urljoin(base_url, href)
        if absolute in seen:
            continue
        seen.add(absolute)
        text = " ".join((node.text() or "").split())
        links.append(Link(url=absolute, text=text))
    return links


def _keyword_score(link: Link) -> int:
    haystack = f"{urlparse(link.url).path.lower()} {link.text.lower()}"
    return sum(weight for kw, weight in _CAREERS_KEYWORDS.items() if kw in haystack)


def find_careers_link(html: str, base_url: str) -> CareersHit | None:
    """Heuristic careers-page finder. ATS links win; otherwise best keyword score."""
    links = extract_links(html, base_url)
    base_host = (urlparse(base_url).hostname or "").lower()

    # 1) A link to a known ATS is the strongest possible signal.
    for link in links:
        ats = detect_ats(link.url)
        if ats and detect_ats(base_url) != ats:  # an external ATS board, not self
            return CareersHit(url=link.url, method="ats", ats=ats)

    # 2) Otherwise pick the highest-scoring keyword link.
    best: tuple[int, Link] | None = None
    for link in links:
        score = _keyword_score(link)
        if score == 0:
            continue
        # Mild preference for same-site careers pages over random externals.
        if (urlparse(link.url).hostname or "").lower().endswith(base_host):
            score += 1
        if best is None or score > best[0]:
            best = (score, link)

    if best is not None:
        return CareersHit(url=best[1].url, method="keyword")
    return None


def find_jobs_subindex(html: str, page_url: str) -> str | None:
    """A same-site 'open roles / jobs' link that is *deeper* than the current
    careers landing page. Careers pages often split into a marketing landing
    page (/careers) and the actual openings index (/careers/jobs); when the
    landing page has no postings, this points at where they live."""
    links = extract_links(html, page_url)
    base = urlparse(page_url)
    base_host = (base.hostname or "").lower()
    base_path = base.path.rstrip("/")

    best: tuple[int, str] | None = None
    for link in links:
        parsed = urlparse(link.url)
        if (parsed.hostname or "").lower() != base_host:
            continue
        path = parsed.path.rstrip("/")
        if path == base_path or not path.startswith(base_path + "/"):
            continue  # must be a deeper page under the careers path
        score = _keyword_score(link)
        if score and (best is None or score > best[0]):
            best = (score, link.url)
    return best[1] if best else None


def _clean_title(text: str) -> str | None:
    """Tidy an anchor's text into a role title (ATS boards often glue the
    department/location/date onto the end, e.g. 'Software EngineerSan Francisco')."""
    text = " ".join(text.split())
    # Drop a trailing "Posted ..." date tail some boards glue on (often with no
    # space, e.g. "...Austin, USPosted Jun 15").
    text = re.split(r"Posted\s", text)[0].strip(" -–—")
    return text[:90] or None


def find_open_position(html: str, page_url: str) -> RoleHit | None:
    """Heuristic single-role finder for a careers / ATS board page.

    Returns the first matching role plus how many open roles were detected on
    the page (so callers can show that the listing was actually scraped)."""
    links = extract_links(html, page_url)

    # 1) Any link pointing at a known ATS role-detail page — whether this page
    #    IS the ATS board (links are role URLs) or a company careers page that
    #    links out to Greenhouse/Lever/Ashby/etc. postings. This is the common
    #    real-world structure, so it's checked first.
    ats_roles: list[Link] = []
    for link in links:
        la = detect_ats(link.url)
        if (
            la is not None
            and la in _ATS_ROLE_PATTERNS
            and _ATS_ROLE_PATTERNS[la].search(urlparse(link.url).path)
        ):
            ats_roles.append(link)
    if ats_roles:
        chosen = ats_roles[0]
        return RoleHit(
            url=chosen.url, method="ats", title=_clean_title(chosen.text), siblings=len(ats_roles)
        )

    # 2) Generic: links whose path looks like a specific posting (and isn't just
    #    the careers/jobs index or a marketing page).
    generic_roles = [
        link
        for link in links
        if _ROLE_PATH_HINTS.search(urlparse(link.url).path)
        and not _ROLE_INDEX_BLOCKLIST.search(urlparse(link.url).path)
        and not _ROLE_SLUG_BLOCKLIST.search(urlparse(link.url).path)
        and len(urlparse(link.url).path.rstrip("/").split("/")) >= 3
    ]
    if generic_roles:
        chosen = generic_roles[0]
        return RoleHit(
            url=chosen.url,
            method="generic",
            title=_clean_title(chosen.text),
            siblings=len(generic_roles),
        )

    return None


# ── LLM fallback (only when heuristics miss) ─────────────────────────────

def _format_links_for_llm(links: list[Link], limit: int = 60) -> str:
    lines = []
    for i, link in enumerate(links[:limit]):
        text = (link.text[:80] or "(no text)").replace("\n", " ")
        lines.append(f"{i}\t{text}\t{link.url}")
    return "\n".join(lines)


def _parse_llm_choice(answer: str, links: list[Link]) -> str | None:
    answer = answer.strip()
    if not answer or answer.upper().startswith("NONE"):
        return None
    # Accept either an index or a full URL echoed back.
    m = re.search(r"\d+", answer)
    if m:
        idx = int(m.group())
        if 0 <= idx < len(links):
            return links[idx].url
    for link in links:
        if link.url in answer:
            return link.url
    return None


def llm_pick_careers(html: str, base_url: str, llm: LLM) -> CareersHit | None:
    """LLM fallback: choose the careers link from the extracted link list."""
    links = extract_links(html, base_url)
    if not links:
        return None
    prompt = (
        "You are picking the careers / jobs page from a company website's links.\n"
        "Return ONLY the number of the single best link, or NONE if there is no "
        "careers/jobs page.\n\n"
        f"Links (index, text, url):\n{_format_links_for_llm(links)}"
    )
    choice = _parse_llm_choice(llm.reason(prompt), links)
    return CareersHit(url=choice, method="llm") if choice else None


def llm_pick_role(html: str, page_url: str, llm: LLM) -> RoleHit | None:
    """LLM fallback: choose one open-position link from a careers page."""
    links = extract_links(html, page_url)
    if not links:
        return None
    prompt = (
        "From this careers page's links, pick ONE link that points to a single "
        "specific open job posting (not the jobs index, not a department or "
        "location filter).\n"
        "Return ONLY the number, or NONE if there are no individual job links.\n\n"
        f"Links (index, text, url):\n{_format_links_for_llm(links)}"
    )
    choice = _parse_llm_choice(llm.reason(prompt), links)
    if not choice:
        return None
    title = next((_clean_title(link.text) for link in links if link.url == choice), None)
    return RoleHit(url=choice, method="llm", title=title)
