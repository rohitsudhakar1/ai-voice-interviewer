"""Careers / open-position finding: heuristic-hit path and LLM-fallback path."""

from __future__ import annotations

from conftest import load_html, make_llm

from job_source.careers import (
    detect_ats,
    find_careers_link,
    find_open_position,
    llm_pick_careers,
    llm_pick_role,
)


def test_detect_ats() -> None:
    assert detect_ats("https://boards.greenhouse.io/acme") == "greenhouse"
    assert detect_ats("https://jobs.lever.co/acme") == "lever"
    assert detect_ats("https://jobs.ashbyhq.com/acme") == "ashby"
    assert detect_ats("https://acme.myworkdayjobs.com/careers") == "workday"
    assert detect_ats("https://www.acme.com/careers") is None


def test_find_careers_link_ats_wins() -> None:
    """Heuristic hit: a footer 'Careers' link to a Greenhouse board is found
    via the ATS path, no LLM needed."""
    html = load_html("company_home_ats.html")
    hit = find_careers_link(html, "https://www.acme.com")
    assert hit is not None
    assert hit.method == "ats"
    assert hit.ats == "greenhouse"
    assert hit.url == "https://boards.greenhouse.io/acme"


def test_find_careers_link_keyword() -> None:
    """Heuristic hit via keyword scoring when the careers link is same-site."""
    html = """<a href="/about">About</a><a href="/careers">Careers</a>"""
    hit = find_careers_link(html, "https://www.acme.com")
    assert hit is not None
    assert hit.method == "keyword"
    assert hit.url == "https://www.acme.com/careers"


def test_find_careers_link_miss() -> None:
    """No careers signal -> heuristics return None (so the pipeline will fall back)."""
    html = load_html("company_home_nokeyword.html")
    assert find_careers_link(html, "https://www.globex.com") is None


def test_find_open_position_ats_pattern() -> None:
    """Heuristic hit: pick a single Greenhouse job-detail link by URL pattern."""
    html = load_html("careers_greenhouse.html")
    hit = find_open_position(html, "https://boards.greenhouse.io/acme")
    assert hit is not None
    assert hit.method == "ats"
    assert hit.url == "https://boards.greenhouse.io/acme/jobs/4012345"


def test_find_open_position_followed_ats_link() -> None:
    """A company careers page that links OUT to Ashby/Greenhouse postings is
    resolved directly (the common real-world structure, e.g. Notion -> Ashby)."""
    html = """
      <a href="/careers#open">Browse openings</a>
      <a href="https://jobs.ashbyhq.com/notion/8d2532a9-a1a8-48ec-8de3-b3646bd70423">
        AI Applications Engineer</a>
    """
    hit = find_open_position(html, "https://www.notion.com/careers")
    assert hit is not None
    assert hit.method == "ats"
    assert hit.url.startswith("https://jobs.ashbyhq.com/notion/")


def test_find_open_position_skips_index() -> None:
    """A bare /careers index link is not mistaken for an individual posting."""
    html = """<a href="/careers">All jobs</a>"""
    assert find_open_position(html, "https://www.acme.com/careers") is None


# ── LLM fallback path (LLM mocked) ──────────────────────────────────────


def test_llm_pick_careers_fallback() -> None:
    """When heuristics miss, the LLM chooses from the extracted links by index."""
    html = load_html("company_home_nokeyword.html")
    # Heuristics genuinely miss here:
    assert find_careers_link(html, "https://www.globex.com") is None

    llm, client = make_llm("5")  # index of the 'Life & team' link
    hit = llm_pick_careers(html, "https://www.globex.com", llm)
    assert hit is not None
    assert hit.method == "llm"
    assert hit.url == "https://www.globex.com/company/life-and-team"
    assert client.prompts, "LLM should have been called"


def test_llm_pick_role_fallback() -> None:
    html = """
      <a href="/eng">Engineering</a>
      <a href="/postings/abc">Staff Engineer — Platform</a>
    """
    llm, _ = make_llm("1")
    hit = llm_pick_role(html, "https://www.globex.com/careers", llm)
    assert hit is not None
    assert hit.method == "llm"
    assert hit.url == "https://www.globex.com/postings/abc"


def test_llm_pick_returns_none() -> None:
    html = """<a href="/a">A</a><a href="/b">B</a>"""
    llm, _ = make_llm("NONE")
    assert llm_pick_careers(html, "https://x.com", llm) is None
