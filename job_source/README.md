# AI Job Source Agent

From a LinkedIn job listing, find the **company name + website**, navigate to the company's
**careers page**, and return **one open position URL**.

```
company name, career page URL, open position URL
```

## Pipeline

```
LinkedIn listing ──▶ company name + website ──▶ careers page ──▶ one open position
   (provider)            (LinkedIn provider)       (heuristics → LLM)   (heuristics → LLM)
```

1. **Listing → company** (`linkedin.py`). We deliberately do **not** scrape LinkedIn directly —
   it means fighting anti-bot defenses and is brittle. The first hop is behind a
   `LinkedInProvider` protocol:
   - **FixtureProvider** (default): reads a saved JSON listing from `fixtures/`. Offline, no key.
   - **ApiProvider**: a thin adapter shaped for a third-party LinkedIn data API (e.g. a RapidAPI
     "LinkedIn Jobs/Data" endpoint). Key from config. This is the production path.
2. **Company site → careers page → open position** (`careers.py`, `fetch.py`, `pipeline.py`).
   **Heuristics first, LLM only on a miss:**
   - Scan links for careers signals (`careers`, `jobs`, `join`, `work-with-us`, `we're hiring`, …).
   - Detect embedded ATS platforms by domain: Greenhouse, Lever, Ashby, Workday, SmartRecruiters,
     Workable, Jobvite, Recruitee, …, and match their role-detail URL patterns.
   - Follow one hop deeper when needed: a careers landing page that links **out to an ATS board**
     or **down to a same-site openings index** (e.g. `/careers` → `/careers/jobs`).
   - **Lazy browser:** static `httpx` first; escalate to headless Playwright only when a page is a
     JS shell or a careers page renders its roles client-side.
   - **LLM fallback only when heuristics miss:** hand the page's extracted link list to the LLM to
     pick the careers link / one role. The LLM never "browses" — it only chooses from links we
     already found, which keeps it fast and hard to derail.

Every fallback or failure emits a **coverage note** to stderr, so each run is honest about *how*
it got the answer. The result records which method answered each hop (`ats` / `keyword` /
`generic` / `llm`).

## Setup

```bash
uv sync --extra job-source          # install the job-source deps
uv run playwright install chromium  # for the JS-heavy-page fallback
cp ../.env.example ../.env          # OPENAI_API_KEY only needed for the LLM fallback
```

The default fixture + heuristic path runs **fully offline with no API key**. A key is only used
if a step falls back to the LLM.

## Usage

```bash
# Fixture company (offline first hop, live careers crawl):
uv run job-source anthropic

# Structured output:
uv run job-source notion --json

# Untuned company, live — skip the LinkedIn hop, crawl its site directly:
uv run job-source --website https://www.cloudflare.com --company Cloudflare

# Show the scraped evidence (role title, # of open roles detected, how each hop
# was resolved) above the canonical line — great for a demo:
uv run job-source notion --details

# Heuristics only (no LLM) / static only (no browser) / verbose coverage notes:
uv run job-source figma --no-llm --no-browser --verbose
```

Bundled fixtures: `anthropic`, `stripe`, `ramp`, `figma`, `notion`.

### Example output

```
$ uv run job-source notion
Notion, https://www.notion.com/careers, https://jobs.ashbyhq.com/notion/8d2532a9-a1a8-48ec-8de3-b3646bd70423
```

## What works today (measured, pure heuristics — no LLM)

Fully resolved end-to-end (company → careers → a real open position):

| Company    | How the role was found |
|------------|------------------------|
| Anthropic  | `/careers` → openings index → Greenhouse |
| Notion     | careers page → Ashby postings |
| Figma      | careers page → Greenhouse |
| Cloudflare | careers page → Greenhouse *(untuned)* |
| Hugging Face | careers → Workable *(untuned)* |
| Plaid      | careers page → generic posting URL *(untuned)* |

## Known limits (honest coverage)

Career pages are heterogeneous; coverage is **not** 100%, and saying so is the point.

- Some sites (e.g. **Stripe**, **Ramp**, **Vercel**) render their role list entirely client-side
  with no anchor `href`s, or behind a custom JS search. The agent finds the **careers page**
  correctly but reports `(open position not found)` rather than guessing — an honest miss beats a
  wrong answer. With `OPENAI_API_KEY` set, the LLM fallback recovers some of these when role links
  are present in the rendered DOM.
- Marketing pages under `/jobs` (e.g. `stripe.com/jobs/life-at-stripe`) are filtered out so they
  aren't mistaken for postings.
- The LinkedIn → company hop is provider-based by design. The fixture provider is the default; the
  API adapter is the production path and needs `LINKEDIN_API_KEY`.

## Roadmap

- Per-ATS deep adapters (call Greenhouse/Lever/Ashby JSON APIs directly for exact role lists).
- A small cache of rendered pages to speed repeat runs.
- Confidence scoring + return the top-N roles instead of one.
- A real LinkedIn API integration wired to a specific vendor's schema.

## Tests

```bash
uv run pytest          # heuristic-hit path + LLM-fallback path (LLM mocked), exact-format assertion
uv run ruff check .    # lint
uv run mypy common job_source   # types
```

Tests are fully offline: `fetch_html` is monkeypatched to serve saved HTML, and the LLM is a fake
that returns a scripted choice.
