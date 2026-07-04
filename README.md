# AI Voice Interviewer

Two AI agents for the job-hunting loop, runnable independently from one repo:

- **[AI Voice Interviewer](mock_interview/README.md)** (`mock_interview/`): a real-time,
  cascaded STT→LLM→TTS voice agent built on [LiveKit Agents](https://github.com/livekit/agents)
  that runs a spoken mock interview across stages, with a time-based fallback that guarantees
  the interview always progresses.
- **[AI Job Source Agent](job_source/README.md)** (`job_source/`): from a LinkedIn job
  listing, find the company name + website, navigate to its careers page, and return one
  live open-position URL. Output: `company name, career page URL, open position URL`.

## Setup

```bash
# Install uv (https://docs.astral.sh/uv/), then:
cp .env.example .env            # fill in the keys you have
uv sync --extra mock-interview  # voice interviewer deps (see mock_interview/README.md)
uv sync --extra job-source      # job source agent deps  (see job_source/README.md)
```

## Quick start

```bash
# Talk to the interviewer with your mic — no LiveKit server needed
# (needs OPENAI / DEEPGRAM / CARTESIA keys):
uv run python -m mock_interview.agent console

# Find a live opening for a company (offline heuristics, no key needed):
uv run job-source notion
```

## Layout

`common/` holds the shared config, structured logging, and provider-swappable LLM client used
by both agents. Per-component setup, run instructions, and known limits live in each
component's README.

## Tests & tooling

```bash
uv run pytest                   # fully offline test suite
uv run ruff check .             # lint
uv run mypy common job_source   # strict type-checking
```
