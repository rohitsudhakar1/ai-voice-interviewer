# AI Voice Interviewer (LiveKit)

A cascaded **STT → LLM → TTS** voice agent that runs a mock interview across two stages —
**self-introduction** and **past-experience** — with smooth handoff and a **time-based fallback**
that guarantees the interview always progresses, even if the model never triggers the switch.

Built on `livekit-agents` **1.x** (verified against the installed 1.6.0 API).

## Architecture

```
                AgentSession[InterviewData]   (shared VAD + STT + LLM + TTS + state)
                          │
   ┌──────────────────────┴───────────────────────┐
   ▼                                                ▼
IntroAgent  ──(intro_complete tool ─┐               ExperienceAgent ──(experience_complete)──▶ done
self-intro    or fallback timer)────┴── handoff ──▶ past-experience    (or fallback timer)
```

- **One `AgentSession`** (`agent.py`) holds the shared VAD/STT/LLM/TTS and a single
  `InterviewData` (`state.py`) that persists across stages: candidate name, intro summary,
  experience notes, `current_stage`, `stage_start_time`, and the `transition_lock`.
- **Two `Agent` stages** (`agents.py`):
  - `IntroAgent` — gathers a name + brief self-introduction.
  - `ExperienceAgent` — explores one significant past experience.
- **Handoff:** `IntroAgent` exposes one `function_tool` (`intro_complete`) that returns the
  `ExperienceAgent`. On handoff we pass `chat_ctx.copy(exclude_instructions=True)` — the next stage
  **inherits the conversation history but uses its own persona**, so it never re-introduces itself
  or re-asks what's already answered.

### The key feature: time-based fallback (`fallback.py`)

A per-stage max-duration timer (an `asyncio` background task) starts when a stage begins. If the
LLM hasn't called the stage's handoff tool within the limit, the timer **force-triggers the same
handoff path the tool would** (`session.update_agent(...)`), so progression is guaranteed even if
the model never fires the tool.

**Tool and timer can never both fire.** Both go through the same guarded helper, gated by
`InterviewData.transition_lock`: whoever runs first sets the lock and cancels the timer; the other
becomes a no-op. There is never a double transition. (Verified by the test suite.)

The limit is configurable via `INTERVIEW_FALLBACK_SECONDS` (default **45s**). The short default
makes the timer easy to observe when trying the agent out — real interviews would use minutes.

## Setup

```bash
uv sync --extra mock-interview
cp ../.env.example ../.env   # then fill in the keys below
```

Required keys in `.env`:

```
OPENAI_API_KEY=...      # interview LLM (gpt-4o-mini by default)
DEEPGRAM_API_KEY=...    # speech-to-text (nova-3)
CARTESIA_API_KEY=...    # text-to-speech
# For `dev`/room mode also:
LIVEKIT_URL=...
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...
INTERVIEW_FALLBACK_SECONDS=45   # lower (e.g. 15) to see the fallback fire sooner
```

## Run

```bash
# Local console mode — talk to it with your mic, no LiveKit server needed
# (needs OPENAI / DEEPGRAM / CARTESIA keys):
uv run python -m mock_interview.agent console

# Room mode — connect to a LiveKit room (e.g. the Agents Playground):
uv run python -m mock_interview.agent dev
```

## Seeing both transition paths

1. **Natural (LLM-driven) handoff:** introduce yourself normally. Once you've given your name and a
   short background, the model calls `intro_complete` and the interview advances cleanly into the
   experience stage — no repeated greeting.
2. **Fallback timer:** set `INTERVIEW_FALLBACK_SECONDS=15`, then **go silent / stall** during the
   intro. When the timer elapses, the stage force-advances anyway. Watch the logs:
   `fallback_timer_fired` → `handoff trigger=fallback_timer`.

## Tests

```bash
uv run pytest tests/test_mock_interview.py -v
```

Fully offline (no LiveKit server, no keys) via a fake session. They assert the core guarantees:
tool-then-timer and timer-then-tool both yield **exactly one** transition; the fallback timer
actually fires (and `cancel()` stops it); handoff copies history with `exclude_instructions=True`;
and each stage exposes exactly one tight tool with distinct, non-conflicting personas.

## Known limits & roadmap

- Verified against `livekit-agents` 1.6.0. The upstream `main` branch is already moving to a newer
  `AgentServer` / `@server.rtc_session()` API; this uses the stable `WorkerOptions` + `cli.run_app`
  pattern that ships in the 1.x release.
- Add a third "wrap-up / scoring" stage and persist a structured interview report.
- Barge-in tuning and richer turn-detection for more natural pacing.
- A small eval harness that scripts candidate audio to regression-test transitions end-to-end.
