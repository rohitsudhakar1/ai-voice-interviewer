"""Worker entrypoint: wires the cascaded STT->LLM->TTS pipeline and starts the
interview at the self-introduction stage.

One AgentSession holds the shared VAD/STT/LLM/TTS and the InterviewData state;
the two stage agents hand off within it. Run with:

    uv run python -m mock_interview.agent console   # local mic, no LiveKit server
    uv run python -m mock_interview.agent dev       # connect to a LiveKit room
"""

from __future__ import annotations

from dotenv import load_dotenv
from livekit.agents import AgentSession, JobContext, JobProcess, WorkerOptions, cli
from livekit.plugins import cartesia, deepgram, openai, silero

from common.config import get_settings
from common.logging import configure_logging, get_logger
from mock_interview.agents import IntroAgent
from mock_interview.state import InterviewData

load_dotenv()  # make .env keys (OPENAI/DEEPGRAM/CARTESIA/LIVEKIT) visible to plugins
configure_logging()
log = get_logger(__name__)


def prewarm(proc: JobProcess) -> None:
    """Load the VAD once per worker process and share it across sessions."""
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext) -> None:
    settings = get_settings()
    await ctx.connect()

    session: AgentSession[InterviewData] = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=deepgram.STT(model="nova-3"),
        llm=openai.LLM(model=settings.interview_llm_model),
        tts=cartesia.TTS(),
        userdata=InterviewData(fallback_seconds=settings.interview_fallback_seconds),
    )
    log.info(
        "interview_start",
        llm=settings.interview_llm_model,
        fallback_seconds=settings.interview_fallback_seconds,
    )
    await session.start(agent=IntroAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
