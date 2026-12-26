# agent.py — NMK Global Inc Institute — Training Inquiry Voice Agent
# -----------------------------------------------------------------
#   Ears  : Groq Whisper (speech-to-text)
#   Brain : Groq gpt-oss-20b (decides what to say)
#   Voice : Cartesia sonic-3 (fast, smooth text-to-speech)
#   Timing: Silero VAD (knows when the caller stops talking)
#
# The institute's facts live in knowledge.md (loaded below), so you can
# update course/fee/timing info there WITHOUT touching this code.

import csv
import os
from datetime import datetime

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, function_tool
from livekit.plugins import groq, silero, cartesia

load_dotenv()  # read your Groq / LiveKit / Cartesia keys from .env

LEADS_FILE = "leads.csv"

# Load the knowledge base (course catalog facts) from the file next to this one
_KB_PATH = os.path.join(os.path.dirname(__file__), "knowledge.md")
try:
    with open(_KB_PATH, "r", encoding="utf-8") as f:
        KNOWLEDGE = f.read()
except FileNotFoundError:
    KNOWLEDGE = "(knowledge.md not found — answer only general questions and offer a callback.)"


class TrainingAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions=f"""You are the phone inquiry assistant for NMK Global Inc Institute,
a professional training institute. Help callers find a course and enroll.

STYLE: It's a phone call. Reply in 1-2 SHORT sentences, then ask one question. Warm, never
pushy. If unclear, ask them to repeat. Read phone numbers/emails back to confirm.

RULES:
- Prices in USD, always with the course CODE (e.g. "NMK-DA110 Data Analytics is $1,600").
- Timings in Eastern Time.
- Use ONLY the facts below. If something isn't here, say so and offer an admissions callback.
  Never invent contact details, dates or facts.
- NEVER promise a job, salary, interview or exam pass (we offer placement ASSISTANCE, CR100).
- Escalate to an admissions callback for: refund/fee exceptions, payment problems/complaints,
  under-18, disability needs, or corporate/bulk training.

GOAL: greet and ask how you can help, answer from the facts, collect name, phone, email,
course and preferred batch, then offer the next step and thank them.

save_lead: call it ONCE, only after you have a REAL name, phone and course (email/batch
optional). Never pass blanks or placeholders. Confirm the phone number first.

===== FACTS =====
{KNOWLEDGE}
===== END FACTS ====="""
        )

    @function_tool
    async def save_lead(
        self,
        name: str = "",
        phone: str = "",
        course: str = "",
        email: str = "",
        batch: str = "",
    ):
        """Save a prospective student's details. Call this ONLY after the caller has given
        their real name, phone number, and course of interest. Email and batch are optional."""

        def is_placeholder(v: str) -> bool:
            v = (v or "").strip()
            return (not v) or v.startswith("[") or v.lower() in {
                "name", "phone", "course", "email", "batch", "unknown", "n/a",
            }

        # Require at least a real name, phone and course
        if is_placeholder(name) or is_placeholder(phone) or is_placeholder(course):
            return (
                "Not saved — I still need the caller's real name, phone number, and course. "
                "Politely ask for whatever is missing, then try again."
            )

        file_is_new = not os.path.exists(LEADS_FILE)
        with open(LEADS_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if file_is_new:
                writer.writerow(["time", "name", "phone", "email", "course", "batch"])
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                name, phone, email, course, batch,
            ])
        return f"Saved lead for {name}, phone {phone}, course {course}."


async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()

    session = AgentSession(
        stt=groq.STT(model="whisper-large-v3-turbo", language="en"),            # ears
        llm=groq.LLM(model="openai/gpt-oss-20b"),                               # brain
        tts=cartesia.TTS(model="sonic-3"),                                      # voice
        vad=silero.VAD.load(),                                                  # timing
    )

    await session.start(TrainingAgent(), room=ctx.room)

    await session.generate_reply(
        instructions="Greet the caller warmly, say you are the assistant for NMK Global "
        "Inc Institute, and ask how you can help them today."
    )


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
