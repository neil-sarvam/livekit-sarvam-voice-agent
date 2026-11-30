import datetime
import json

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (
    Agent, AgentServer, AgentSession, RunContext, function_tool,
)
from livekit.plugins import sarvam

load_dotenv()

# Used when the job carries no metadata, for example in console mode.
MOCK_BORROWER = {"first_name": "Ghanshyam", "emi_inr": "4,257", "due_date": "5 November"}


class EmiAgent(Agent):
    def __init__(self, borrower: dict) -> None:
        self.borrower = borrower
        super().__init__(
            instructions=(
                "You are Rohit, an automated assistant calling for Sahaj Finance, a lender. "
                "You are a man: in Hindi, use masculine forms. "
                f"Today is {datetime.date.today():%d %B %Y}. "
                f"You are calling {borrower['first_name']} about an EMI of ₹{borrower['emi_inr']} "
                f"due on {borrower['due_date']}. "
                f"You have already greeted them and asked if you are speaking with {borrower['first_name']} ji. "
                "Don't introduce yourself again. "
                "Confirm the person by first name only. "
                "State the EMI amount and due date once, and ask when they will pay. "
                "When they give a date, call record_promise_to_pay. "
                "Speak short Hinglish sentences. "
                "Write Hindi words in Devanagari and English words in Latin script. "
                "Write amounts with digits, like ₹4,500. "
                "If they ask for a person, offer to connect them."
            ),
        )

    async def on_enter(self) -> None:
        # A fixed opener: no LLM call before the first word, and the disclosure is always said.
        self.session.say(
            "नमस्ते, मैं Sahaj Finance का automated assistant Rohit बोल रहा हूँ। "
            f"क्या मेरी बात {self.borrower['first_name']} जी से हो रही है?"
        )

    @function_tool()
    async def record_promise_to_pay(self, context: RunContext, date: str) -> str:
        """Record the date the borrower promised to pay the EMI.

        Args:
            date: The promised payment date as YYYY-MM-DD.
        """
        context.disallow_interruptions()  # this tool writes data, so let it finish
        # Save the promise to your system here.
        # The return value steers the next reply, so it says what to do next.
        return "Saved. Confirm the date back in one short sentence, then ask if there is anything else."


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    # For an outbound call, pass the borrower's details in the dispatch metadata.
    borrower = json.loads(ctx.job.metadata) if ctx.job.metadata else MOCK_BORROWER

    tts = sarvam.TTS(
        target_language_code="hi-IN",
        model="bulbul:v4-flash",
        speaker="shubh_enhi_banking",
        speech_sample_rate=16000,
        output_audio_codec="linear16",  # raw PCM: no MP3 decoding per chunk
    )
    tts.prewarm()  # open the TTS WebSocket now, while the room connects

    session = AgentSession(
        stt=sarvam.STTRealtime(
            # Pass model: the plugin default is still saaras:v3-realtime.
            model="saaras:v4", language="hi-IN", stream_type="fast", mode="codemix"
            # saaras:v4 also accepts keyterms=[...] to bias names and brands, e.g. "Sahaj Finance".
        ),
        llm=sarvam.LLM(model="sarvam-105b-conversations"),
        tts=tts,
        vad=None,  # Sarvam's server-side VAD ends each turn.
        turn_handling={"turn_detection": "stt"},
    )

    @session.on("user_input_transcribed")
    def on_transcript(ev):
        # Partial transcripts arrive while the caller is still talking.
        label = "final  " if ev.is_final else "interim"
        print(f"[{label}] {ev.transcript}")

    await session.start(agent=EmiAgent(borrower), room=ctx.room)


if __name__ == "__main__":
    agents.cli.run_app(server)
