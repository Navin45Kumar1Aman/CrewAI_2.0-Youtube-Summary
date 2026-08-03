"""
YouTube Video Summarizer — Streamlit GUI
==========================================
Paste a YouTube link, get an AI-generated text summary (via CrewAI + Groq),
and a narrated audio version of that summary (via gTTS) — all in one page.

Run with:
    streamlit run streamlit_app.py

This is a GUI port of the original Jupyter notebook. The underlying pipeline
is unchanged: a "Transcript Extractor" agent pulls the transcript, a
"Content Summarizer" agent (both powered by Groq) turns it into a structured
summary, and gTTS narrates the result as an MP3.
"""

import os
import re
import time
import uuid

import streamlit as st
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

from youtube_transcript_api import YouTubeTranscriptApi
try:
    from youtube_transcript_api._errors import (
        TranscriptsDisabled,
        VideoUnavailable,
        NoTranscriptFound,
    )
except ImportError:
    TranscriptsDisabled = Exception
    VideoUnavailable = Exception
    NoTranscriptFound = Exception

from gtts import gTTS


# ================================================================================
# WORKAROUND: crewAIInc/crewAI#5886 (cache_breakpoint rejected by Groq)
# ================================================================================
# CrewAI tags messages with a 'cache_breakpoint' marker that only the Anthropic
# integration knows how to strip. Non-Anthropic providers (Groq included) get
# sent the raw marker and reject it. This neutralizes it until CrewAI ships an
# official fix. Safe to delete once you upgrade past whatever version fixes
# crewAIInc/crewAI#5886. Must run before any agent executes a task, so it
# lives at module import time, before the app does anything else.
import crewai.llms.cache as _crewai_cache
_crewai_cache.mark_cache_breakpoint = lambda msg: msg


# ================================================================================
# PAGE CONFIG
# ================================================================================
st.set_page_config(
    page_title="YouTube Video Summarizer",
    page_icon="🎥",
    layout="centered",
)

AUDIO_DIR = "audio_outputs"
os.makedirs(AUDIO_DIR, exist_ok=True)

MODEL_OPTIONS = {
    "openai/gpt-oss-120b (higher quality)": "groq/openai/gpt-oss-120b",
    "openai/gpt-oss-20b (faster)": "groq/openai/gpt-oss-20b",
}


# ================================================================================
# UTILITY FUNCTIONS
# ================================================================================
def get_video_id(youtube_url: str) -> str:
    """Extract the 11-character YouTube video ID from various URL formats."""
    regex_patterns = [
        r'(?:v=|\/videos\/|embed\/|\.be\/|shorts\/)([a-zA-Z0-9_-]{11})',
        r'youtube\.com\/watch\?v=([a-zA-Z0-9_-]{11})',
        r'youtu\.be\/([a-zA-Z0-9_-]{11})',
    ]
    for pattern in regex_patterns:
        match = re.search(pattern, youtube_url)
        if match:
            return match.group(1)
    raise ValueError(f"Invalid YouTube URL format: {youtube_url}")


def validate_video_id(video_id: str) -> bool:
    """Check that a video ID has the correct 11-character format."""
    return bool(re.match(r'^[a-zA-Z0-9_-]{11}$', video_id))


# ================================================================================
# YOUTUBE TRANSCRIPT EXTRACTOR TOOL
# ================================================================================
@tool("YouTube Transcript Extractor")
def fetch_youtube_transcript(youtube_url: str) -> str:
    """
    Fetches the complete transcript from a YouTube video URL.

    Args:
        youtube_url: Full YouTube video URL (any format)

    Returns:
        Complete transcript text as a single string, or an error message
        starting with "ERROR:" if the transcript can't be retrieved.
    """
    try:
        video_id = get_video_id(youtube_url)

        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        transcript = transcript_list.find_transcript(
            ['en-CA', 'en-US', 'en-GB', 'en']
        )
        fetched_data = transcript.fetch()

        snippets = fetched_data.snippets if hasattr(fetched_data, 'snippets') else fetched_data
        transcript_text = " ".join([snippet.text for snippet in snippets])
        return transcript_text

    except TranscriptsDisabled:
        return "ERROR: This video does not have captions/subtitles enabled."
    except VideoUnavailable:
        return "ERROR: Video is unavailable, private, or doesn't exist."
    except NoTranscriptFound:
        return "ERROR: No transcript found in the requested languages (English)."
    except Exception as e:
        return f"ERROR: {str(e)}"


# ================================================================================
# TEXT-TO-SPEECH
# ================================================================================
def clean_text_for_speech(text: str) -> str:
    """Strip Markdown formatting so the summary reads naturally when spoken."""
    text = re.sub(r'#{1,6}\s*', '', text)                          # headers
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)                    # bold
    text = re.sub(r'^\s*[-*]\s+', '', text, flags=re.MULTILINE)     # bullet markers
    text = re.sub(r'\*(.*?)\*', r'\1', text)                        # italics
    text = re.sub(r'\n{2,}', '. ', text)                            # paragraph breaks -> pause
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def generate_audio_summary(summary_text: str, output_path: str) -> str:
    """Convert a text summary into a spoken MP3 file using gTTS."""
    clean_text = clean_text_for_speech(summary_text)
    tts = gTTS(text=clean_text, lang="en", slow=False)
    tts.save(output_path)
    return output_path


# ================================================================================
# CREWAI PIPELINE (cached so agents/tasks aren't rebuilt on every rerun)
# ================================================================================
@st.cache_resource(show_spinner=False)
def get_crew(api_key: str, model: str) -> Crew:
    groq_llm = LLM(model=model, api_key=api_key, temperature=0.3)

    extractor_agent = Agent(
        role="YouTube Transcript Extraction Specialist",
        goal=(
            "Extract complete, accurate transcripts from YouTube videos using the "
            "fetch_youtube_transcript tool. Always use the exact URL provided."
        ),
        backstory=(
            "You are an expert data extraction specialist with deep knowledge of "
            "YouTube's transcript system. You know how to handle different video "
            "formats, language options, and error cases. You always verify that "
            "transcripts are successfully extracted before passing them forward."
        ),
        tools=[fetch_youtube_transcript],
        llm=groq_llm,
        verbose=False,
        allow_delegation=False,
    )

    summarizer_agent = Agent(
        role="Content Analysis and Summarization Expert",
        goal=(
            "Create clear, comprehensive, and well-structured summaries from video "
            "transcripts that capture the essence and key insights of the content."
        ),
        backstory=(
            "You are a senior content analyst with years of experience in distilling "
            "complex information into digestible summaries. You excel at identifying "
            "main themes, extracting key points, and presenting information in a "
            "logical, reader-friendly format. You understand the importance of "
            "maintaining accuracy while being concise."
        ),
        llm=groq_llm,
        verbose=False,
        allow_delegation=False,
    )

    extract_task = Task(
        description=(
            "Extract the complete transcript from the YouTube video at this URL: {youtube_url}\n\n"
            "INSTRUCTIONS:\n"
            "1. Use the fetch_youtube_transcript tool with the EXACT URL provided\n"
            "2. Ensure the entire transcript is retrieved\n"
            "3. Verify that the transcript contains actual content (not an error message)\n"
            "4. Pass the complete transcript to the next task\n\n"
            "If you encounter any errors, report them clearly."
        ),
        expected_output=(
            "The complete transcript text from the video, with all segments joined "
            "into a continuous text. The transcript should be ready for analysis."
        ),
        agent=extractor_agent,
    )

    summarize_task = Task(
        description=(
            "Analyze the video transcript from the previous task and create a comprehensive, "
            "professional summary.\n\n"
            "YOUR SUMMARY MUST INCLUDE:\n\n"
            "1. **Overview** (2-3 sentences)\n"
            "   - What is the video about?\n"
            "   - What is the main topic or theme?\n"
            "   - Who is the target audience?\n\n"
            "2. **Key Points** (4-6 bullet points)\n"
            "   - Main ideas discussed\n"
            "   - Important concepts explained\n"
            "   - Significant insights or findings\n\n"
            "3. **Detailed Insights** (2-3 paragraphs)\n"
            "   - Deeper analysis of the content\n"
            "   - How ideas connect to each other\n"
            "   - Context and implications\n\n"
            "4. **Key Takeaways** (3-4 bullet points)\n"
            "   - Most important lessons\n"
            "   - Actionable insights\n"
            "   - What viewers should remember\n\n"
            "FORMATTING REQUIREMENTS:\n"
            "- Use clear section headers\n"
            "- Write in professional, engaging language\n"
            "- Keep total length to 250-350 words\n"
            "- Use bullet points for lists\n"
            "- Use paragraphs for detailed explanations\n\n"
            "IMPORTANT: Base your summary ONLY on the transcript content. "
            "Do not add external information or make assumptions."
        ),
        expected_output=(
            "A well-structured, comprehensive summary that includes:\n"
            "- Clear overview of the video topic\n"
            "- 4-6 key points from the content\n"
            "- Detailed insights (2-3 paragraphs)\n"
            "- 3-4 actionable takeaways\n"
            "Total length: 250-350 words"
        ),
        agent=summarizer_agent,
        context=[extract_task],
    )

    return Crew(
        agents=[extractor_agent, summarizer_agent],
        tasks=[extract_task, summarize_task],
        process=Process.sequential,
        verbose=False,
    )


# ================================================================================
# STREAMLIT UI
# ================================================================================
load_dotenv()

if "summary_text" not in st.session_state:
    st.session_state.summary_text = None
if "audio_path" not in st.session_state:
    st.session_state.audio_path = None
if "last_video_id" not in st.session_state:
    st.session_state.last_video_id = None

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at https://console.groq.com/keys. "
             "Kept only in this session, never written to disk.",
    )
    model_label = st.selectbox("Model", list(MODEL_OPTIONS.keys()))
    st.caption(
        "Tip: put `GROQ_API_KEY=your_key` in a `.env` file next to this "
        "script to skip entering it here every time."
    )

st.title("🎥 YouTube Video Summarizer")
st.caption("Paste a link, get a text summary and a narrated audio version — powered by Groq + gTTS.")

youtube_url = st.text_input(
    "YouTube URL",
    placeholder="https://www.youtube.com/watch?v=...",
)
run_clicked = st.button("Generate Summary", type="primary", use_container_width=True)

if run_clicked:
    if not api_key.strip():
        st.error("Please enter your Groq API key in the sidebar first.")
        st.stop()

    if not youtube_url.strip():
        st.error("Please paste a YouTube URL first.")
        st.stop()

    try:
        video_id = get_video_id(youtube_url.strip())
        if not validate_video_id(video_id):
            raise ValueError("That doesn't look like a valid YouTube video ID.")
    except ValueError as e:
        st.error(f"⚠️ {e}")
        st.stop()

    st.session_state.summary_text = None
    st.session_state.audio_path = None

    try:
        crew = get_crew(api_key.strip(), MODEL_OPTIONS[model_label])

        with st.status("Working on it...", expanded=True) as status:
            status.write("📄 Extracting transcript and summarizing with Groq...")
            result = crew.kickoff(inputs={"youtube_url": youtube_url.strip()})
            summary_text = str(result)

            if summary_text.strip().startswith("ERROR:"):
                status.update(label="Failed", state="error")
                st.error(summary_text)
                st.stop()

            status.write("🔊 Narrating the summary as audio...")
            audio_filename = f"summary_{video_id}_{uuid.uuid4().hex[:6]}.mp3"
            audio_path = os.path.join(AUDIO_DIR, audio_filename)
            generate_audio_summary(summary_text, audio_path)

            status.update(label="Done!", state="complete")

        st.session_state.summary_text = summary_text
        st.session_state.audio_path = audio_path
        st.session_state.last_video_id = video_id

    except Exception as e:
        st.error(f"❌ Something went wrong: {e}")

# --- Results ---
if st.session_state.summary_text:
    st.divider()

    if st.session_state.last_video_id:
        st.video(f"https://www.youtube.com/watch?v={st.session_state.last_video_id}")

    st.subheader("📝 Summary")
    st.markdown(st.session_state.summary_text)

    st.subheader("🔊 Listen to the summary")
    with open(st.session_state.audio_path, "rb") as f:
        audio_bytes = f.read()
    st.audio(audio_bytes, format="audio/mp3")
    st.download_button(
        "⬇️ Download MP3",
        data=audio_bytes,
        file_name="summary_audio.mp3",
        mime="audio/mpeg",
        use_container_width=True,
    )
