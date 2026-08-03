# YouTube Video Summarizer (Groq + Streamlit + Audio Narration)

Paste a YouTube link, watch an AI pipeline turn it into a clean text summary, and listen to that summary narrated as an MP3 — all from a simple web UI.

Built with [CrewAI](https://docs.crewai.com) (two agents: transcript extractor + summarizer), running on **Groq's** fast LLM inference, with a **Streamlit** front end and **gTTS** for narration.

## Features

- 🎥 Works with any public YouTube video that has captions (auto-generated is fine)
- ⚡ Runs on Groq's LPU inference — free tier, no credit card required
- 🖥️ Simple Streamlit GUI — paste a link, click a button, get results
- 📝 Structured summary (overview, key points, insights, takeaways) rendered as formatted text
- 🔊 Narrated audio version with an in-browser player and a download button
- 📓 A Jupyter notebook version is also included, if you'd rather run it there

## Project structure

```
your-project-folder/
├── streamlit_app.py                      # the GUI app — run this
├── youtube_summarizer_groq_audio.ipynb   # optional notebook version of the same pipeline
├── requirements.txt                      # Python dependencies
├── .env.example                          # template for your API key
├── .env                                  # you create this — holds your real key (never commit it)
├── .gitignore
└── README.md
```

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10 – 3.13 | Required by CrewAI |
| A free Groq API key | Get one at [console.groq.com/keys](https://console.groq.com/keys) |
| Internet access | Needed at runtime for the YouTube transcript, Groq API, and gTTS calls |
| Git (optional) | Only needed if you're cloning this repo |

---

## 1. Get the code

```bash
git clone https://github.com/Navin45Angel/CrewAI_2.0-Youtube-Summary.git
cd CrewAI_2.0-Youtube-Summary
```

## 2. Install Python

Skip this step if `python --version` (or `python3 --version`) already prints 3.10–3.13.

- **Windows:** Download from [python.org/downloads](https://www.python.org/downloads/). During install, check **"Add python.exe to PATH"**.
- **macOS:** `brew install python@3.12` (via [Homebrew](https://brew.sh)), or download from [python.org](https://www.python.org/downloads/macos/).
- **Linux (Debian/Ubuntu):** `sudo apt update && sudo apt install python3 python3-venv python3-pip`

## 3. Create a virtual environment

A virtual environment keeps this project's packages separate from the rest of your system.

**Windows — Command Prompt**
```cmd
python -m venv venv
venv\Scripts\activate
```

**Windows — PowerShell**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```
> If PowerShell blocks the script with an execution-policy error, run this once first: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

You'll know it worked when your terminal prompt shows `(venv)` at the start of the line. Do this every time you come back to work on the project, before installing or running anything.

## 4. Install dependencies

With the virtual environment active:

```bash
pip install -r requirements.txt
```

This installs `streamlit`, `crewai` (with the `tools` and `litellm` extras — `litellm` is required for CrewAI to talk to Groq, since Groq isn't one of its "native" providers), `youtube-transcript-api`, `python-dotenv`, `gtts`, and Jupyter's `notebook` package (for the optional notebook version).

> **macOS/Linux zsh users:** if you ever type a package name with brackets directly into the terminal (e.g. `pip install crewai[tools]`), zsh will error with `no matches found`. This doesn't affect `pip install -r requirements.txt`, since pip reads the file directly — just something to know if you install packages manually later. The fix if you do: quote it, `pip install "crewai[tools]"`.

## 5. Get a Groq API key

1. Sign up at [console.groq.com](https://console.groq.com)
2. Go to **API Keys** → **Create API Key**
3. Copy the key (starts with `gsk_...`)

## 6. Set up your `.env` file

Copy the template and fill in your key:

**Windows (Command Prompt)**
```cmd
copy .env.example .env
```

**macOS/Linux**
```bash
cp .env.example .env
```

Then open `.env` in a plain text editor (VS Code, nano, etc. — **not** Notepad, see warning below) and set:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

> **Windows/Notepad warning:** Notepad often saves this as `.env.txt` instead of `.env`, because it hides the real extension. Rename it or, if you must use Notepad, use **File → Save As**, set "Save as type" to **All Files**, type `.env` (with the leading dot), and choose **UTF-8** (not "UTF-8 with BOM") encoding.
>
> The `.env` file must sit in the same folder as `streamlit_app.py`, contain no quotes around the key, and have no extra spaces around the `=`.
>
> This step is optional if you'd rather paste your key directly into the app's sidebar each time you run it (see below) — but `.env` saves you from retyping it.

## 7. Run the app

```bash
streamlit run streamlit_app.py
```

This opens `http://localhost:8501` in your browser automatically. If it doesn't, open that URL manually.

## 8. Use it

1. If you didn't set up `.env`, paste your Groq API key into the **sidebar**.
2. Paste a YouTube URL into the main input box. The video needs captions/subtitles enabled — auto-generated captions work fine.
3. Click **Generate Summary** and wait — you'll see live progress ("Extracting transcript..." → "Narrating...").
4. When it finishes, you'll see the embedded video, the formatted text summary, and an audio player with a **Download MP3** button.

---

## Optional: run the Jupyter notebook version instead

The same pipeline is also available as `youtube_summarizer_groq_audio.ipynb`, if you'd rather work in a notebook:

```bash
jupyter notebook
```

Open the `.ipynb` file, set the `youtube_url` variable in the last cell, and run **Kernel → Restart Kernel and Run All Cells**. The summary prints in the last cell and `summary_audio.mp3` is saved alongside the notebook.

---

## How it works

```
YouTube URL (pasted in Streamlit)
     │
     ▼
[Transcript Extractor Agent] ── uses youtube-transcript-api
     │  (full transcript)
     ▼
[Content Summarizer Agent] ── uses Groq (openai/gpt-oss-120b or -20b)
     │  (structured text summary)
     ▼
[generate_audio_summary()] ── uses gTTS
     │
     ▼
Streamlit page: video embed + summary text + audio player/download
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Sidebar error: "Please enter your Groq API key" | Paste your key into the sidebar field, or set `GROQ_API_KEY` in `.env` and restart the app. |
| `ImportError: ... LiteLLM fallback package is not installed` | Run `pip install "crewai[litellm]"` (already in `requirements.txt` — reinstall with `pip install -r requirements.txt` if you hit this). |
| `litellm.BadRequestError: GroqException ... property 'cache_breakpoint' is unsupported` | Known upstream CrewAI bug ([crewAIInc/crewAI#5886](https://github.com/crewAIInc/crewAI/issues/5886)). Already patched at the top of `streamlit_app.py` — make sure that block hasn't been deleted. |
| `ModuleNotFoundError: No module named 'streamlit'` (or `crewai`, etc.) | Your virtual environment isn't activated. Reactivate it (step 3) before running `streamlit run`. |
| Transcript extraction fails / summary says "no captions" | That video doesn't have captions available. Try a different video. |
| gTTS / audio generation fails with a network-ish error | gTTS calls Google's public Translate endpoint, not an official API, so it can occasionally rate-limit. Try `pip install --upgrade gtts` and click **Generate Summary** again. |
| Port `8501` already in use | Another Streamlit app is running. Either stop it, or run this one on a different port: `streamlit run streamlit_app.py --server.port 8502`. |
| Browser doesn't open automatically | Just open `http://localhost:8501` manually. |

## Notes for contributors

Keep these out of version control — `.gitignore` already covers them:

```
venv/
.env
__pycache__/
.ipynb_checkpoints/
*.mp3
```

## Credits

Built on a CrewAI + Gemini starter notebook originally from [Labellerr](https://www.labellerr.com), adapted here to run on Groq's inference API, with a Streamlit GUI and gTTS narration added on top.
