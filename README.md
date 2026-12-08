# ChordFlow

Responsive Russian web-app starter for an AI guitar companion.

## Included
- Responsive interface and installable-PWA basics.
- Local audio selection and playback.
- Paste/edit chord-and-lyric lines, parse chord labels, highlight current line and auto-scroll.
- Microphone permission and a **basic experimental chroma/FFT chord estimator** running in the browser. It works best with a clean, isolated guitar signal; it is not reliable for full mixes, noisy rooms, complex voicings or every inversion.
- FastAPI endpoint that can transcribe an uploaded audio file using the current OpenAI `gpt-transcribe` model. API key stays on the server.

## Run locally
Python 3.10+.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Set the server-side API key:
```bash
# macOS/Linux
export OPENAI_API_KEY="your_key"
# Windows PowerShell
$env:OPENAI_API_KEY="your_key"
```

Start the full app from the project root:
```bash
uvicorn server.main:app --reload --port 8000
```
Open `http://localhost:8000`. The FastAPI server serves both the web interface and `/api/analyze` on the same origin. Microphone access requires HTTPS or localhost.

## API
- `GET /api/health`
- `POST /api/analyze` multipart field `file` (max 25 MB; supported audio formats; returns transcription text).

## Important product gaps before public launch
1. The transcription endpoint returns text, not verified lyric line timestamps. Karaoke-style following needs forced alignment against the correct user-provided/licensed lyrics or a dedicated alignment provider.
2. Chord-chart lookup must use a licensed/authorized provider or user-supplied chart. Search results should show source and attribution. Do not scrape or redistribute copyrighted lyric/tab content without permission.
3. The browser chord estimator is a signal-processing demo, not production-grade polyphonic guitar recognition. For a dependable product, use an audio ML model, guitar-specific datasets, confidence thresholds and manual correction.
4. To follow the player's position in the song, combine expected chord sequence, audio fingerprint/section alignment and confidence scoring. A raw chord label alone is ambiguous when chords repeat.
5. Before deployment add authentication, rate limiting, storage retention/deletion controls, secure upload scanning, error monitoring, privacy consent and cost limits.

The repository is a runnable starter, not a fully hosted commercial service. Live cloud operation requires an API key, deployment and authorized chord/lyrics data.
