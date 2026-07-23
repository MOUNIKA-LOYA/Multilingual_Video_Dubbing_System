# AI Video Dubbing Studio - Complete Project Explanation

## 1) Project Purpose

This project converts an English-speaking input video into another language with:

1. speech transcription
2. translation
3. target-language speech generation
4. lip-sync video generation

It provides both:
- a CLI-style script (`dubwin3.py`) for direct hardcoded runs
- a Flask web app (`app.py`) connected to a frontend (`templates/` + `static/`)

---

## 2) High-Level Architecture

### Frontend
- `templates/index.html` - UI layout rendered by Flask
- `static/js/main.js` - upload + process workflow, API calls
- `static/css/style.css` - styling

### Backend
- `app.py` - Flask server, API endpoints, orchestration of full AI dubbing pipeline

### ML/Media Engine
- `Wav2Lip/` - lip-sync model + inference script and dependencies
- external tools/libraries:
  - FFmpeg
  - Whisper
  - Hugging Face `transformers` (NLLB-200)
  - Coqui TTS (XTTS v2)
  - Edge TTS (fallback for unsupported XTTS languages)

---

## 3) Current Folder-Level Design

- `app.py`  
  Main server and pipeline runner.

- `dubwin3.py`  
  Standalone script version (hardcoded paths).

- `templates/index.html`  
  Main web UI page.

- `static/js/main.js`  
  Frontend behavior:
  - uploads file
  - sends `/dub` request with selected target language
  - displays output video and download link

- `uploads/`  
  Stores uploaded source videos.

- `work/`  
  Per-job temporary/intermediate artifacts:
  - copied input video
  - extracted original audio
  - generated dubbed audio

- `outputs/`  
  Final dubbed output videos served to frontend.

- `Wav2Lip/`  
  External lip-sync repository and model inference code.

---

## 4) End-to-End Runtime Flow

## A. User Journey (Web)

1. Open app in browser (`/`)
2. Upload video
3. Select target language
4. Click **Start Dubbing**
5. Wait for processing
6. Preview dubbed result in browser
7. Download output file

## B. Technical Pipeline (Backend)

When `/dub` is called, backend does:

1. **Validate request**
   - checks `filename`
   - checks selected target language
   - confirms uploaded file exists

2. **Create job workspace**
   - creates unique `work/<job_id>/`
   - copies source upload into job folder

3. **Extract source audio (FFmpeg)**
   - converts to mono WAV, 16kHz (`audio_orig.wav`)

4. **Transcribe speech (Whisper)**
   - loads Whisper `base` model lazily
   - transcribes source audio
   - fails if transcript is empty

5. **Translate text (NLLB-200)**
   - maps source/target language into NLLB language codes
   - uses cached translator pipeline per `(src, tgt)` pair

6. **Synthesize dubbed speech**
   - if target language supported by XTTS: voice-clone with source speaker reference
   - else fallback to Edge TTS voice map, then convert mp3 -> wav 16kHz

7. **Generate lip-synced video (Wav2Lip)**
   - runs `Wav2Lip/inference.py` with:
     - checkpoint
     - source face video
     - dubbed audio
     - output path
   - runs with working directory set to `Wav2Lip/` (important for `temp/` internals)

8. **Post-check output integrity**
   - verifies output file exists and is not empty
   - returns success only if valid output exists

9. **Serve output**
   - frontend streams via `/video/<filename>`
   - downloads via `/download/<filename>`

---

## 5) API Contract

## `GET /`
- Returns rendered HTML page with language list.

## `POST /upload`
- Request: `multipart/form-data` with key `video`
- Response (success):
```json
{"success": true, "filename": "20260401_123456_abcd1234.mp4"}
```
- Response (error): validation details with `success: false`

## `POST /dub`
- Request JSON:
```json
{"filename": "...", "target_lang": "Hindi"}
```
- Response (success):
```json
{
  "success": true,
  "message": "Video dubbed successfully to Hindi.",
  "output_file": "dubbed_20260401_123456_abc123def4.mp4"
}
```
- Response (error):
```json
{"success": false, "error": "..."}
```

## `GET /status`
- Returns model cache/load state:
```json
{
  "models_loaded": true,
  "translator_cache_size": 2,
  "xtts_loaded": true
}
```

## `GET /video/<filename>`
- Streams generated output for inline playback.

## `GET /download/<filename>`
- Sends generated output as downloadable file attachment.

---

## 6) Language Handling

### UI Language Names -> Internal Codes
Managed by `LANG_NAME_TO_CODE` in `app.py`, e.g.:
- `English -> en`
- `Hindi -> hi`
- `French -> fr`
- ...

### Internal Codes -> NLLB Codes
Managed by `NLLB_MAP`, e.g.:
- `en -> eng_Latn`
- `hi -> hin_Deva`

### TTS Strategy
- `XTTS_LANGS`: languages supported by voice-cloning path
- For unsupported XTTS language, uses `EDGE_VOICE_MAP` fallback.

---

## 7) Model Loading and Caching Strategy

To reduce repeated startup cost:

- Whisper model is lazy-loaded once (`_whisper_model`)
- NLLB translators are cached by language pair (`_translator_cache`)
- XTTS model is lazy-loaded once (`_xtts_model`)

This improves performance for repeated dubbing requests in one server session.

---

## 8) Important Reliability Decisions Implemented

1. **Safe upload filenames**
   - uses `secure_filename` + generated unique names

2. **File type validation**
   - accepts only expected video extensions

3. **Explicit working directories**
   - Wav2Lip subprocess runs with `cwd=WAV2LIP_DIR`

4. **Output existence check**
   - prevents false success responses when generation fails silently

5. **Structured failure responses**
   - API returns `success: false` with clear error messages

---

## 9) Running the Project

## Prerequisites
- Python environment with required packages (`flask`, `whisper`, `transformers`, `TTS`, `edge_tts`, torch stack)
- FFmpeg installed and available in PATH
- Wav2Lip checkpoint at:
  - `Wav2Lip/checkpoints/wav2lip_gan.pth`

## Start Server
From project root:

```bash
python app.py
```

Then open:
- `http://127.0.0.1:5000`

---

## 10) Frontend Behavior Notes

- Lip-sync checkbox has been removed from UI and request payload.
- Current behavior always runs full dubbing + lip-sync flow.
- Progress bar is simulated client-side while backend processes synchronously.

---

## 11) Performance Considerations

- Pipeline is CPU-heavy if no GPU is used.
- Main expensive steps:
  1. Whisper transcription
  2. XTTS generation
  3. Wav2Lip inference
- For better throughput:
  - use GPU-enabled torch setup
  - reduce input video length/resolution
  - queue jobs if many users are expected

---

## 12) Known Limitations

1. Source language is currently fixed to English (`SRC_LANG = "en"`).
2. `/dub` is synchronous (request waits until full pipeline ends).
3. No job queue / async worker system yet.
4. No persistent DB; file-based workflow only.
5. No authentication/rate-limiting for public deployment.

---

## 13) Suggested Next Improvements

1. Split pipeline logic into separate module (shared by CLI + Flask).
2. Add background job execution with job IDs + polling endpoint.
3. Add per-step progress reporting from backend.
4. Add cleanup policy for old files in `uploads/`, `work/`, `outputs/`.
5. Add unit/integration tests for API routes and pipeline guards.
6. Containerize with Docker for reproducible deployment.

---

## 14) Quick Troubleshooting Guide

### Output video missing / 404 on `/video/...`
- Check backend logs for Wav2Lip/FFmpeg errors.
- Verify checkpoint path exists.
- Ensure process has write permission to `outputs/`.

### FFmpeg errors
- Confirm `ffmpeg` command works from terminal.
- Check input file codec support.

### Slow first run
- Expected due to first-time model loading/downloads.

### TTS issues for a language
- Confirm language maps in `LANG_NAME_TO_CODE`, `NLLB_MAP`, `XTTS_LANGS`.
- For unsupported XTTS language, verify Edge TTS fallback availability.

---

## 15) Summary

You now have a complete single-machine AI dubbing system where the frontend is fully integrated with backend processing.  
The backend handles media IO, AI inference, lip-sync generation, output serving, and error signaling in one coherent flow.

