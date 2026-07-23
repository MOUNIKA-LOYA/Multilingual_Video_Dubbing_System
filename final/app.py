import asyncio
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
WORK_DIR = BASE_DIR / "work"
WAV2LIP_DIR = BASE_DIR / "Wav2Lip"
WAV2LIP_INFERENCE = WAV2LIP_DIR / "inference.py"
WAV2LIP_CKPT = WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

SRC_LANG = "en"

LANG_NAME_TO_CODE = {
    "English": "en",
    "Hindi": "hi",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Telugu": "te",
    "Tamil": "ta",
    "Chinese": "zh",
    "Japanese": "ja",
    "Arabic": "ar",
    "Russian": "ru",
    "Korean": "ko",
    "Italian": "it",
    "Portuguese": "pt",
    "Turkish": "tr",
    "Bengali": "bn",
}

NLLB_MAP = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "hi": "hin_Deva",
    "te": "tel_Telu",
    "ta": "tam_Taml",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ar": "arb_Arab",
    "ru": "rus_Cyrl",
    "ko": "kor_Hang",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "tr": "tur_Latn",
    "bn": "ben_Beng",
}

XTTS_LANGS = {
    "en", "fr", "de", "es", "it", "pt", "pl", "tr",
    "ru", "nl", "cs", "ar", "zh", "ja", "ko", "hu",
}
XTTS_CODE = {"zh": "zh-cn"}

EDGE_VOICE_MAP = {
    "hi": "hi-IN-MadhurNeural",
    "te": "te-IN-MohanNeural",
    "ta": "ta-IN-ValluvarNeural",
    "bn": "bn-IN-BashkarNeural",
    "ur": "ur-PK-AsadNeural",
    "fr": "fr-FR-HenriNeural",
    "de": "de-DE-ConradNeural",
    "es": "es-ES-AlvaroNeural",
    "it": "it-IT-DiegoNeural",
    "pt": "pt-BR-AntonioNeural",
    "ru": "ru-RU-DmitryNeural",
    "ar": "ar-SA-HamedNeural",
    "zh": "zh-CN-YunxiNeural",
    "ja": "ja-JP-KeitaNeural",
    "ko": "ko-KR-InJoonNeural",
    "en": "en-US-ChristopherNeural",
}

_whisper_model = None
_translator_cache = {}
_xtts_model = None

app = Flask(__name__, template_folder="templates", static_folder="static")


def _load_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model("base")
    return _whisper_model


def _get_translator(src_lang: str, tgt_lang: str):
    key = (src_lang, tgt_lang)
    if key not in _translator_cache:
        from transformers import pipeline
        _translator_cache[key] = pipeline(
            "translation",
            model="facebook/nllb-200-distilled-600M",
            src_lang=NLLB_MAP[src_lang],
            tgt_lang=NLLB_MAP[tgt_lang],
            max_length=1024,
        )
    return _translator_cache[key]


def _load_xtts():
    global _xtts_model
    if _xtts_model is None:
        from TTS.api import TTS
        _xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        _xtts_model.to("cpu")
    return _xtts_model


def _run_ffmpeg(args):
    subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _synthesize_edge_tts(text: str, voice: str, output_mp3: Path):
    import edge_tts

    async def _run():
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(str(output_mp3))

    asyncio.run(_run())


def run_dub_job(input_video: Path, tgt_lang: str, output_video: Path, job_dir: Path):
    audio_orig = job_dir / "audio_orig.wav"
    audio_dubbed = job_dir / "audio_dubbed.wav"
    audio_mp3 = job_dir / "audio_dubbed.mp3"

    _run_ffmpeg([
        "ffmpeg", "-y", "-i", str(input_video), "-ar", "16000", "-ac", "1", "-vn", str(audio_orig)
    ])

    whisper_model = _load_whisper()
    transcript = whisper_model.transcribe(str(audio_orig), language=SRC_LANG)["text"].strip()
    if not transcript:
        raise RuntimeError("No speech was detected in the uploaded video.")

    translator = _get_translator(SRC_LANG, tgt_lang)
    translation = translator(transcript)[0]["translation_text"]
    if not translation:
        raise RuntimeError("Translation failed.")

    if tgt_lang in XTTS_LANGS:
        xtts = _load_xtts()
        xtts.tts_to_file(
            text=translation,
            speaker_wav=str(audio_orig),
            language=XTTS_CODE.get(tgt_lang, tgt_lang),
            file_path=str(audio_dubbed),
        )
    else:
        voice = EDGE_VOICE_MAP.get(tgt_lang, "en-US-ChristopherNeural")
        _synthesize_edge_tts(translation, voice, audio_mp3)
        _run_ffmpeg(["ffmpeg", "-y", "-i", str(audio_mp3), "-ar", "16000", str(audio_dubbed)])

    (WAV2LIP_DIR / "temp").mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            "inference.py",
            "--checkpoint_path",
            str(WAV2LIP_CKPT.resolve()),
            "--face",
            str(input_video),
            "--audio",
            str(audio_dubbed),
            "--outfile",
            str(output_video),
            "--wav2lip_batch_size",
            "4",
            "--face_det_batch_size",
            "1",
            "--resize_factor",
            "1",
            "--nosmooth",
            "--pads",
            "0",
            "20",
            "0",
            "0",
        ],
        check=True,
        cwd=str(WAV2LIP_DIR),
    )


@app.get("/")
def index():
    return render_template("index.html", languages=list(LANG_NAME_TO_CODE.keys()))


@app.post("/upload")
def upload_video():
    if "video" not in request.files:
        return jsonify({"success": False, "error": "No video file provided"}), 400

    file = request.files["video"]
    if not file or not file.filename:
        return jsonify({"success": False, "error": "Invalid file"}), 400

    safe_name = secure_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        return jsonify({"success": False, "error": "Unsupported file type"}), 400

    stored_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
    file.save(UPLOADS_DIR / stored_name)
    return jsonify({"success": True, "filename": stored_name})


@app.post("/dub")
def dub_video():
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    target_lang_name = data.get("target_lang", "English")

    if not filename:
        return jsonify({"success": False, "error": "Missing uploaded filename"}), 400

    tgt_lang = LANG_NAME_TO_CODE.get(target_lang_name)
    if not tgt_lang:
        return jsonify({"success": False, "error": "Unsupported target language"}), 400

    input_video = UPLOADS_DIR / filename
    if not input_video.exists():
        return jsonify({"success": False, "error": "Uploaded file not found"}), 404

    job_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:10]}"
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    input_copy = job_dir / f"input{input_video.suffix.lower()}"
    shutil.copy2(input_video, input_copy)

    output_name = f"dubbed_{job_id}.mp4"
    output_video = OUTPUTS_DIR / output_name

    try:
        run_dub_job(input_copy, tgt_lang, output_video, job_dir)
        if not output_video.exists() or output_video.stat().st_size == 0:
            raise RuntimeError("Dubbed output was not generated. Check Wav2Lip/FFmpeg logs.")
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500

    return jsonify(
        {
            "success": True,
            "message": f"Video dubbed successfully to {target_lang_name}.",
            "output_file": output_name,
        }
    )


@app.get("/status")
def status():
    return jsonify(
        {
            "models_loaded": _whisper_model is not None,
            "translator_cache_size": len(_translator_cache),
            "xtts_loaded": _xtts_model is not None,
        }
    )


@app.get("/video/<path:filename>")
def video_file(filename: str):
    return send_from_directory(OUTPUTS_DIR, filename)


@app.get("/download/<path:filename>")
def download_file(filename: str):
    return send_from_directory(OUTPUTS_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
