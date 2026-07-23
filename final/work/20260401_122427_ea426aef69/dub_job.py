import os, sys, subprocess, asyncio

# ── CONFIG — change these 3 lines only ────────────────────
SRC_LANG    = "en"
TGT_LANG    = "en"
INPUT_VIDEO = r"C:\Users\HP\Downloads\final\work\20260401_122427_ea426aef69\input.mp4"
# ──────────────────────────────────────────────────────────

AUDIO_ORIG   = r"C:\Users\HP\Downloads\final\work\20260401_122427_ea426aef69\audio_orig.wav"
AUDIO_DUBBED = r"C:\Users\HP\Downloads\final\work\20260401_122427_ea426aef69\audio_dubbed.wav"
AUDIO_MP3    = r"C:\Users\HP\Downloads\final\work\20260401_122427_ea426aef69\audio_dubbed.mp3"
OUTPUT_VIDEO = r"C:\Users\HP\Downloads\final\work\20260401_122427_ea426aef69\dubbed_output.mp4"

NLLB_MAP = {
    "en":"eng_Latn","fr":"fra_Latn","de":"deu_Latn","es":"spa_Latn",
    "hi":"hin_Deva","te":"tel_Telu","ta":"tam_Taml","zh":"zho_Hans",
    "ja":"jpn_Jpan","ar":"arb_Arab","ru":"rus_Cyrl","ko":"kor_Hang",
    "it":"ita_Latn","pt":"por_Latn","tr":"tur_Latn","bn":"ben_Beng",
}
XTTS_LANGS = {"en","fr","de","es","it","pt","pl","tr","ru","nl","cs","ar","zh","ja","ko","hu"}
XTTS_CODE  = {"zh":"zh-cn"}

# edge-tts male voice map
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

# ── 1. Extract audio ───────────────────────────────────────
print("\n[1/5] Extracting audio...")
os.system(f'ffmpeg -y -i "{INPUT_VIDEO}" -ar 16000 -ac 1 -vn "{AUDIO_ORIG}"')

# ── 2. Transcribe ──────────────────────────────────────────
print("\n[2/5] Transcribing...")
import whisper
wmodel = whisper.load_model("base")
result = wmodel.transcribe(AUDIO_ORIG, language=SRC_LANG)
transcript = result["text"].strip()
print(f"  → {transcript[:120]}")

# ── 3. Translate ───────────────────────────────────────────
print("\n[3/5] Translating with NLLB-200...")
from transformers import pipeline
translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    src_lang=NLLB_MAP[SRC_LANG],
    tgt_lang=NLLB_MAP[TGT_LANG],
    max_length=1024,
)
translation = translator(transcript)[0]["translation_text"]
print(f"  → {translation[:120]}")

# ── 4. Voice TTS ───────────────────────────────────────────
print("\n[4/5] Generating voice...")

if TGT_LANG in XTTS_LANGS:
    # Voice cloning with XTTS (supported languages only)
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    tts.to("cpu")
    tts.tts_to_file(
        text=translation,
        speaker_wav=AUDIO_ORIG,
        language=XTTS_CODE.get(TGT_LANG, TGT_LANG),
        file_path=AUDIO_DUBBED,
    )
    print("  → Voice cloned with XTTS!")

else:
    # edge-tts fallback — natural male voice
    import edge_tts
    voice = EDGE_VOICE_MAP.get(TGT_LANG, "en-US-ChristopherNeural")
    print(f"  {TGT_LANG} not in XTTS — using edge-tts ({voice})")

    async def synthesise():
        communicate = edge_tts.Communicate(translation, voice)
        await communicate.save(AUDIO_MP3)

    asyncio.run(synthesise())
    os.system(f'ffmpeg -y -i "{AUDIO_MP3}" -ar 16000 "{AUDIO_DUBBED}"')
    print("  → edge-tts audio generated!")

# ── 5. Lip sync ────────────────────────────────────────────
print("\n[5/5] Running Wav2Lip lip sync (slow on CPU, please wait)...")

# Ensure temp folder exists inside Wav2Lip directory
os.makedirs(r"Wav2Lip\\temp", exist_ok=True)

subprocess.run([
    sys.executable, "Wav2Lip/inference.py",
    "--checkpoint_path", "Wav2Lip/checkpoints/wav2lip_gan.pth",
    "--face", INPUT_VIDEO,
    "--audio", AUDIO_DUBBED,
    "--outfile", OUTPUT_VIDEO,
    "--wav2lip_batch_size", "4",
    "--face_det_batch_size", "1",
    "--resize_factor", "1",
    "--nosmooth",
    "--pads", "0", "20", "0", "0",   # ← add bottom padding to include chin
], check=True)

print(f"\n✓ Done! Output saved to: {OUTPUT_VIDEO}")