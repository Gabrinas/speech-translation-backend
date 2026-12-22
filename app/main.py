import os
import uuid
import torch
import soundfile as sf
import librosa

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import VitsModel, AutoTokenizer as TTS_Tokenizer


# Disable FastAPI telemetry (optional)
os.environ["FASTAPI_TELEMETRY_DISABLED"] = "1"

app = FastAPI()

# CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# -----------------------------
# LAZY MODEL LOADING (Railway-safe)
# -----------------------------
whisper_model = None
tokenizer = None
model = None
tts_model = None
tts_tokenizer = None

SRC_LANG = "eng_Latn"
TGT_LANG = "yor_Latn"


def load_models():
    """Load heavy ML models lazily to avoid Railway startup crashes."""
    global whisper_model, tokenizer, model, tts_model, tts_tokenizer

    if whisper_model is None:
        whisper_model = WhisperModel(
            "small",
            device="cpu",
            compute_type="int8"
        )

    if tokenizer is None:
        model_name = "facebook/nllb-200-distilled-600M"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cpu")

    if tts_model is None:
        tts_model = VitsModel.from_pretrained("facebook/mms-tts-yor").to("cpu")
        tts_tokenizer = TTS_Tokenizer.from_pretrained("facebook/mms-tts-yor")


# -----------------------------
# AUDIO NORMALIZATION
# -----------------------------
def normalize_audio(input_path, output_path):
    audio, sr = librosa.load(input_path, sr=16000, mono=True)
    sf.write(output_path, audio, 16000, subtype="PCM_16")


# -----------------------------
# SPEECH → TEXT → TRANSLATION → TTS
# -----------------------------
@app.post("/s2st")
async def s2st(request: Request, file: UploadFile = File(None)):
    load_models()  # IMPORTANT for Railway

    # Save raw upload
    raw_file = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}.wav")
    with open(raw_file, "wb") as f:
        f.write(await file.read())

    # Normalize audio
    norm_file = os.path.join(UPLOAD_DIR, f"norm_{uuid.uuid4()}.wav")
    normalize_audio(raw_file, norm_file)

    # -----------------------------
    # ASR (Whisper)
    # -----------------------------
    segments, info = whisper_model.transcribe(norm_file)
    english_text = " ".join([seg.text for seg in segments]).strip()

    # -----------------------------
    # MT (NLLB)
    # -----------------------------
    tokenizer.src_lang = SRC_LANG
    encoded = tokenizer(english_text, return_tensors="pt")
    forced_bos = tokenizer.convert_tokens_to_ids(TGT_LANG)

    translated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=forced_bos,
        max_length=256,
        num_beams=4
    )

    yoruba_text = tokenizer.batch_decode(
        translated_tokens,
        skip_special_tokens=True
    )[0]

    # -----------------------------
    # TTS (MMS-TTS Yoruba)
    # -----------------------------
    tts_inputs = tts_tokenizer(yoruba_text, return_tensors="pt")
    with torch.no_grad():
        audio = tts_model(**tts_inputs).waveform

    output_file = os.path.join(UPLOAD_DIR, f"yoruba_{uuid.uuid4()}.wav")
    sf.write(output_file, audio.squeeze().numpy(), 16000)

    return {
        "download_url": str(request.url_for("download_audio", filename=os.path.basename(output_file))),
        "english_audio_url": str(request.url_for("download_audio", filename=os.path.basename(norm_file))),
        "asr_text": english_text,
        "mt_text": yoruba_text
    }


# -----------------------------
# FILE DOWNLOAD ENDPOINT
# -----------------------------
@app.get("/download/{filename}")
def download_audio(filename: str):
    file_path = os.path.join(UPLOAD_DIR, filename)
    return FileResponse(file_path, media_type="audio/wav", filename=filename)


# -----------------------------
# UVICORN ENTRY POINT (Railway)
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
