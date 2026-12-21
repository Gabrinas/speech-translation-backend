
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uuid
import os
import torch
import soundfile as sf
import librosa

from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import VitsModel, AutoTokenizer as TTS_Tokenizer

os.environ["FASTAPI_TELEMETRY_DISABLED"] = "1"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Whisper CPU mode (fastest)
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

# NLLB translation
model_name = "facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cpu")

SRC_LANG = "eng_Latn"
TGT_LANG = "yor_Latn"

# Yoruba TTS
tts_model = VitsModel.from_pretrained("facebook/mms-tts-yor").to("cpu")
tts_tokenizer = TTS_Tokenizer.from_pretrained("facebook/mms-tts-yor")


def normalize_audio(input_path, output_path):
    audio, sr = librosa.load(input_path, sr=16000, mono=True)
    sf.write(output_path, audio, 16000, subtype="PCM_16")


@app.post("/s2st")
async def s2st(request: Request, file: UploadFile = File(None)):
    raw_file = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}.wav")
    with open(raw_file, "wb") as f:
        f.write(await file.read())

    norm_file = os.path.join(UPLOAD_DIR, f"norm_{uuid.uuid4()}.wav")
    normalize_audio(raw_file, norm_file)

    # ASR
    segments, info = whisper_model.transcribe(norm_file)
    english_text = " ".join([seg.text for seg in segments]).strip()

    # MT
    tokenizer.src_lang = SRC_LANG
    encoded = tokenizer(english_text, return_tensors="pt")
    forced_bos = tokenizer.convert_tokens_to_ids(TGT_LANG)

    translated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=forced_bos,
        max_length=256,
        num_beams=4
    )

    yoruba_text = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]

    # TTS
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


@app.get("/download/{filename}")
def download_audio(filename: str):
    file_path = os.path.join(UPLOAD_DIR, filename)
    return FileResponse(file_path, media_type="audio/wav", filename=filename)

