# worker.py

import os
import requests

from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams
from ibm_watson_machine_learning.foundation_models.utils.enums import DecodingMethods

# -----------------------------
# Watsonx LLM (Render-friendly)
# -----------------------------
PROJECT_ID = os.environ.get("WATSONX_PROJECT_ID")
API_KEY = os.environ.get("WATSONX_APIKEY")

credentials = {
    "url": os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
    "apikey": API_KEY,
}

if not PROJECT_ID or not API_KEY:
    raise RuntimeError(
        "Missing Watsonx credentials. Set env vars: WATSONX_PROJECT_ID and WATSONX_APIKEY "
        "(optional: WATSONX_URL)."
    )

# Model to use for inferencing
model_id = os.environ.get("WATSONX_MODEL_ID", "mistralai/mistral-medium-2505")

# Generation parameters
parameters = {
    GenParams.DECODING_METHOD: DecodingMethods.GREEDY,
    GenParams.MIN_NEW_TOKENS: 1,
    GenParams.MAX_NEW_TOKENS: 1024,
}

# Create Watsonx model client
model = Model(
    model_id=model_id,
    params=parameters,
    credentials=credentials,
    project_id=PROJECT_ID,
)

# --------------------------------------
# Lab-only STT/TTS (won't work publicly)
# Keep for local/lab use; do not call on Render
# --------------------------------------
SN_WATSON_STT_BASE_URL = os.environ.get("SN_WATSON_STT_BASE_URL", "https://sn-watson-stt.labs.skills.network")
SN_WATSON_TTS_BASE_URL = os.environ.get("SN_WATSON_TTS_BASE_URL", "https://sn-watson-tts.labs.skills.network")


def speech_to_text(audio_binary: bytes) -> str:
    api_url = f"{SN_WATSON_STT_BASE_URL}/speech-to-text/api/v1/recognize"
    params = {"model": "en-US_Multimedia"}

    response = requests.post(api_url, params=params, data=audio_binary, timeout=60)
    response.raise_for_status()
    payload = response.json()

    if payload.get("results"):
        return payload["results"][0]["alternatives"][0]["transcript"]

    return ""


def text_to_speech(text: str, voice: str = "") -> bytes:
    api_url = f"{SN_WATSON_TTS_BASE_URL}/text-to-speech/api/v1/synthesize?output=output_text.wav"

    if voice and voice != "default":
        api_url += f"&voice={voice}"

    headers = {"Accept": "audio/wav", "Content-Type": "application/json"}
    json_data = {"text": text}

    response = requests.post(api_url, headers=headers, json=json_data, timeout=60)
    response.raise_for_status()
    return response.content


# -----------------------------
# Watsonx translation function
# -----------------------------
def watsonx_process_message(user_message: str) -> str:
    prompt = f"""
Translate the following English sentence into Spanish.
Reply ONLY with the translation, no explanations, no formatting, no extra text.

English: {user_message}
Spanish:
""".strip()

    response_text = model.generate_text(prompt=prompt)
    return (response_text or "").strip()