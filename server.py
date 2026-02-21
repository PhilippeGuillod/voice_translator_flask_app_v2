import json
from flask import Flask, request
from flask_cors import CORS
import os

from worker import watsonx_process_message  # keep only watsonx for Render

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

@app.route("/process-message", methods=["POST"])
def process_message_route():
    data = request.get_json(force=True)
    user_message = data.get("userMessage", "")
    voice = data.get("voice", "default")  # kept for compatibility, not used

    watsonx_response_text = watsonx_process_message(user_message)

    # Clean the response to remove any empty lines
    watsonx_response_text = os.linesep.join([s for s in watsonx_response_text.splitlines() if s])

    # Text-only response (public deployment friendly)
    response = app.response_class(
        response=json.dumps({
            "watsonxResponseText": watsonx_response_text,
            "watsonxResponseSpeech": ""  # empty for now
        }),
        status=200,
        mimetype="application/json",
    )
    return response

@app.route("/health", methods=["GET"])
def health():
    return "ok", 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(port=port, host="0.0.0.0")