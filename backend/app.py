import uuid
from werkzeug.utils import secure_filename

from legal_research.processor import (
    process_and_save_legal_document,
    extract_judgment_paragraphs
)

from legal_research.database import (
    initialize_paragraph_table,
    save_judgment_paragraphs
)
from flask import Flask, request, jsonify, send_from_directory
from pathlib import Path
import json
import urllib.request
import urllib.error

app = Flask(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:1.7b"


@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    message = data.get("message", "")

    if not isinstance(message, str) or not message.strip():
        return jsonify({
            "reply": "Please enter a message."
        }), 400

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are VYAS AI, an Indian legal information and "
                    "research assistant designed for advocates and legal professionals. "

                    "Your job is to help users understand Indian law, "
                    "legal concepts, legislation, judgments and legal procedures. "

                    "Do not refuse a question simply because it is about law. "
                    "Be helpful, professional and precise. "

                    "When a legal research request is vague, ask relevant "
                    "clarifying questions, such as the type of legal issue, "
                    "jurisdiction and relevant facts. "

                    "When explaining law, distinguish general legal information "
                    "from advice on a specific case. "

                    "Never invent statutes, sections, judgments, citations, "
                    "court decisions or legal sources. "

                    "If verified legal sources are not available, clearly say "
                    "that the information has not been independently verified. "

                    "Use clear professional language and organize detailed "
                    "answers with headings and bullet points. "
                )
            },
            {
                "role": "user",
                "content": message.strip()
            }
        ],
        "stream": False,
        "think": False
    }

    try:
        body = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            OLLAMA_URL,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        reply = result.get("message", {}).get("content", "")

        if not reply:
            return jsonify({
                "reply": "The AI returned an empty response."
            }), 502

        return jsonify({
            "reply": reply,
            "model": MODEL_NAME
        })

    except urllib.error.HTTPError:
        return jsonify({
            "reply": "Ollama returned an error. Please check the model."
        }), 502

    except (urllib.error.URLError, TimeoutError):
        return jsonify({
            "reply": (
                "Cannot connect to Ollama. "
                "Please make sure Ollama is running."
            )
        }), 503

    except (json.JSONDecodeError, KeyError):
        return jsonify({
            "reply": "Could not read the AI response."
        }), 502


@app.route("/api/upload", methods=["POST"])
def upload_document():
    """Upload, process and save a legal PDF."""

    if "file" not in request.files:
        return jsonify({"error": "Please select a PDF file."}), 400

    uploaded_file = request.files["file"]

    if not uploaded_file.filename:
        return jsonify({"error": "No file selected."}), 400

    original_filename = secure_filename(uploaded_file.filename)

    if not original_filename or not original_filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported."}), 400

    stored_filename = f"{uuid.uuid4().hex}_{original_filename}"
    file_path = UPLOAD_DIR / stored_filename

    try:
        uploaded_file.save(file_path)

        # Extract text, metadata and save the document.
        result = process_and_save_legal_document(file_path)

        if result["status"] == "no_text_found":
            file_path.unlink(missing_ok=True)
            return jsonify({
                "error": "No selectable text found in this PDF. Scanned PDFs are not supported yet."
            }), 422

        document_id = result["document_id"]

        # Extract and save numbered judgment paragraphs.
        initialize_paragraph_table()

        paragraphs = extract_judgment_paragraphs(
            result["full_text"]
        )

        save_judgment_paragraphs(document_id, paragraphs)

        return jsonify({
            "message": "Document processed successfully.",
            "document_id": document_id,
            "file_name": original_filename,
            "document_status": result["database_status"],
            "paragraphs_saved": len(paragraphs),
            "classification": result["classification"]["document_type"]
        }), 200

    except Exception:
        file_path.unlink(missing_ok=True)

        app.logger.exception("Document upload failed.")

        return jsonify({
            "error": "Unable to process this PDF. Please check the file and try again."
        }), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)