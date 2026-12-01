import json
import logging
import os
import uuid
from flask import Flask, Response, render_template, request, jsonify, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename
import worker  # Import the worker module

# Writable folder for uploaded PDFs (the container runs as a non-root user)
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize Flask app and CORS
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit
cors = CORS(app, resources={r"/*": {"origins": "*"}})
app.logger.setLevel(logging.ERROR)


# Define the route for the index page
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')  # Render the index.html template


MODEL_DOWN = "The model didn't answer. Check that the Ollama service is running, then try again."


def _question():
    """The question and which document it's about (docId; omitted = latest upload)."""
    data = request.get_json(silent=True) or {}
    return (data.get('userMessage') or '').strip(), (data.get('docId') or None)


# All loaded documents with their conversations, oldest first
@app.route('/documents', methods=['GET'])
def documents_route():
    return jsonify({"documents": worker.list_documents()}), 200


# Answer a question in one response: {"botResponse": str, "sources": [{"page", "snippet"}]}
@app.route('/process-message', methods=['POST'])
def process_message_route():
    user_message, doc_id = _question()
    if not user_message:
        return jsonify({"botResponse": "Type a question before sending.", "sources": []}), 400

    try:
        result = worker.process_prompt(user_message, doc_id)
    except Exception:
        app.logger.exception("process_prompt failed")
        return jsonify({"botResponse": MODEL_DOWN, "sources": []}), 502

    return jsonify({"botResponse": result["answer"], "sources": result["sources"]}), 200


# Answer a question as it's generated: newline-delimited JSON events
# {"type": "sources"|"token"|"done"|"error", ...} (see worker.stream_answer)
@app.route('/process-message-stream', methods=['POST'])
def process_message_stream_route():
    user_message, doc_id = _question()
    if not user_message:
        return jsonify({"botResponse": "Type a question before sending."}), 400

    def events():
        try:
            for event in worker.stream_answer(user_message, doc_id):
                yield json.dumps(event) + "\n"
        except Exception:
            app.logger.exception("stream_answer failed")
            yield json.dumps({"type": "error", "text": MODEL_DOWN}) + "\n"

    return Response(
        stream_with_context(events()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Define the route for processing documents
@app.route('/process-document', methods=['POST'])
def process_document_route():
    # Check if a file was uploaded
    file = request.files.get('file')
    if file is None or not file.filename:
        return jsonify({"botResponse": "No file was received. Choose a PDF and try again."}), 400

    filename = secure_filename(file.filename) or "upload.pdf"
    if not filename.lower().endswith('.pdf'):
        return jsonify({"botResponse": "Only PDF files can be read. Choose a .pdf file."}), 400

    # secure_filename blocks "../" paths; the random prefix keeps same-named uploads apart
    file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:8]}-{filename}")
    file.save(file_path)

    try:
        doc = worker.process_document(file_path, name=filename)
    except Exception:
        app.logger.exception("process_document failed")
        return jsonify({"botResponse": "This PDF couldn't be read. It may be scanned images or password-protected."}), 422

    # The new document is added alongside earlier ones; questions pick one by docId
    return jsonify({
        "botResponse": f"Read {filename}. Ask me anything about it.",
        "filename": filename,
        "docId": doc["id"],
        "pages": doc["pages"],
    }), 200


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"botResponse": "That file is over 50 MB. Choose a smaller PDF."}), 413


# Run the Flask app (local dev only; the container runs gunicorn)
if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=8000, host='0.0.0.0')
