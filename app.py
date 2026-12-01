import logging
import os
from flask import Flask, render_template, request, jsonify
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


# Define the route for processing messages
@app.route('/process-message', methods=['POST'])
def process_message_route():
    data = request.get_json(silent=True) or {}
    user_message = (data.get('userMessage') or '').strip()  # Extract the user's message from the request
    if not user_message:
        return jsonify({"botResponse": "Type a question before sending."}), 400

    try:
        bot_response = worker.process_prompt(user_message)  # Process the user's message using the worker module
    except Exception:
        app.logger.exception("process_prompt failed")
        return jsonify({"botResponse": "The model didn't answer. Check that the Ollama service is running, then try again."}), 502

    # Return the bot's response as JSON
    return jsonify({"botResponse": bot_response}), 200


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

    # Define the path where the file will be saved (secure_filename blocks "../" paths)
    file_path = os.path.join(UPLOAD_DIR, filename)
    file.save(file_path)  # Save the file

    try:
        worker.process_document(file_path)  # Process the document using the worker module
    except Exception:
        app.logger.exception("process_document failed")
        return jsonify({"botResponse": "This PDF couldn't be read. It may be scanned images or password-protected."}), 422

    # Return a success message as JSON
    return jsonify({
        "botResponse": f"Read {filename}. Ask me anything about it.",
        "filename": filename,
    }), 200


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"botResponse": "That file is over 50 MB. Choose a smaller PDF."}), 413


# Run the Flask app (local dev only; the container runs gunicorn)
if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=8000, host='0.0.0.0')
