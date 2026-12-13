import os
import uuid
import csv
import json
import re
from datetime import datetime, date

from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

from document_engine import (
    extract_text_from_pdf,
    extract_text_from_image,
    get_document_text
)

from ai_engine import (
    analyze_document,
    answer_question,
    extract_scholarship_requirements,
    evaluate_dynamic_eligibility
)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DATA_FOLDER = os.path.join(BASE_DIR, "data")
DOC_FOLDER = os.path.join(DATA_FOLDER, "documents")

app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

for folder in (UPLOAD_FOLDER, DATA_FOLDER, DOC_FOLDER):
    os.makedirs(folder, exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png"}
DOCUMENT_STORE = {}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def valid_doc_id(doc_id):
    return bool(
        doc_id
        and len(doc_id) == 32
        and all(char in "0123456789abcdef" for char in doc_id.lower())
    )


def save_doc(doc):
    path = os.path.join(DOC_FOLDER, doc["id"] + ".json")
    temp_path = path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(doc, file, ensure_ascii=False, indent=2)

    os.replace(temp_path, path)


def get_doc(doc_id):
    if not valid_doc_id(doc_id):
        return None

    if doc_id in DOCUMENT_STORE:
        return DOCUMENT_STORE[doc_id]

    path = os.path.join(DOC_FOLDER, doc_id + ".json")

    if not os.path.isfile(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            doc = json.load(file)

        DOCUMENT_STORE[doc_id] = doc
        return doc

    except (OSError, json.JSONDecodeError):
        app.logger.exception("Document loading failed")
        return None


def parse_deadline_date(value):
    if not value:
        return None

    value = str(value).strip()

    formats = [
        "%d.%m.%Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%d.%m.%y",
        "%d/%m/%y"
    ]

    for fmt in formats:
        try:
            parsed = datetime.strptime(value, fmt).date()

            if parsed.year < 2000:
                parsed = parsed.replace(year=parsed.year + 2000)

            return parsed

        except ValueError:
            continue

    return None


def extract_deadline(document_text, requirements_data=None):

    text = re.sub(r"\s+", " ", str(document_text or ""))

    date_pattern = (
        r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b"
        r"|\b\d{4}-\d{1,2}-\d{1,2}\b"
    )

    deadline_labels = [
        r"last\s+date\s+for\s+(?:submission|submitting|application|applying)",
        r"last\s+date\s+to\s+(?:apply|submit)",
        r"application\s+(?:submission\s+)?deadline",
        r"closing\s+date\s+for\s+(?:application|submission)",
        r"applications?\s+must\s+be\s+submitted\s+by",
        r"apply\s+on\s+or\s+before",
        r"submit\s+on\s+or\s+before",
        r"last\s+date\s*:",
        r"விண்ணப்பிக்க\s+கடைசி\s+நாள்",
        r"விண்ணப்பம்\s+சமர்ப்பிக்க\s+கடைசி\s+நாள்"
    ]

    matches = []

    for label in deadline_labels:
        for match in re.finditer(label, text, re.IGNORECASE):

            context = text[
                match.end():
                match.end() + 180
            ]

            date_match = re.search(date_pattern, context)

            if date_match:
                parsed = parse_deadline_date(date_match.group(0))

                if parsed:
                    matches.append((match.start(), parsed))

    if not matches:
        return {
            "deadline_date": None,
            "deadline_display": "Not mentioned in the document.",
            "deadline_status": "NOT AVAILABLE"
        }

    deadline = min(matches, key=lambda item: item[0])[1]

    today = date.today()

    status = (
        "Application Deadline Passed"
        if deadline < today
        else "Application Open"
    )

    return {
        "deadline_date": deadline.isoformat(),
        "deadline_display": deadline.strftime("%d-%m-%Y"),
        "deadline_status": status
    }


def render(**kwargs):

    defaults = {
        "error": None,
        "doc": None,
        "result": None,
        "question_answer": None,
        "feedback_done": False,
        "language": "Tamil",
        "deadline_status": None,
        "deadline_display": None
    }

    defaults.update(kwargs)

    return render_template("index.html", **defaults)


@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "GET":
        return render()

    language = request.form.get("language", "Tamil")

    if language not in ("Tamil", "English"):
        language = "Tamil"

    uploaded = request.files.get("document")

    if not uploaded or not uploaded.filename:
        return render(
            error="Please select a document.",
            language=language
        )

    if not allowed_file(uploaded.filename):
        return render(
            error="Only PDF, JPG and PNG files are supported.",
            language=language
        )

    original_name = secure_filename(uploaded.filename)

    if not original_name or "." not in original_name:
        return render(
            error="Invalid filename.",
            language=language
        )

    extension = original_name.rsplit(".", 1)[1].lower()
    saved_name = uuid.uuid4().hex + "." + extension
    file_path = os.path.join(UPLOAD_FOLDER, saved_name)

    try:

        uploaded.save(file_path)

        if (
            not os.path.isfile(file_path)
            or os.path.getsize(file_path) == 0
        ):
            raise ValueError("Uploaded file is empty.")

        if extension == "pdf":
            pages = extract_text_from_pdf(file_path)
        else:
            pages = extract_text_from_image(file_path)

        document_text = get_document_text(pages)

        if not document_text.strip():
            raise ValueError("No readable text found in document.")

        summary = analyze_document(document_text, language)

        requirements = extract_scholarship_requirements(
            document_text,
            language
        )

        if not isinstance(requirements, dict):
            raise ValueError("Invalid requirements response.")

        deadline_info = extract_deadline(
            document_text,
            requirements
        )

        doc_id = uuid.uuid4().hex

        doc = {
            "id": doc_id,
            "filename": original_name,
            "saved_filename": saved_name,
            "file_path": file_path,
            "language": language,
            "text": document_text,
            "summary": summary,
            "requirements": requirements,
            "deadline": deadline_info
        }

        save_doc(doc)
        DOCUMENT_STORE[doc_id] = doc

        return render(
            doc=doc,
            language=language,
            deadline_status=deadline_info["deadline_status"],
            deadline_display=deadline_info["deadline_display"]
        )

    except Exception as exc:

        app.logger.exception("Document processing failed")

        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                app.logger.exception("Uploaded file cleanup failed")

        return render(
            error=f"Processing failed: {str(exc)}",
            language=language
        )


@app.route("/ask", methods=["POST"])
def ask():

    doc = get_doc(request.form.get("doc_id"))

    if not doc:
        return render(
            error="Session expired. Please upload again."
        )

    question = request.form.get("question", "").strip()

    if not question:
        return render(
            doc=doc,
            error="Enter your question."
        )

    try:

        response = answer_question(
            doc["text"],
            question,
            doc["language"]
        )

        deadline = doc.get("deadline", {})

        return render(
            doc=doc,
            question_answer=response,
            language=doc["language"],
            deadline_status=deadline.get("deadline_status"),
            deadline_display=deadline.get("deadline_display")
        )

    except Exception:

        app.logger.exception("Question answering failed")

        return render(
            doc=doc,
            error="Unable to answer right now. Please try again.",
            language=doc["language"]
        )


@app.route("/eligibility", methods=["POST"])
def eligibility():

    doc = get_doc(request.form.get("doc_id"))

    if not doc:
        return render(
            error="Session expired. Please upload again."
        )

    requirements = (
        doc.get("requirements", {})
        .get("requirements", [])
    )

    answers = {}

    for item in requirements:

        if not isinstance(item, dict):
            continue

        field_id = str(item.get("id", "")).strip()

        if field_id:
            answers[field_id] = request.form.get(
                "answer_" + field_id,
                ""
            ).strip()

    try:

        result = evaluate_dynamic_eligibility(
            doc["text"],
            requirements,
            answers,
            doc["language"]
        )

        deadline = doc.get("deadline", {})

        return render(
            doc=doc,
            result=result,
            language=doc["language"],
            deadline_status=deadline.get("deadline_status"),
            deadline_display=deadline.get("deadline_display")
        )

    except Exception:

        app.logger.exception("Eligibility evaluation failed")

        return render(
            doc=doc,
            error="Eligibility check failed. Please try again.",
            language=doc["language"]
        )


@app.route("/feedback", methods=["POST"])
def feedback():

    rating = request.form.get("rating", "").strip()
    comment = request.form.get("comment", "").strip()

    if rating not in {"1", "2", "3", "4", "5"}:
        return render(
            error="Please select a valid rating."
        )

    feedback_path = os.path.join(
        DATA_FOLDER,
        "feedback.csv"
    )

    exists = os.path.exists(feedback_path)

    try:

        with open(
            feedback_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if not exists:
                writer.writerow([
                    "Date",
                    "Rating",
                    "Comment"
                ])

            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                rating,
                comment
            ])

        return render(feedback_done=True)

    except OSError:

        app.logger.exception("Feedback saving failed")

        return render(
            error="Unable to save feedback."
        )


@app.route("/home")
def home():
    return redirect(url_for("index"))


@app.errorhandler(413)
def too_large(error):
    return render(
        error="Maximum upload size is 50 MB."
    ), 413


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )