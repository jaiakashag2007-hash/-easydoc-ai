import os
import re
import json
from datetime import datetime

from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing in .env file")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


def generate_ai_response(prompt):
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )
        return response.text or ""

    except Exception as exc:
        raise RuntimeError(f"AI Error: {exc}") from exc


def clean_json(raw):

    if not raw:
        return {}

    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}

    except json.JSONDecodeError:

        match = re.search(r"\{.*\}", raw, re.DOTALL)

        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                pass

    return {}


def analyze_document(document_text, language="Tamil"):

    prompt = f"""
You are EasyDoc AI. Analyse the uploaded government notification.

Output language: {language}

Rules:
1. Use only information present in the document.
2. Never invent eligibility conditions.
3. Never invent deadlines.
4. Never invent required documents.
5. If information is missing, write "Not mentioned in the document."
6. Explain in simple language.
7. Preserve important dates, amounts, age limits and conditions.

Return a clear summary with:
- Scheme name
- Purpose
- Eligibility
- Age limits
- Scholarship benefits
- Required documents
- Application deadline
- Application procedure
- Important instructions

DOCUMENT:
{document_text}
"""

    return generate_ai_response(prompt)


def answer_question(document_text, question, language="Tamil"):

    prompt = f"""
You are EasyDoc AI.

Answer the user's question using ONLY the uploaded document.

Answer language: {language}

Rules:
- Do not guess.
- Do not add outside information.
- If the answer is unavailable, say:
  "Not mentioned in the document."
- Keep the answer simple and clear.
- Mention page number when available.

DOCUMENT:
{document_text}

QUESTION:
{question}
"""

    return generate_ai_response(prompt)


def parse_date(value):

    if not value:
        return None

    value = str(value).strip()

    formats = [
        "%Y-%m-%d",
        "%d.%m.%Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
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


def calculate_age(dob, cutoff):

    dob_date = parse_date(dob)
    cutoff_date = parse_date(cutoff)

    if not dob_date or not cutoff_date:
        return None

    if dob_date > cutoff_date:
        return None

    age = cutoff_date.year - dob_date.year

    if (
        cutoff_date.month,
        cutoff_date.day
    ) < (
        dob_date.month,
        dob_date.day
    ):
        age -= 1

    return age


def normalize_text(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


CATEGORY_PATTERNS = {
    "SC/ST/SC(A)": (
        r"\bSC\s*/\s*ST\s*/\s*SC\s*\(?\s*A\s*\)?"
    ),
    "BC/BC(M)/MBC/DNC": (
        r"\bBC\s*/\s*BC\s*\(?\s*M\s*\)?\s*/\s*MBC\s*/\s*DNC\b"
    ),
    "General": (
        r"\bGeneral\s+(?:candidates?|category)\b"
    )
}


def extract_age_rules(document_text):

    text = re.sub(r"\s+", " ", str(document_text or ""))

    rules = {
        "minimum": None,
        "maximum": {},
        "disability_mentioned": False,
        "cutoff_date": None,
        "categories_found": [],
        "disability_maximum": {},
        "evidence": {}
    }

    cutoff = re.search(
        r"(?:as\s+on|as\s+at|as\s+of)\s*"
        r"(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})",
        text,
        re.IGNORECASE
    )

    if cutoff:
        rules["cutoff_date"] = cutoff.group(1)

    minimum_patterns = [
        r"(?:minimum\s+age|not\s+less\s+than|at\s+least)"
        r"\s*(?:of\s*)?(\d{1,2})\s*years?",
        r"should\s+have\s+completed\s+(\d{1,2})\s+years?"
    ]

    for pattern in minimum_patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            rules["minimum"] = int(match.group(1))
            rules["evidence"]["minimum"] = match.group(0)
            break

    for category, pattern in CATEGORY_PATTERNS.items():

        for match in re.finditer(pattern, text, re.IGNORECASE):

            rules["categories_found"].append(category)

            context = text[
                max(0, match.start() - 100):
                match.end() + 220
            ]

            max_match = re.search(
                r"(?:not\s+above|maximum\s+age|upper\s+age\s+limit|"
                r"should\s+not\s+be\s+above|up\s+to)"
                r"\s*(?:of\s*)?(\d{1,2})\s*years?",
                context,
                re.IGNORECASE
            )

            if max_match:
                rules["maximum"][category] = int(max_match.group(1))
                rules["evidence"][category] = context.strip()

    rules["categories_found"] = list(
        dict.fromkeys(rules["categories_found"])
    )

    disability_pattern = (
        r"differently\s+abled|persons?\s+with\s+disabilit|"
        r"disabled\s+persons?|disability"
    )

    disability_matches = list(
        re.finditer(disability_pattern, text, re.IGNORECASE)
    )

    rules["disability_mentioned"] = bool(disability_matches)

    for disability_match in disability_matches:

        context = text[
            max(0, disability_match.start() - 140):
            min(len(text), disability_match.end() + 180)
        ]

        found_categories = [
            category
            for category, pattern in CATEGORY_PATTERNS.items()
            if re.search(pattern, context, re.IGNORECASE)
        ]

        max_match = re.search(
            r"(?:not\s+above|maximum\s+age|up\s+to|"
            r"should\s+not\s+be\s+above)"
            r"\s*(?:of\s*)?(\d{1,2})\s*years?",
            context,
            re.IGNORECASE
        )

        if len(found_categories) == 1 and max_match:
            rules["disability_maximum"][found_categories[0]] = int(
                max_match.group(1)
            )

    return rules


def make_age_questions(document_text, language="Tamil"):

    rules = extract_age_rules(document_text)
    questions = []

    tamil = str(language).lower() == "tamil"

    if rules["cutoff_date"]:

        questions.append({
            "id": "date_of_birth",
            "question": (
                "உங்கள் பிறந்த தேதி என்ன?"
                if tamil
                else "What is your date of birth?"
            ),
            "type": "date",
            "evidence": f"Age cutoff date: {rules['cutoff_date']}",
            "page": None
        })

    if rules["categories_found"]:

        questions.append({
            "id": "community",
            "question": (
                "உங்கள் சமூகப் பிரிவு எது?"
                if tamil
                else "What is your community category?"
            ),
            "type": "select",
            "options": rules["categories_found"],
            "evidence": ", ".join(rules["categories_found"]),
            "page": None
        })

    if rules["disability_mentioned"]:

        questions.append({
            "id": "disability",
            "question": (
                "நீங்கள் மாற்றுத்திறனாளியா?"
                if tamil
                else "Are you a person with disability?"
            ),
            "type": "yes_no",
            "evidence": "Disability condition mentioned in document.",
            "page": None
        })

    return questions


def extract_scholarship_requirements(document_text, language="Tamil"):

    prompt = f"""
You are EasyDoc AI. Extract information from this government notification.

Output language: {language}

Return ONLY valid JSON in this structure:

{{
  "scheme_name": "",
  "requirements": [
    {{
      "id": "requirement_1",
      "question": "",
      "type": "yes_no",
      "evidence": "Exact sentence copied from document",
      "page": null
    }}
  ],
  "documents": [],
  "deadlines": [
    {{
      "event": "Application deadline",
      "date": "Exact date as printed",
      "evidence": "Exact sentence copied from document",
      "page": null
    }}
  ]
}}

Rules:
1. Extract only explicit eligibility requirements.
2. Every requirement must have exact evidence copied from the document.
3. Do not invent eligibility conditions, dates, documents or page numbers.
4. Do not treat notification, issue or publication date as application deadline.
5. Extract application deadline only when explicitly labelled.
6. Extract exam date, hall-ticket date and other important dates separately.
7. Preserve dates exactly as printed.
8. Use requested language for questions; evidence must remain exact.
9. If documents or deadlines are absent, return empty arrays.
10. Do not create age questions here.

DOCUMENT:
{document_text}
"""

    data = clean_json(generate_ai_response(prompt))

    data.setdefault("scheme_name", "Government Scheme")
    data.setdefault("requirements", [])
    data.setdefault("documents", [])
    data.setdefault("deadlines", [])

    if not isinstance(data["requirements"], list):
        data["requirements"] = []

    if not isinstance(data["documents"], list):
        data["documents"] = []

    if not isinstance(data["deadlines"], list):
        data["deadlines"] = []

    normalized_document = normalize_text(document_text)
    verified_requirements = []

    for index, item in enumerate(data["requirements"]):

        if not isinstance(item, dict):
            continue

        evidence = str(item.get("evidence", "")).strip()

        if not evidence:
            continue

        if normalize_text(evidence) not in normalized_document:
            continue

        item["id"] = str(
            item.get("id") or f"requirement_{index + 1}"
        )

        item["question"] = str(
            item.get("question") or evidence
        )

        item["type"] = "yes_no"
        item["evidence"] = evidence
        item["page"] = item.get("page")

        verified_requirements.append(item)

    data["requirements"] = verified_requirements

    verified_deadlines = []

    for item in data["deadlines"]:

        if not isinstance(item, dict):
            continue

        evidence = str(item.get("evidence", "")).strip()
        event = str(item.get("event", "")).strip()
        deadline_date = str(item.get("date", "")).strip()

        if not evidence or not event or not deadline_date:
            continue

        if normalize_text(evidence) not in normalized_document:
            continue

        if normalize_text(deadline_date) not in normalize_text(evidence):
            continue

        verified_deadlines.append({
            "event": event,
            "date": deadline_date,
            "evidence": evidence,
            "page": item.get("page")
        })

    data["deadlines"] = verified_deadlines

    existing_ids = {
        item["id"] for item in verified_requirements
    }

    for question in make_age_questions(document_text, language):

        if question["id"] not in existing_ids:
            verified_requirements.append(question)

    data["requirements"] = verified_requirements

    return data


def evaluate_yes_no(requirement, answer):

    answer = str(answer or "").strip().lower()

    evidence = str(
        requirement.get("evidence", "")
    ).lower()

    yes_values = {
        "yes", "y", "ஆம்", "ஆமாம்", "உண்டு"
    }

    no_values = {
        "no", "n", "இல்லை", "கிடையாது"
    }

    if answer not in yes_values | no_values:
        return "UNKNOWN", "Answer is missing or invalid."

    disqualifying_phrases = [
        "not eligible",
        "ineligible",
        "not entitled",
        "shall not be eligible",
        "shall be ineligible",
        "already employed",
        "received scholarship twice",
        "availed scholarship twice",
        "தகுதியற்றவர்கள்",
        "தகுதியற்றவர்",
        "தகுதி இல்லை",
        "விண்ணப்பிக்க தகுதியற்ற",
        "பெற தகுதியற்ற",
        "அரசுப் பணியில்",
        "அரசு பணியில்",
        "ஏற்கனவே அரசு",
        "இரண்டு முறை உதவித்தொகை",
        "இருமுறை உதவித்தொகை"
    ]

    is_disqualifying = any(
        phrase in evidence
        for phrase in disqualifying_phrases
    )

    if is_disqualifying:

        if answer in yes_values:
            return "FAIL", "This condition makes the applicant ineligible."

        return "PASS", "The disqualifying condition does not apply."

    if answer in yes_values:
        return "PASS", "Applicant satisfies this condition."

    return "FAIL", "Applicant does not satisfy this condition."


def evaluate_age(document_text, answers):

    rules = extract_age_rules(document_text)

    dob = answers.get("date_of_birth")
    community = answers.get("community")
    disability = str(
        answers.get("disability", "")
    ).strip().lower()

    if not rules["cutoff_date"]:
        return {
            "status": "UNKNOWN",
            "reason": "Age cutoff date is not clearly mentioned."
        }

    if not dob:
        return {
            "status": "UNKNOWN",
            "reason": "Date of birth is required."
        }

    age = calculate_age(
        dob,
        rules["cutoff_date"]
    )

    if age is None:
        return {
            "status": "UNKNOWN",
            "reason": "Invalid date of birth or cutoff date."
        }

    if rules["minimum"] is not None and age < rules["minimum"]:
        return {
            "status": "FAIL",
            "reason": (
                f"Age is {age}. Minimum required age is "
                f"{rules['minimum']}."
            )
        }

    is_disabled = disability in {
        "yes", "y", "ஆம்", "ஆமாம்", "உண்டு"
    }

    if is_disabled:

        if not community:
            return {
                "status": "UNKNOWN",
                "reason": "Community category is required to verify disability age relaxation."
            }

        limit = rules["disability_maximum"].get(community)

        if limit is None:
            return {
                "status": "UNKNOWN",
                "reason": "The document does not clearly establish the disability age limit for this community category."
            }

        if age > limit:
            return {
                "status": "FAIL",
                "reason": f"Age is {age}. Disability age limit is {limit}."
            }

        return {
            "status": "PASS",
            "reason": f"Age is {age}. Disability age limit is {limit}."
        }

    if disability not in {
        "no", "n", "இல்லை", "கிடையாது"
    } and rules["disability_mentioned"]:

        return {
            "status": "UNKNOWN",
            "reason": "Please specify whether you are a person with disability."
        }

    if not community or community not in rules["maximum"]:
        return {
            "status": "UNKNOWN",
            "reason": "Maximum age limit for this community is not clearly available."
        }

    maximum = rules["maximum"][community]

    if age > maximum:
        return {
            "status": "FAIL",
            "reason": f"Age is {age}. Maximum allowed age is {maximum}."
        }

    return {
        "status": "PASS",
        "reason": f"Age is {age}. Maximum allowed age is {maximum}."
    }


def evaluate_dynamic_eligibility(
    document_text,
    requirements,
    answers,
    language="Tamil"
):

    results = []

    special_ids = {
        "date_of_birth",
        "community",
        "disability"
    }

    for requirement in requirements:

        if not isinstance(requirement, dict):
            continue

        requirement_id = requirement.get("id")

        if requirement_id in special_ids:
            continue

        answer = answers.get(requirement_id)

        status, reason = evaluate_yes_no(
            requirement,
            answer
        )

        results.append({
            "question": requirement.get("question", ""),
            "answer": answer,
            "status": status,
            "reason": reason,
            "evidence": requirement.get("evidence", ""),
            "page": requirement.get("page")
        })

    if any(
        item.get("id") == "date_of_birth"
        for item in requirements
    ):

        age_result = evaluate_age(
            document_text,
            answers
        )

        results.append({
            "question": (
                "வயது தகுதி"
                if str(language).lower() == "tamil"
                else "Age Eligibility"
            ),
            "answer": answers.get("date_of_birth"),
            "status": age_result["status"],
            "reason": age_result["reason"],
            "evidence": "Age eligibility rules extracted from uploaded document.",
            "page": None
        })

    statuses = [
        item["status"] for item in results
    ]

    if "FAIL" in statuses:
        overall_status = "NOT ELIGIBLE"

    elif "UNKNOWN" in statuses or not statuses:
        overall_status = "MORE INFORMATION REQUIRED"

    else:
        overall_status = "ELIGIBLE"

    if str(language).lower() == "tamil":

        messages = {
            "ELIGIBLE": "ஆவணத்தில் குறிப்பிடப்பட்ட தகுதிகளை நீங்கள் பூர்த்தி செய்கிறீர்கள்.",
            "NOT ELIGIBLE": "நீங்கள் ஒன்று அல்லது அதற்கு மேற்பட்ட தகுதி நிபந்தனைகளை பூர்த்தி செய்யவில்லை.",
            "MORE INFORMATION REQUIRED": "தகுதியை உறுதிப்படுத்த கூடுதல் தகவல்கள் தேவை."
        }

    else:

        messages = {
            "ELIGIBLE": "You satisfy the verified eligibility conditions.",
            "NOT ELIGIBLE": "You do not satisfy one or more eligibility conditions.",
            "MORE INFORMATION REQUIRED": "More information is required to confirm eligibility."
        }

    return {
        "status": overall_status,
        "results": results,
        "message": messages[overall_status]
    }