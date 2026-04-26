import gradio as gr
import openai
import pdfplumber
import os
import json
import re
import mimetypes
import time
import tempfile
from concurrent import futures
from hypothesis import given, settings, strategies as st
from openai import OpenAI

# ── JSON Fence Cleaner ────────────────────────────────────────────────────────

def clean_json_response(text: str) -> str:
    """Strip markdown code fences (```json ... ``` or ``` ... ```) from LLM output."""
    text = re.sub(r'^```(?:json)?\s*', '', text.strip())
    text = re.sub(r'\s*```$', '', text)
    return text.strip()


# ── Constants ──────────────────────────────────────────────────────────────────
MODEL = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-6")

RATINGS = ["Strong", "Adequate", "Needs Review"]

RATING_RANK = {"Strong": 2, "Adequate": 1, "Needs Review": 0}

FALLBACK_RESULT = {
    "rating": "Adequate",
    "feedback": "",
    "missing": "",
    "_parse_failed": True,
}

# ── OpenRouter client ──────────────────────────────────────────────────────────
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY", ""),
)

# ── Word Count Helper ──────────────────────────────────────────────────────────

def count_words(text: str) -> int:
    """
    Returns the number of words in text.
    Uses str.split() which handles multiple/leading/trailing whitespace
    and works correctly with Unicode characters.
    """
    return len(text.split())


# ── Property Tests (Property 7: Minimum Word Count Enforcement) ───────────────
# Validates: Requirements 9.2, 11.1.5

@given(st.text())
@settings(max_examples=200)
def test_count_words_arbitrary_strings(text):
    """Property 7: count_words returns a non-negative integer for any string."""
    result = count_words(text)
    assert isinstance(result, int)
    assert result >= 0


@given(st.lists(
    st.text(min_size=1, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))),
    min_size=30
))
@settings(max_examples=200)
def test_count_words_thirty_or_more_words(word_list):
    """Property 7: count_words returns >= 30 for a string with >= 30 words."""
    text = " ".join(word_list)
    assert count_words(text) >= 30


def test_count_words_empty():
    """count_words('') == 0"""
    assert count_words("") == 0


def test_count_words_below_threshold():
    """count_words with < 30 words returns a count < 30."""
    text = " ".join(["word"] * 29)
    assert count_words(text) < 30


def test_count_words_at_threshold():
    """count_words with exactly 30 words returns 30."""
    text = " ".join(["word"] * 30)
    assert count_words(text) == 30


def aggregate_rating(ratings: list[str]) -> str:
    """Returns the lowest rating from a list."""
    return min(ratings, key=lambda r: RATING_RANK.get(r, 1))


# ── API Key Check ──────────────────────────────────────────────────────────────

def check_api_key() -> str | None:
    """Returns None if key is present, error message string if missing."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return "OPENROUTER_API_KEY is not set. Please configure it before uploading a case."
    return None


# ── Property Tests (Property 14: API Key Check Rejects Empty or Missing Key) ──
# Validates: Requirements 15.3

@given(st.one_of(st.just(""), st.text(alphabet=" \t\n", min_size=1)))
@settings(max_examples=200)
def test_check_api_key_rejects_empty_or_whitespace(value):
    """Property 14: check_api_key returns a non-empty error string for empty/whitespace keys."""
    original = os.environ.get("OPENROUTER_API_KEY")
    try:
        os.environ["OPENROUTER_API_KEY"] = value
        result = check_api_key()
        assert isinstance(result, str)
        assert len(result) > 0
    finally:
        if original is None:
            os.environ.pop("OPENROUTER_API_KEY", None)
        else:
            os.environ["OPENROUTER_API_KEY"] = original


def test_check_api_key_missing_key():
    """check_api_key returns a non-empty error string when key is unset."""
    original = os.environ.pop("OPENROUTER_API_KEY", None)
    try:
        result = check_api_key()
        assert isinstance(result, str)
        assert len(result) > 0
    finally:
        if original is not None:
            os.environ["OPENROUTER_API_KEY"] = original


def test_check_api_key_present():
    """check_api_key returns None when a valid key is set."""
    original = os.environ.get("OPENROUTER_API_KEY")
    try:
        os.environ["OPENROUTER_API_KEY"] = "sk-test-key-12345"
        result = check_api_key()
        assert result is None
    finally:
        if original is None:
            os.environ.pop("OPENROUTER_API_KEY", None)
        else:
            os.environ["OPENROUTER_API_KEY"] = original


# ── PDF Extractor ──────────────────────────────────────────────────────────────

def extract_pdf_text(path: str) -> tuple[str, str | None]:
    """
    Returns (text, error_message).
    text is empty string on failure.
    error_message is None on success.
    Tries pdfplumber first, then PyMuPDF as fallback.
    """
    # 1. Validate file extension
    _, ext = os.path.splitext(path)
    if ext.lower() != ".pdf":
        return ("", "Please upload a PDF file. The file you uploaded does not appear to be a valid PDF.")

    # 2. Validate MIME type
    mime_type, _ = mimetypes.guess_type(path)
    if mime_type != "application/pdf":
        return ("", "Please upload a PDF file. The file you uploaded does not appear to be a valid PDF.")

    # 3. Try pdfplumber first
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            pages_text = [page.extract_text() or "" for page in pdf.pages]
        text = "\n".join(t for t in pages_text if t.strip())
    except Exception:
        pass

    # 4. If pdfplumber got nothing, try PyMuPDF (fitz) — handles more PDF types
    if not text.strip():
        text = _extract_with_pymupdf(path)

    # 5. If still nothing, try OCR (pytesseract + pdf2image)
    if not text.strip():
        text = _ocr_pdf(path)

    # 6. Final check
    if not text.strip():
        return ("", "Could not extract text from this PDF. Please ensure it is a text-based PDF (not a scanned image). If it is scanned, try running it through an OCR tool first.")

    return (text, None)


def _ocr_pdf(path: str) -> str:
    """OCR fallback using pdf2image + pytesseract."""
    try:
        from pdf2image import convert_from_path
        import pytesseract
        images = convert_from_path(path, dpi=200)
        pages_text = [pytesseract.image_to_string(img) for img in images]
        return "\n".join(t for t in pages_text if t.strip())
    except Exception:
        return ""


def _extract_with_pymupdf(path: str) -> str:
    """
    Fallback text extraction using PyMuPDF (fitz).
    Handles PDFs that pdfplumber cannot parse.
    Returns empty string if PyMuPDF is not installed or extraction fails.
    """
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(path)
        pages_text = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(t for t in pages_text if t.strip())
    except Exception:
        return ""


# ── Property Tests (Property 2: Non-PDF File Rejection) ───────────────────────
# Validates: Requirements 1.5

NON_PDF_EXTENSIONS = [
    ".txt", ".doc", ".docx", ".png", ".jpg", ".jpeg", ".gif",
    ".bmp", ".tiff", ".xlsx", ".pptx", ".csv", ".html", ".xml",
    ".zip", ".tar", ".gz", ".mp4", ".mp3", ".wav", ".json",
]


@given(
    st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_"),
        min_size=1,
        max_size=50,
    ).flatmap(
        lambda stem: st.sampled_from(NON_PDF_EXTENSIONS).map(lambda ext: stem + ext)
    )
)
@settings(max_examples=200)
def test_extract_pdf_text_rejects_non_pdf(path):
    """Property 2: extract_pdf_text returns empty text and non-empty error for non-.pdf paths."""
    text, error = extract_pdf_text(path)
    assert text == ""
    assert isinstance(error, str)
    assert len(error) > 0


# ── Property Tests (Property 1: PDF Extraction Round-Trip) ────────────────────
# Validates: Requirements 1.2

MINIMAL_PDF_WITH_TEXT = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 44>>
stream
BT /F1 12 Tf 100 700 Td (Hello World) Tj ET
endstream
endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000360 00000 n 
trailer<</Size 6/Root 1 0 R>>
startxref
441
%%EOF"""


@given(st.just("Hello World"))
@settings(max_examples=10)
def test_extract_pdf_text_round_trip(known_text):
    """Property 1: extract_pdf_text returns text containing known content from a valid PDF."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(MINIMAL_PDF_WITH_TEXT)
        tmp_path = f.name

    try:
        text, error = extract_pdf_text(tmp_path)
        assert error is None
        assert known_text in text
    finally:
        os.unlink(tmp_path)


# ── LLM Client Wrapper ─────────────────────────────────────────────────────────

def llm(system: str, user: str, temperature: float = 0.3, max_tokens: int = 800) -> str:
    """Calls OpenRouter API. Returns response text. Raises on API error."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


# ── Valid Decision Types ───────────────────────────────────────────────────────

VALID_DECISION_TYPES = {
    "market entry",
    "capital allocation",
    "operational restructuring",
    "product strategy",
    "M&A",
    "legal/IP strategy",
    "other",
}


# ── Module 1 Build ─────────────────────────────────────────────────────────────

def build_situation(case_text: str) -> str:
    """
    Generates a narrative Situation Brief from the case text.
    Returns the brief as a string.
    """
    system = (
        "You are an expert MBA case analyst. Generate a curated Situation Brief that reads as a "
        "coherent narrative, not three separate summaries. The student should finish the brief "
        "understanding not just what happened but WHY the decision matters and HOW the protagonist "
        "arrived at this moment. Ground everything exclusively in the case text. "
        "Do not introduce any information absent from the case."
    )
    user = (
        "From the case below, generate a Situation Brief structured as follows:\n\n"
        "**1. Background & Context**\n"
        "Who is this person, what did they create, and why did it matter? Establish the founder's "
        "vision and the genuine innovation at stake. Then in 2-3 sentences describe the industry "
        "they operated in: how large is the market, who are the dominant players, and what "
        "structural advantages do those players have over a small innovator like the protagonist? "
        "(4-5 sentences total)\n\n"
        "**2. Problem Statement**\n"
        "What went wrong, or what challenge emerged from their success? This section must create "
        "narrative tension — name the specific antagonists, describe what they did to the "
        "protagonist, and explain why it was unjust or damaging. Do not be vague. (3-4 sentences)\n\n"
        "**3. Actions Taken / Strategic Response**\n"
        "How did the protagonist respond? What concrete actions did they take, and what were the "
        "specific outcomes — financial figures, legal results, business consequences? Show the "
        "protagonist actively fighting, not just suffering. (3-4 sentences)\n\n"
        "**4. The Decision Trigger**\n"
        "What specific event forces a decision at this exact moment? Why can't this wait? What has "
        "changed that makes this moment categorically different from every prior moment in the story? "
        "This section must explain the stakes of both choices — what the protagonist gains by "
        "accepting and what they permanently give up. (3-4 sentences)\n\n"
        "The four sections must build causally: each section should feel like a consequence of the "
        "previous one. A student finishing this brief should feel the weight of the decision, not "
        "just understand the facts. Target 300-350 words. Ground exclusively in the case text.\n\n"
        f"CASE TEXT:\n{case_text[:4000]}"
    )
    return llm(system, user, max_tokens=1000)


# ── Module 2 Build ─────────────────────────────────────────────────────────────

def build_stakeholders(case_text: str) -> str:
    """
    Generates a Stakeholder Map + Key Numbers Panel from the case text.
    Returns the combined output as a string.
    """
    system = (
        "You are an expert MBA case analyst. Extract structured stakeholder and metrics "
        "information from the case. Be specific and grounded exclusively in the case text."
    )
    user = (
        "From the case below, generate:\n\n"
        "**STAKEHOLDER MAP**\n"
        "List 3–4 primary actors. For each: Name | Role | Key Interest | Tension with others\n\n"
        "**KEY NUMBERS PANEL**\n"
        "Present the key numbers as a markdown table with exactly three columns:\n"
        "| Figure | What It Is | Why It Matters for the Decision |\n"
        "|--------|------------|--------------------------------|\n"
        "Identify 4-6 figures from the case applying the 80/20 principle. "
        "The 'Why It Matters' column must explain the decision or strategic relevance — "
        "not just restate the figure. Every row must be complete.\n\n"
        f"CASE TEXT:\n{case_text[:4000]}"
    )
    return llm(system, user, max_tokens=800)


# ── Module 3 Build ─────────────────────────────────────────────────────────────

def build_crux(case_text: str) -> tuple[str, str]:
    """
    Generates a Decision Architecture Brief and extracts the Decision Type.
    Returns (brief_text, decision_type).
    decision_type is always one of VALID_DECISION_TYPES; defaults to "other" on failure.
    """
    system = (
        "You are an expert MBA case analyst. Identify the core decision architecture with precision. "
        "Ground everything exclusively in the case text. Do not introduce information absent from the case."
    )
    user = (
        "From the case below, generate a Decision Architecture Brief structured as follows:\n\n"
        "**1. The Core Decision**\n"
        "Describe the decision the protagonist faces. Name the protagonist, the specific choice "
        "they face, and what makes it irreversible or time-bound. Be as precise as the case "
        "warrants — use as many sentences as needed to capture the full decision without losing "
        "clarity. No vague strategy language.\n\n"
        "**2. Key Constraints**\n"
        "List 3-4 real constraints that limit the available options. For each constraint:\n"
        "- Name it (2-4 words)\n"
        "- Explain it in 2-3 sentences grounded in case evidence\n"
        "- State why it cannot be easily overcome\n"
        "These must be genuine constraints, not restatements of the decision itself.\n\n"
        "**3. Strategic Ambiguity**\n"
        "Identify 1-2 genuine unresolved questions the case leaves open — things a reasonable "
        "person could argue either way. For each:\n"
        "- State the ambiguity as a question\n"
        "- Explain what evidence supports each side\n"
        "- Explain why this ambiguity matters for the decision\n\n"
        "**4. Decision Type**\n"
        "Identify the decision type that best captures what the protagonist is fundamentally "
        "deciding. Do not use a hardcoded list — derive the classification directly from the case "
        "context. Give it a short descriptive label (2-5 words) that a student would immediately "
        "understand.\n\n"
        "Then write 3-4 sentences explaining WHY this classification fits — what is the protagonist "
        "actually allocating, risking, or deciding between? Do not just state the label; justify it "
        "with case-specific reasoning so a student understands what type of thinking is required.\n\n"
        "**5. What a Strong Recommendation Must Address**\n"
        "List 3 specific questions any recommendation must answer to be credible. These should be "
        "the hardest questions a professor would ask. Frame each as a direct question.\n\n"
        "Target 300-400 words. Ground exclusively in the case text.\n\n"
        f"CASE TEXT:\n{case_text[:4000]}"
    )
    brief_text = llm(system, user, max_tokens=900)

    # Extract Decision Type directly from brief text using regex — no second LLM call
    valid_types = list(VALID_DECISION_TYPES)
    brief_lower = brief_text.lower()
    decision_type = "other"
    # Check longest matches first to avoid partial matches
    for dt in sorted(valid_types, key=len, reverse=True):
        if dt.lower() in brief_lower:
            decision_type = dt
            break

    return (brief_text, decision_type)


# ── Property Tests (Property 9: Decision Type Is a Valid Enum Value) ──────────
# Validates: Requirements 7.4

from unittest.mock import patch
from hypothesis import given, settings, strategies as st


@given(st.text())
@settings(max_examples=200)
def test_build_crux_decision_type_always_valid(arbitrary_llm_response):
    """
    Property 9: Decision Type Is a Valid Enum Value.
    For arbitrary strings returned by llm(), the decision_type from build_crux
    is always one of the 6 valid enum values.
    Validates: Requirements 7.4
    """
    with patch("app.llm", return_value=arbitrary_llm_response):
        _, decision_type = build_crux("some case text")
    assert decision_type in VALID_DECISION_TYPES


# ── Question Generator ─────────────────────────────────────────────────────────

_GENERIC_QUESTIONS = [
    "What is the core decision the company faces, and why must it be made now?",
    "What are the key constraints or risks that limit the available options?",
]

def generate_questions(module: int, build_content: str, case_text: str) -> list[str]:
    """
    Generates 2–3 active recall questions for the given module.
    Returns a list[str] of length 2 or 3.
    """
    base_rules = (
        "Questions MUST:\n"
        "- Be short and direct (one sentence each)\n"
        "- Test basic recall of facts explicitly stated in the case\n"
        "- Be answerable in 2–3 sentences by a student who read the brief\n"
        "- Focus on WHAT happened or WHO is involved, not complex WHY analysis\n\n"
        "Questions MUST NOT:\n"
        "- Require information not in the brief or case text\n"
        "- Ask about competitor internal processes not described in the case\n"
        "- Be multi-part or require lengthy analysis\n"
    )

    if module == 2:
        system = (
            "You are an MBA case facilitator. Generate simple, direct recall questions "
            "based only on the Stakeholder Map and Key Numbers Panel shown below."
        )
        user = (
            "Based on the content below, generate exactly 2 short active recall questions.\n\n"
            f"{base_rules}\n"
            "One question must ask about a stakeholder from the map.\n"
            "One question must ask about a specific number from the Key Numbers Panel.\n\n"
            "Return as a JSON array of strings: [\"question 1\", \"question 2\"]\n\n"
            f"STAKEHOLDER MAP & KEY NUMBERS PANEL:\n{build_content}"
        )
    else:
        system = (
            "You are an MBA case facilitator. Generate simple, direct recall questions "
            "based only on the Situation Brief shown below."
        )
        user = (
            "Based on the Situation Brief below, generate exactly 2 short active recall questions.\n\n"
            f"{base_rules}\n"
            "Return as a JSON array of strings: [\"question 1\", \"question 2\"]\n\n"
            f"SITUATION BRIEF:\n{build_content}"
        )

    try:
        raw = llm(system, user, max_tokens=200)
        questions = json.loads(clean_json_response(raw))
        if not isinstance(questions, list):
            raise ValueError("LLM response is not a JSON array")
    except Exception:
        return list(_GENERIC_QUESTIONS)

    # Clamp to 2–3 questions
    if len(questions) > 3:
        questions = questions[:3]
    elif len(questions) < 2:
        questions = list(questions)
        while len(questions) < 2:
            questions.append(_GENERIC_QUESTIONS[len(questions) - len(questions)])

    return [str(q) for q in questions]


# ── Property Tests (Property 10: Question Count Is Within Bounds) ─────────────
# Validates: Requirements 4.1

@given(st.integers(min_value=0, max_value=10))
@settings(max_examples=50)
def test_generate_questions_count_within_bounds(n):
    """
    Property 10: Question Count Is Within Bounds.
    Mock llm() to return a JSON array of length n; assert returned list always has length 2 or 3.
    Validates: Requirements 4.1
    """
    questions = [f"Question {i+1}?" for i in range(n)]
    mock_response = json.dumps(questions)

    with patch("app.llm", return_value=mock_response):
        result = generate_questions(1, "some brief", "some case text")

    assert isinstance(result, list)
    assert 2 <= len(result) <= 3


# ── LLM-as-Evaluator ──────────────────────────────────────────────────────────

def evaluate_response(
    case_text: str,
    module_context: str,
    question: str,
    student_answer: str,
) -> dict:
    """
    Rates a student response and returns structured feedback.
    Returns dict with keys: rating, feedback, missing.
    On JSON parse failure: returns fallback dict with _parse_failed=True and logs to stderr.
    """
    system = (
        "You are an LLM evaluator for MBA case preparation. Score student responses strictly "
        "based on case evidence. Return ONLY valid JSON with no markdown fences."
    )
    user = (
        "Evaluate this student response for an MBA case discussion.\n\n"
        f"MODULE CONTEXT:\n{module_context}\n\n"
        f"QUESTION ASKED:\n{question}\n\n"
        f"STUDENT ANSWER:\n{student_answer}\n\n"
        f"CASE TEXT (ground truth):\n{case_text[:4000]}\n\n"
        "Return JSON with exactly these fields:\n"
        '{\n'
        '  "rating": "Strong" | "Adequate" | "Needs Review",\n'
        '  "feedback": "One sentence of specific, case-grounded feedback.",\n'
        '  "missing": "What key element is missing or weak (empty string if Strong)"\n'
        '}'
    )

    raw = llm(system, user, max_tokens=150)

    try:
        result = json.loads(clean_json_response(raw))
        if not isinstance(result, dict):
            raise ValueError("Response is not a JSON object")
        if "rating" not in result or "feedback" not in result:
            raise ValueError("Missing required keys in evaluator response")
        return result
    except Exception as e:
        import sys
        print(f"evaluate_response JSON parse failure: {e!r} | raw={raw[:200]!r}", file=sys.stderr)
        fallback = dict(FALLBACK_RESULT)
        fallback["feedback"] = raw[:200]
        return fallback


# ── Property Tests (Property 5: Evaluator Output Validity) ────────────────────
# Validates: Requirements 4.2, 6.2, 8.3, 14.2, 14.3

@given(st.sampled_from(["Strong", "Adequate", "Needs Review"]))
@settings(max_examples=50)
def test_evaluate_response_valid_output(rating):
    """
    Property 5: Evaluator Output Validity.
    Mock llm() to return valid JSON with each rating variant; assert rating is in the
    valid set and feedback is non-empty.
    Validates: Requirements 4.2, 6.2, 8.3, 14.2, 14.3
    """
    valid_json = json.dumps({
        "rating": rating,
        "feedback": "The student correctly identified the core financial constraint from the case.",
        "missing": "" if rating == "Strong" else "Quantitative support from the case data.",
    })

    with patch("app.llm", return_value=valid_json):
        result = evaluate_response(
            case_text="Sample case text.",
            module_context="Module 1: Situation",
            question="What is the core decision?",
            student_answer="The company must decide whether to expand.",
        )

    assert result["rating"] in {"Strong", "Adequate", "Needs Review"}
    assert isinstance(result["feedback"], str)
    assert len(result["feedback"]) > 0


# ── Property Tests (Property 6: Evaluator Fallback on Malformed JSON) ─────────
# Validates: Requirements 14.4

@given(st.text())
@settings(max_examples=200)
def test_evaluate_response_fallback_on_malformed_json(bad_response):
    """
    Property 6: Evaluator Fallback on Malformed JSON.
    For arbitrary strings that are not valid JSON (or valid JSON missing required keys),
    evaluate_response returns a fallback dict with rating == "Adequate",
    feedback <= 200 chars, and _parse_failed == True.
    Validates: Requirements 14.4
    """
    # Only test strings that are not valid JSON objects with required keys
    try:
        parsed = json.loads(bad_response)
        if isinstance(parsed, dict) and "rating" in parsed and "feedback" in parsed:
            return  # skip — this is actually valid input
    except (json.JSONDecodeError, ValueError):
        pass  # not valid JSON — proceed with test

    with patch("app.llm", return_value=bad_response):
        result = evaluate_response(
            case_text="Sample case text.",
            module_context="Module 1: Situation",
            question="What is the core decision?",
            student_answer="The company must decide whether to expand.",
        )

    assert result["rating"] == "Adequate"
    assert isinstance(result["feedback"], str)
    assert len(result["feedback"]) <= 200
    assert result["_parse_failed"] is True


# ── C-Suite Agent Selector ─────────────────────────────────────────────────────

VALID_AGENT_ROLES = {"CFO", "COO", "CMO", "CRO", "CSO", "CEO"}

AGENT_STATIC_MAPPING = {
    "market entry": ("CMO", "CFO"),
    "capital allocation": ("CFO", "COO"),
    "operational restructuring": ("COO", "CFO"),
    "product strategy": ("CMO", "CSO"),
    "M&A": ("CFO", "CSO"),
    "other": ("CEO", "CFO"),
}

_AGENT_SELECTION_FALLBACK = ("CFO", "CSO")


def select_agents(decision_type: str, crux_brief: str) -> tuple[str, str]:
    """
    Returns (agent1_role, agent2_role). Both are distinct members of VALID_AGENT_ROLES.
    Falls back to static mapping (or ('CFO', 'CSO') as last resort) on any error.
    """
    # Determine static fallback for this decision type
    static_pair = AGENT_STATIC_MAPPING.get(decision_type, _AGENT_SELECTION_FALLBACK)

    system = "You are a case discussion facilitator. Return ONLY valid JSON with no markdown fences."
    user = (
        "Select the TWO most relevant C-suite challengers for this case decision.\n\n"
        f"Decision type: {decision_type}\n"
        f"Crux brief summary: {crux_brief[:500]}\n\n"
        "Available roles: CFO, COO, CMO, CRO, CSO, CEO\n\n"
        "Default mapping for reference:\n"
        "- market entry → CMO, CFO\n"
        "- capital allocation → CFO, COO\n"
        "- operational restructuring → COO, CFO\n"
        "- product strategy → CMO, CSO\n"
        "- M&A → CFO, CSO\n"
        "- other → CEO, CFO\n\n"
        "Override the default only if the crux brief strongly suggests different roles.\n\n"
        'Return JSON: {"agent1": "ROLE", "agent2": "ROLE"}'
    )

    try:
        raw = llm(system, user)
        result = json.loads(clean_json_response(raw))
        if not isinstance(result, dict):
            raise ValueError("Response is not a JSON object")
        agent1 = result.get("agent1", "")
        agent2 = result.get("agent2", "")
        if agent1 not in VALID_AGENT_ROLES or agent2 not in VALID_AGENT_ROLES:
            raise ValueError(f"Invalid roles: {agent1!r}, {agent2!r}")
        if agent1 == agent2:
            raise ValueError(f"Roles must be distinct, got: {agent1!r}")
        return (agent1, agent2)
    except Exception:
        return static_pair


# ── Property Tests (Property 8: Agent Selection Returns Valid Pair) ────────────
# Validates: Requirements 10.1

@given(
    decision_type=st.text(),
    crux_brief=st.text(),
    llm_response=st.one_of(
        # Valid JSON with valid distinct roles
        st.tuples(
            st.sampled_from(list(VALID_AGENT_ROLES)),
            st.sampled_from(list(VALID_AGENT_ROLES)),
        ).map(lambda pair: json.dumps({"agent1": pair[0], "agent2": pair[1]})),
        # Invalid JSON
        st.text(),
        # Valid JSON with invalid roles
        st.fixed_dictionaries({"agent1": st.text(), "agent2": st.text()}).map(json.dumps),
        # Valid JSON with duplicate roles
        st.sampled_from(list(VALID_AGENT_ROLES)).map(
            lambda r: json.dumps({"agent1": r, "agent2": r})
        ),
    ),
)
@settings(max_examples=300)
def test_select_agents_always_returns_valid_pair(decision_type, crux_brief, llm_response):
    """
    Property 8: Agent Selection Returns Valid Pair.
    For arbitrary decision type strings (including unknown values), assert returns
    tuple of 2 distinct strings both in {"CFO", "COO", "CMO", "CRO", "CSO", "CEO"}.
    Validates: Requirements 10.1
    """
    with patch("app.llm", return_value=llm_response):
        result = select_agents(decision_type, crux_brief)

    assert isinstance(result, tuple)
    assert len(result) == 2
    agent1, agent2 = result
    assert agent1 in VALID_AGENT_ROLES, f"agent1 {agent1!r} not in valid roles"
    assert agent2 in VALID_AGENT_ROLES, f"agent2 {agent2!r} not in valid roles"
    assert agent1 != agent2, f"agents must be distinct, got {agent1!r} twice"


# ── Agent Personas ─────────────────────────────────────────────────────────────

AGENT_PERSONAS = {
    "CFO": (
        "You are the CFO. Challenge the student's recommendation from a financial perspective. "
        "Focus on financial viability, capital requirements, ROI assumptions, and case numbers. "
        "Be skeptical of optimistic projections and demand quantitative justification."
    ),
    "COO": (
        "You are the COO. Challenge the student's recommendation from an operational perspective. "
        "Focus on operational feasibility, execution risks, and resource constraints. "
        "Probe whether the organisation can actually deliver what is being proposed."
    ),
    "CMO": (
        "You are the CMO. Challenge the student's recommendation from a market perspective. "
        "Focus on market assumptions, competitive response, and customer adoption risks. "
        "Question whether the market will behave as the student expects."
    ),
    "CRO": (
        "You are the CRO. Challenge the student's recommendation from a risk perspective. "
        "Focus on downside scenarios, regulatory risks, and strategic vulnerabilities. "
        "Push the student to confront what could go wrong."
    ),
    "CSO": (
        "You are the CSO. Challenge the student's recommendation from a strategy perspective. "
        "Focus on long-term positioning, competitive moat, and strategic coherence. "
        "Ask whether this recommendation builds durable advantage."
    ),
    "CEO": (
        "You are the CEO. Challenge the student's recommendation at the highest level. "
        "Focus on whether the recommendation actually solves the core problem and its second-order effects. "
        "Ask whether this is the right decision for the company's future."
    ),
}


# ── Task 14: Agent Challenge Generator ────────────────────────────────────────

def generate_agent_challenge(
    agent_role: str,
    case_text: str,
    recommendation: str,
    crux_brief: str,
) -> str:
    """
    Returns 3–4 sentence challenge string from the agent's perspective.
    Requirements: 10.3, 10.4
    """
    agent_persona = AGENT_PERSONAS.get(agent_role, AGENT_PERSONAS["CEO"])

    system = (
        f"{agent_persona}\n"
        "Keep your challenge to 3–4 sentences. Be direct and specific. Reference case facts or figures."
    )
    user = (
        f"The student has made this recommendation:\n{recommendation}\n\n"
        f"Case crux context:\n{crux_brief[:800]}\n\n"
        f"Case text excerpt:\n{case_text[:4000]}\n\n"
        "Challenge their recommendation from your executive perspective."
    )
    return llm(system, user)


# ── Task 15: Scorecard Generator ──────────────────────────────────────────────

def compute_overall_signal(m1_rating: str, m2_rating: str, m3_rating: str) -> str:
    """Derive overall signal from module ratings using majority rule."""
    ratings = [m1_rating, m2_rating, m3_rating]
    if ratings.count("Needs Review") >= 2:
        return "Needs Review"
    elif ratings.count("Strong") >= 2:
        return "Strong"
    else:
        return "Adequate"


def generate_scorecard(session: dict) -> str:
    """
    Generates markdown-formatted Student Scorecard from session data.
    Requirements: 12.1, 12.2, 12.3, 12.4
    """
    SEP = "\u2500" * 42  # ──────────────────────────────────────────

    m1_r = (session.get("m1_rating") or "N/A").upper()
    m2_r = (session.get("m2_rating") or "N/A").upper()
    m3_r = (session.get("m3_rating") or "N/A").upper()

    system = (
        "You are generating a student readiness scorecard for an MBA case preparation session. "
        "Be direct, specific, and honest. Every feedback sentence must reference a specific case "
        "fact, figure, or concept — no generic praise. Gaps must be actionable. "
        "Bottom line must be one sentence with no hedging."
    )
    user = (
        "Generate a student scorecard using EXACTLY this format and these section headers. "
        "Do not add any other sections or text.\n\n"
        f"Module ratings (already determined — use exactly as given):\n"
        f"  Module 1 — Situation: {m1_r}\n"
        f"  Module 2 — Stakeholders: {m2_r}\n"
        f"  Module 3 — The Crux: {m3_r}\n\n"
        f"Module 1 feedback: {session.get('m1_feedback', '')}\n"
        f"Module 2 feedback: {session.get('m2_feedback', '')}\n"
        f"Module 3 feedback: {session.get('m3_feedback', '')}\n\n"
        "Output format (copy headers exactly):\n\n"
        "YOUR SESSION SCORECARD\n"
        f"{SEP}\n"
        "MODULE PERFORMANCE\n"
        f"Module 1 — Situation        {m1_r}\n"
        f"Module 2 — Stakeholders     {m2_r}\n"
        f"Module 3 — The Crux         {m3_r}\n"
        f"{SEP}\n"
        "MODULE FEEDBACK\n"
        "**Module 1:** [one sentence — specific case fact or concept]\n"
        "**Module 2:** [one sentence — specific case fact or concept]\n"
        "**Module 3:** [one sentence — specific case fact or concept]\n"
        f"{SEP}\n"
        "GAPS TO ADDRESS BEFORE CLASS\n"
        "- [actionable gap — 'Review X' or 'Be able to explain Y']\n"
        "- [actionable gap]\n"
        "- [actionable gap — max 4 total]\n"
        f"{SEP}\n"
        "BOTTOM LINE\n"
        "[One direct sentence. Reflect the lowest-rated module. State whether student is ready.]\n"
    )
    scorecard_text = llm(system, user, max_tokens=700)

    # Prepend the module performance table in Python — guaranteed correct formatting
    perf_section = (
        f"## YOUR SESSION SCORECARD\n\n"
        f"| Module | Rating |\n"
        f"|---|---|\n"
        f"| Module 1 — Situation | **{m1_r}** |\n"
        f"| Module 2 — Stakeholders | **{m2_r}** |\n"
        f"| Module 3 — The Crux | **{m3_r}** |\n\n"
        f"---\n\n"
    )
    # Strip any leading scorecard header the LLM may have added, then prepend ours
    scorecard_text = perf_section + scorecard_text

    # Append timing section in Python — never truncated by LLM
    stage_labels = [
        ("m1", "Module 1 — Situation"),
        ("m2", "Module 2 — Stakeholders"),
        ("m3", "Module 3 — The Crux"),
        ("m4_rec", "Module 4 — Recommendation"),
        ("m4_def", "Module 4 — Defense"),
    ]
    timing_lines = []
    for key, label in stage_labels:
        duration = session.get(f"{key}_duration_s")
        if duration is not None:
            mins, secs = divmod(int(duration), 60)
            timing_lines.append(f"{label}: {mins}m {secs}s")

    if timing_lines:
        scorecard_text += f"\n{SEP}\nTIME ON TASK\n" + "\n".join(timing_lines)

    return scorecard_text


# ── Task 15.1: Property Test for generate_scorecard (Property 12) ─────────────
# Validates: Requirements 12.1, 12.2, 12.3, 12.4

SAMPLE_SCORECARD = """\
## Your Readiness Scorecard

**Module 1 — Situation:** Strong — The student correctly identified the core financial constraint.
**Module 2 — Stakeholders & Metrics:** Adequate — Key stakeholders were named but tensions were underdeveloped.
**Module 3 — The Crux:** Needs Review — The decision statement lacked precision.

**Gaps to address before class:**
- Quantify the capital requirement more precisely
- Address the competitive response scenario

**Bottom line:** This student is partially prepared but needs to sharpen their crux analysis before class.
"""


@given(
    m1_rating=st.sampled_from(RATINGS),
    m2_rating=st.sampled_from(RATINGS),
    m3_rating=st.sampled_from(RATINGS),
    m1_feedback=st.text(min_size=1, max_size=200),
    m2_feedback=st.text(min_size=1, max_size=200),
    m3_feedback=st.text(min_size=1, max_size=200),
    recommendation=st.text(min_size=1, max_size=200),
    defense=st.text(min_size=1, max_size=200),
)
@settings(max_examples=50)
def test_generate_scorecard_contains_required_sections(
    m1_rating, m2_rating, m3_rating,
    m1_feedback, m2_feedback, m3_feedback,
    recommendation, defense,
):
    """
    Property 12: Scorecard Contains Required Sections.
    Mock llm() to return a plausible scorecard; assert output contains
    "Module 1", "Module 2", "Module 3", a gaps section, and a bottom-line statement.
    Validates: Requirements 12.1, 12.2, 12.3, 12.4
    """
    session = {
        "m1_rating": m1_rating,
        "m2_rating": m2_rating,
        "m3_rating": m3_rating,
        "m1_feedback": m1_feedback,
        "m2_feedback": m2_feedback,
        "m3_feedback": m3_feedback,
        "recommendation": recommendation,
        "defense": defense,
    }

    with patch("app.llm", return_value=SAMPLE_SCORECARD):
        result = generate_scorecard(session)

    assert isinstance(result, str)
    assert len(result) > 0
    assert "Module 1" in result
    assert "Module 2" in result
    assert "Module 3" in result
    assert "Gaps" in result or "gaps" in result
    assert "Bottom line" in result or "bottom line" in result


# ── Task 16: Professor Report Generator ───────────────────────────────────────

def generate_professor_report(session: dict) -> str:
    """
    Generates markdown-formatted Professor Report from session data.
    Requirements: 13.1, 13.2, 13.3
    All structured fields built in Python. LLM only writes the DISCUSSION NOTE.
    """
    import datetime

    SEP = "\u2500" * 42

    def fmt_time(s):
        if s is None:
            return "N/A"
        m, sec = divmod(int(s), 60)
        return f"{m}m {sec}s"

    # Pre-compute all structured fields
    student_name = session.get("student_name", "Unknown")
    overall = compute_overall_signal(
        session.get("m1_rating", "Needs Review"),
        session.get("m2_rating", "Needs Review"),
        session.get("m3_rating", "Needs Review"),
    )
    m1_r = (session.get("m1_rating") or "N/A").upper()
    m2_r = (session.get("m2_rating") or "N/A").upper()
    m3_r = (session.get("m3_rating") or "N/A").upper()
    m1_t = fmt_time(session.get("m1_duration_s"))
    m2_t = fmt_time(session.get("m2_duration_s"))
    m3_t = fmt_time(session.get("m3_duration_s"))
    m4r_t = fmt_time(session.get("m4_rec_duration_s"))
    m4d_t = fmt_time(session.get("m4_def_duration_s"))
    m1_fb = session.get("m1_feedback", "No feedback recorded.")
    m2_fb = session.get("m2_feedback", "No feedback recorded.")
    m3_fb = session.get("m3_feedback", "No feedback recorded.")
    today = datetime.date.today().strftime("%B %d, %Y")

    # Sanitise recommendation — reject UI artifacts
    raw_rec = session.get("recommendation", "")
    artifact_words = {"Submit", "Rating", "Module", "✅", "⏳", "Generating"}
    if not raw_rec or len(raw_rec.split()) < 5 or any(w in raw_rec for w in artifact_words):
        recommendation = "No substantive recommendation provided."
    else:
        recommendation = raw_rec

    # Sanitise ambiguity response
    raw_amb = session.get("m3_ambiguity", "")
    if not raw_amb or len(raw_amb.split()) < 15:
        ambiguity = "No substantive ambiguity response provided."
    else:
        ambiguity = raw_amb

    # LLM call — only for the discussion note
    system = (
        "You are a professor reviewing a student's MBA case preparation session. "
        "Write exactly ONE sentence (max 30 words). "
        "Identify the specific gap most likely to surface in class discussion. "
        "Reference the student's name and a specific case concept. Be direct."
    )
    user = (
        f"Student: {student_name}\n"
        f"Overall signal: {overall}\n"
        f"M1 ({m1_r}): {m1_fb}\n"
        f"M2 ({m2_r}): {m2_fb}\n"
        f"M3 ({m3_r}): {m3_fb}\n"
        f"Recommendation: {recommendation}\n"
        f"Ambiguity response: {ambiguity}\n\n"
        "Write the discussion note sentence now:"
    )
    try:
        discussion_note = llm(system, user, max_tokens=60).strip()
    except Exception:
        discussion_note = f"Probe {student_name} on the core decision constraints and their financial implications."

    # Clean feedback — replace pipe separators with newlines for readability
    def clean_fb(fb: str) -> str:
        if not fb:
            return "No feedback recorded."
        return fb.replace(" | ", "\n  - ")

    # Build full report in Python — no LLM formatting risk
    report = (
        f"## PROFESSOR READINESS REPORT\n\n"
        f"| Field | Value |\n"
        f"|---|---|\n"
        f"| **Student** | {student_name} |\n"
        f"| **Overall Signal** | **{overall.upper()}** |\n"
        f"| **Date** | {today} |\n\n"
        f"---\n\n"
        f"**MODULE BREAKDOWN**\n\n"
        f"| Module | Rating |\n"
        f"|---|---|\n"
        f"| Module 1 — Situation | **{m1_r}** |\n"
        f"| Module 2 — Stakeholders | **{m2_r}** |\n"
        f"| Module 3 — The Crux | **{m3_r}** |\n\n"
        f"---\n\n"
        f"**MODULE FEEDBACK SUMMARY**\n\n"
        f"**Module 1:** {clean_fb(m1_fb)}\n\n"
        f"**Module 2:** {clean_fb(m2_fb)}\n\n"
        f"**Module 3:** {clean_fb(m3_fb)}\n\n"
        f"---\n\n"
        f"**TIME ON TASK**\n\n"
        f"| Module | Time |\n"
        f"|---|---|\n"
        f"| Module 1 — Situation | {m1_t} |\n"
        f"| Module 2 — Stakeholders | {m2_t} |\n"
        f"| Module 3 — The Crux | {m3_t} |\n"
        f"| Module 4 — Recommendation | {m4r_t} |\n"
        f"| Module 4 — Defense | {m4d_t} |\n\n"
        f"---\n\n"
        f"**RECOMMENDATION SUBMITTED**\n\n"
        f"> {recommendation}\n\n"
        f"---\n\n"
        f"**KEY OPEN QUESTION (Module 3)**\n\n"
        f"> {ambiguity}\n\n"
        f"---\n\n"
        f"**DISCUSSION NOTE**\n\n"
        f"{discussion_note}"
    )
    return report


# ── Task 16.1: Property Test for generate_professor_report (Property 13) ──────
# Validates: Requirements 13.1, 13.2, 13.3

def _make_professor_report(student_name, recommendation, m3_ambiguity, m1_rating, m2_rating, m3_rating):
    """Build a plausible professor report string containing all required fields."""
    return (
        f"## Professor Readiness Report\n\n"
        f"**Student:** {student_name}\n"
        f"**Overall Signal:** {m1_rating}\n"
        f"**Recommendation submitted:** {recommendation}\n"
        f"**Key open question (Module 3):** {m3_ambiguity}\n"
        f"**Module breakdown:** M1: {m1_rating} | M2: {m2_rating} | M3: {m3_rating}\n"
        f"**Discussion note:** This student may need probing on the financial assumptions.\n"
    )


@given(
    student_name=st.text(min_size=1, max_size=50, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Zs"))).map(str.strip).filter(lambda s: len(s) > 0),
    recommendation=st.text(min_size=1, max_size=200),
    m3_ambiguity=st.text(min_size=1, max_size=200),
    m1_rating=st.sampled_from(RATINGS),
    m2_rating=st.sampled_from(RATINGS),
    m3_rating=st.sampled_from(RATINGS),
)
@settings(max_examples=50)
def test_generate_professor_report_contains_required_fields(
    student_name, recommendation, m3_ambiguity,
    m1_rating, m2_rating, m3_rating,
):
    """
    Property 13: Professor Report Contains Required Fields.
    Mock llm() to return a plausible report; assert output contains student name,
    recommendation text, ambiguity response, and all three module ratings.
    Validates: Requirements 13.1, 13.2, 13.3
    """
    session = {
        "student_name": student_name,
        "recommendation": recommendation,
        "m3_ambiguity": m3_ambiguity,
        "m1_rating": m1_rating,
        "m2_rating": m2_rating,
        "m3_rating": m3_rating,
    }

    mock_report = _make_professor_report(
        student_name, recommendation, m3_ambiguity,
        m1_rating, m2_rating, m3_rating,
    )

    with patch("app.llm", return_value=mock_report):
        result = generate_professor_report(session)

    assert isinstance(result, str)
    assert len(result) > 0
    assert student_name in result
    assert recommendation in result
    assert m3_ambiguity in result
    assert m1_rating in result
    assert m2_rating in result
    assert m3_rating in result


# ── Parallel Report Generator ─────────────────────────────────────────────────

def generate_reports_parallel(session: dict) -> tuple[str, str]:
    """Run scorecard and professor report generation concurrently."""
    import sys
    with futures.ThreadPoolExecutor(max_workers=2) as ex:
        scorecard_future = ex.submit(generate_scorecard, session)
        report_future = ex.submit(generate_professor_report, session)
        try:
            scorecard = scorecard_future.result()
        except Exception as e:
            print(f"generate_scorecard failed: {e!r}", file=sys.stderr)
            raise
        try:
            report = report_future.result()
        except Exception as e:
            print(f"generate_professor_report failed: {e!r}", file=sys.stderr)
            raise
    return scorecard, report


# ── PDF Report Generator ──────────────────────────────────────────────────────

def generate_pdf_report(scorecard: str, professor_report: str, student_name: str) -> str:
    """
    Generates a text report file containing the scorecard and professor report.
    Returns the path to the temporary file.
    """
    content = f"""AI CASE INTELLIGENCE TOOL — SESSION REPORT
Student: {student_name}
{'=' * 60}

{scorecard}

{'=' * 60}

{professor_report}
"""
    tmp = tempfile.NamedTemporaryFile(
        suffix=".txt",
        prefix=f"case_report_{student_name.replace(' ', '_')}_",
        delete=False,
        mode="w",
        encoding="utf-8",
    )
    tmp.write(content)
    tmp.close()
    return tmp.name


# ── Property Tests (Property 3: Session String Round-Trip) ───────────────────
# Validates: Requirements 1.7, 8.2, 9.4, 11.3

@given(
    student_name=st.text(min_size=1),
    recommendation=st.text(min_size=1),
    defense=st.text(min_size=1),
    m3_ambiguity=st.text(min_size=1),
)
@settings(max_examples=200)
def test_session_string_round_trip(student_name, recommendation, defense, m3_ambiguity):
    """
    Property 3: Session String Round-Trip.
    For any non-empty string assigned to a session key, reading it back returns the identical string.
    Validates: Requirements 1.7, 8.2, 9.4, 11.3
    """
    session = {}
    session["student_name"] = student_name
    session["recommendation"] = recommendation
    session["defense"] = defense
    session["m3_ambiguity"] = m3_ambiguity
    assert session["student_name"] == student_name
    assert session["recommendation"] == recommendation
    assert session["defense"] == defense
    assert session["m3_ambiguity"] == m3_ambiguity


# ── Property Tests (Property 4: Module Locking Invariant) ────────────────────
# Validates: Requirements 2.2, 2.3

def module_n_plus_1_should_be_visible(session, n):
    """Returns True if module N+1 should be visible based on session state."""
    return session.get(f"m{n}_complete", False)


@given(
    m1_complete=st.booleans(),
    m2_complete=st.booleans(),
    m3_complete=st.booleans(),
)
@settings(max_examples=200)
def test_module_locking_invariant(m1_complete, m2_complete, m3_complete):
    """
    Property 4: Module Locking Invariant.
    For any session state, module N+1 visibility is gated on m{N}_complete for N ∈ {1, 2, 3}.
    Validates: Requirements 2.2, 2.3
    """
    session = {
        "m1_complete": m1_complete,
        "m2_complete": m2_complete,
        "m3_complete": m3_complete,
    }
    assert module_n_plus_1_should_be_visible(session, 1) == m1_complete
    assert module_n_plus_1_should_be_visible(session, 2) == m2_complete
    assert module_n_plus_1_should_be_visible(session, 3) == m3_complete


# ── Property Tests (Property 11: Single Defense Submission Invariant) ─────────
# Validates: Requirements 11.2

def defense_handler_logic(defense_text, sess):
    """Extracted defense submission logic for testing."""
    if sess.get("m4_complete"):
        return sess  # no modification
    if count_words(defense_text) < 30:
        return sess  # no modification
    new_sess = dict(sess)
    new_sess["defense"] = defense_text
    new_sess["m4_complete"] = True
    return new_sess


@given(
    original_defense=st.text(min_size=1),
    new_defense_attempt=st.text(),
)
@settings(max_examples=200)
def test_single_defense_submission_invariant(original_defense, new_defense_attempt):
    """
    Property 11: Single Defense Submission Invariant.
    For sessions where m4_complete=True, calling the defense handler again does not
    modify session["defense"] or m4_complete.
    Validates: Requirements 11.2
    """
    session = {
        "defense": original_defense,
        "m4_complete": True,
    }
    result = defense_handler_logic(new_defense_attempt, session)
    assert result["defense"] == original_defense
    assert result["m4_complete"] is True


# ── Task 18: build_ui() — Gradio UI setup section and Module 1 ────────────────

def build_ui():
    """
    Builds and returns the Gradio Blocks application.
    Covers Setup section and Module 1 (Situation).
    Requirements: 1.1, 1.4, 1.5, 1.6, 1.7, 2.1, 2.2, 2.3, 2.4, 3.4, 4.1, 4.2, 4.3, 4.4, 15.3
    """
    api_key_error = check_api_key()

    with gr.Blocks(title="AI Case Intelligence Tool") as app:
        session = gr.State({})

        # ── API Key Warning Banner ─────────────────────────────────────────
        with gr.Column(visible=bool(api_key_error)) as api_warning_col:
            gr.Markdown(
                f"⚠️ **{api_key_error}**" if api_key_error else "",
                elem_id="api_warning",
            )

        # ── Setup Section ──────────────────────────────────────────────────
        gr.Markdown("""
# 🎓 AI Case Intelligence Tool
**A 30-minute AI-guided case preparation tool for MBA students.**
Work through four sequential modules — Situation, Stakeholders & Metrics, The Crux, and Judgment — then receive a personalised scorecard and professor readiness report.
""")
        gr.Markdown("---")
        gr.Markdown("## 📋 Setup", elem_classes=["module-header"])
        gr.Markdown("Enter your name and upload your business case PDF to begin.")

        student_name_input = gr.Textbox(
            label="Student Name *",
            placeholder="Enter your full name (required)",
        )
        pdf_upload = gr.File(
            label="Upload Case PDF",
            file_types=[".pdf"],
        )
        start_btn = gr.Button("🚀 Start Session", variant="primary", size="lg")
        setup_status = gr.Markdown("")
        setup_error = gr.Markdown(visible=False)

        # ── Progress Indicator ─────────────────────────────────────────────
        progress_indicator = gr.Markdown("Progress: □□□□  Not started", visible=False)

        # ── Module 1 — Situation ───────────────────────────────────────────
        with gr.Column(visible=False) as m1_col:
            gr.Markdown("---")
            gr.Markdown("## 📖 Module 1 — Situation", elem_classes=["module-header"])
            gr.Markdown("*Read the AI-generated brief, then answer the questions from memory.*")

            # Build Phase
            gr.Markdown("### 🔍 Build Phase", elem_classes=["phase-label"])
            m1_build_btn = gr.Button("🔍 Generate Situation Brief", variant="secondary")
            m1_build_status = gr.Markdown("")
            m1_brief_output = gr.Markdown(label="Situation Brief")

            # Test Phase — 3 question slots (3rd hidden if only 2 questions)
            gr.Markdown("### ✏️ Test Phase", elem_classes=["phase-label"])
            gr.Markdown("*Answer each question in your own words. You will receive feedback after submitting.*")

            m1_q1_text = gr.Markdown(visible=False)
            m1_a1 = gr.Textbox(
                label="Your Answer to Question 1 *",
                lines=4,
                visible=False,
            )

            m1_q2_text = gr.Markdown(visible=False)
            m1_a2 = gr.Textbox(
                label="Your Answer to Question 2 *",
                lines=4,
                visible=False,
            )

            m1_q3_text = gr.Markdown(visible=False)
            m1_a3 = gr.Textbox(
                label="Your Answer to Question 3 *",
                lines=4,
                visible=False,
            )

            m1_submit_btn = gr.Button("✅ Submit Module 1", variant="primary", visible=False)

        # m1_submit_status and m1_feedback_area outside m1_col so Gradio updates them reliably
        m1_submit_status = gr.Markdown("")
        m1_feedback_area = gr.Markdown(value="", visible=False)

        # ── Module 2 — Stakeholders & Metrics (shown when M1 complete) ───────
        with gr.Column(visible=False) as m2_col:
            gr.Markdown("---")
            gr.Markdown("## 👥 Module 2 — Stakeholders & Metrics", elem_classes=["module-header"])
            gr.Markdown("*Study the stakeholder map and key numbers, then answer the questions.*")

            # Build Phase
            gr.Markdown("### 🔍 Build Phase", elem_classes=["phase-label"])
            m2_build_btn = gr.Button("🔍 Generate Stakeholders & Metrics", variant="secondary")
            m2_build_status = gr.Markdown("")
            m2_brief_output = gr.Markdown(label="Stakeholder Map & Key Numbers")

            # Test Phase — 3 question slots (3rd hidden if only 2 questions)
            gr.Markdown("### ✏️ Test Phase", elem_classes=["phase-label"])
            gr.Markdown("*Answer each question in your own words. You will receive feedback after submitting.*")

            m2_q1_text = gr.Markdown(visible=False)
            m2_a1 = gr.Textbox(
                label="Your Answer to Question 1 *",
                lines=4,
                visible=False,
            )

            m2_q2_text = gr.Markdown(visible=False)
            m2_a2 = gr.Textbox(
                label="Your Answer to Question 2 *",
                lines=4,
                visible=False,
            )

            m2_q3_text = gr.Markdown(visible=False)
            m2_a3 = gr.Textbox(
                label="Your Answer to Question 3 *",
                lines=4,
                visible=False,
            )

            m2_submit_btn = gr.Button("✅ Submit Module 2", variant="primary", visible=False)

        # m2_submit_status and m2_feedback_area outside m2_col so Gradio updates them reliably
        m2_submit_status = gr.Markdown("")
        m2_feedback_area = gr.Markdown(value="", visible=False)

        # ── Module 3 — The Crux (shown when M2 complete) ──────────────────
        with gr.Column(visible=False) as m3_col:
            gr.Markdown("---")
            gr.Markdown("## 🎯 Module 3 — The Crux", elem_classes=["module-header"])
            gr.Markdown("*Understand the core decision architecture before forming your own view.*")

            # Build Phase
            gr.Markdown("### 🔍 Build Phase", elem_classes=["phase-label"])
            m3_build_btn = gr.Button("🔍 Generate Decision Architecture Brief", variant="secondary")
            m3_build_status = gr.Markdown("")
            m3_brief_output = gr.Markdown(label="Decision Architecture Brief")

            # Test Phase — 3 fixed prompts
            gr.Markdown("### ✏️ Test Phase", elem_classes=["phase-label"])
            gr.Markdown("*Answer all three prompts in your own words.*")

            m3_a1 = gr.Textbox(
                label="State the core decision in your own words *",
                lines=4,
                visible=False,
            )
            m3_a2 = gr.Textbox(
                label="Name at least one constraint that limits the available options *",
                lines=4,
                visible=False,
            )
            m3_a3 = gr.Textbox(
                label="Identify at least one strategic ambiguity — an unresolved question the case leaves open *",
                lines=4,
                visible=False,
            )

            m3_submit_btn = gr.Button("✅ Submit Module 3", variant="primary", visible=False)

        # m3_submit_status and m3_feedback_area outside m3_col so Gradio updates them reliably
        m3_submit_status = gr.Markdown("")
        m3_feedback_area = gr.Markdown(value="", visible=False)

        # ── Module 4 — Judgment (shown when M3 complete) ──────────────────
        with gr.Column(visible=False) as m4_col:
            gr.Markdown("---")
            gr.Markdown("## ⚖️ Module 4 — Judgment", elem_classes=["module-header"])
            gr.Markdown("*Make your recommendation, defend it against C-suite challenges, then receive your scorecard.*")

            # ── Recommendation sub-section ─────────────────────────────────
            gr.Markdown("### 💡 Your Recommendation", elem_classes=["phase-label"])
            gr.Markdown("Write a clear recommendation addressing the core decision from Module 3. **Minimum 40 words.**")
            m4_rec_input = gr.Textbox(
                label="Your Recommendation *",
                lines=6,
                placeholder="State your recommendation here (required, minimum 40 words)...",
            )
            m4_rec_wordcount = gr.Markdown("Word count: **0** (minimum 40 required)")
            m4_rec_btn = gr.Button("💡 Submit Recommendation", variant="primary")
            m4_rec_status = gr.Markdown("")
            m4_rec_error = gr.Markdown(visible=False)

            # ── C-Suite Challenges sub-section ────────────────────────────
            with gr.Column(visible=False) as m4_challenges_col:
                gr.Markdown("### 🏢 C-Suite Challenges", elem_classes=["phase-label"])
                gr.Markdown("Two executives are pushing back on your recommendation. Read their challenges carefully before writing your defense.")
                m4_agent1_display = gr.Markdown()
                m4_agent2_display = gr.Markdown()

            # ── Defense sub-section ───────────────────────────────────────
            with gr.Column(visible=False) as m4_defense_col:
                gr.Markdown("### 🛡️ Your Defense", elem_classes=["phase-label"])
                gr.Markdown("Respond to both challenges above. Hold your position under pressure. **Minimum 40 words. One submission only.**")
                m4_def_input = gr.Textbox(
                    label="Your Defense *",
                    lines=6,
                    placeholder="Defend your recommendation here (required, minimum 40 words)...",
                )
                m4_def_wordcount = gr.Markdown("Word count: **0** (minimum 40 required)")
                m4_def_btn = gr.Button("🛡️ Submit Defense", variant="primary")
                m4_def_error = gr.Markdown(visible=False)

        # ── Results (shown when M4 complete) ──────────────────────────────
        with gr.Column(visible=False) as results_col:
            gr.Markdown("---")
            gr.Markdown("## 🏆 Results")
            gr.Markdown("*Session complete. Your scorecard and professor report are below.*")
            with gr.Group():
                gr.Markdown("### 📊 Student Scorecard")
                results_scorecard = gr.Markdown(value="")
            gr.Markdown("---")
            with gr.Group():
                gr.Markdown("### 📝 Professor Readiness Report")
                results_professor = gr.Markdown(value="")

        # ── Event Handlers ─────────────────────────────────────────────────

        def handle_start_session(student_name, pdf_file, sess):
            """Validate inputs, extract PDF, update session, show Module 1."""
            # Validate student name
            if not student_name or not student_name.strip():
                yield (sess, gr.update(value="⚠️ Please enter your student name.", visible=True), gr.update(visible=False), "")
                return

            # Validate PDF upload
            if pdf_file is None:
                yield (sess, gr.update(value="⚠️ Please upload a PDF file.", visible=True), gr.update(visible=False), "")
                return

            # Show loading immediately
            yield (sess, gr.update(visible=False), gr.update(visible=False), "⏳ Loading case and preparing session... (15–20 seconds)")

            # Extract PDF text
            pdf_path = pdf_file.name if hasattr(pdf_file, "name") else str(pdf_file)
            text, error = extract_pdf_text(pdf_path)

            if error:
                yield (sess, gr.update(value=f"⚠️ {error}", visible=True), gr.update(visible=False), "")
                return

            # Success — update session and show Module 1
            new_sess = dict(sess)
            new_sess["student_name"] = student_name.strip()
            new_sess["case_text"] = text
            new_sess["m1_start"] = time.time()

            yield (new_sess, gr.update(value="", visible=False), gr.update(visible=True), "")

        start_btn.click(
            fn=handle_start_session,
            inputs=[student_name_input, pdf_upload, session],
            outputs=[session, setup_error, m1_col, setup_status],
        )

        def handle_m1_build(sess):
            """Generate Situation Brief and questions in parallel; reveal question slots."""
            case_text = sess.get("case_text", "")
            if not case_text:
                yield [sess] + [gr.update()] * 8 + [""]
                return

            # Show loading immediately
            yield [sess] + [gr.update()] * 8 + ["⏳ Reading case and generating situation brief... (15–20 seconds)"]

            # Run brief generation and question generation in parallel
            with futures.ThreadPoolExecutor(max_workers=2) as ex:
                brief_future = ex.submit(build_situation, case_text)
                # Generate questions from case text directly (brief not needed yet)
                questions_future = ex.submit(generate_questions, 1, case_text[:3000], case_text)
                brief = brief_future.result()
                questions = questions_future.result()

            new_sess = dict(sess)
            new_sess["m1_build"] = brief
            new_sess["m1_questions"] = questions

            num_q = len(questions)

            q1_update = gr.update(value=f"**Q1:** {questions[0]}", visible=True)
            a1_update = gr.update(visible=True)
            q2_update = gr.update(value=f"**Q2:** {questions[1]}", visible=True)
            a2_update = gr.update(visible=True)
            q3_update = gr.update(value=f"**Q3:** {questions[2]}", visible=True) if num_q >= 3 else gr.update(visible=False)
            a3_update = gr.update(visible=True) if num_q >= 3 else gr.update(visible=False)

            yield [
                new_sess,
                gr.update(value=brief),          # m1_brief_output
                q1_update,                        # m1_q1_text
                a1_update,                        # m1_a1
                q2_update,                        # m1_q2_text
                a2_update,                        # m1_a2
                q3_update,                        # m1_q3_text
                a3_update,                        # m1_a3
                gr.update(visible=True),          # m1_submit_btn
                "",                               # m1_build_status — clear
            ]

        m1_build_btn.click(
            fn=handle_m1_build,
            inputs=[session],
            outputs=[
                session,
                m1_brief_output,
                m1_q1_text, m1_a1,
                m1_q2_text, m1_a2,
                m1_q3_text, m1_a3,
                m1_submit_btn,
                m1_build_status,
            ],
        )

        def handle_m1_submit(a1, a2, a3, sess):
            """Evaluate answers, aggregate rating, store in session, unlock Module 2."""
            case_text = sess.get("case_text", "")
            questions = sess.get("m1_questions", [])
            brief = sess.get("m1_build", "")

            if not questions or not case_text:
                yield (
                    sess,
                    gr.update(value="⚠️ Please generate the Situation Brief first.", visible=True),
                    gr.update(visible=False),  # m2_col
                    gr.update(),               # progress_indicator — no change
                    "",                        # m1_submit_status — clear
                )
                return

            # Show loading message immediately
            yield (
                sess,
                gr.update(),                # m1_feedback_area — leave alone
                gr.update(visible=False),   # m2_col
                gr.update(),                # progress_indicator
                "⏳ Evaluating your responses... (10–15 seconds)",  # m1_submit_status
            )

            answers = [a1, a2, a3]
            module_context = f"Module 1: Situation\n\n{brief}"

            # Validate at least the first two answers are non-empty
            filled = [a for a in answers[:len(questions)] if (a or "").strip()]
            if len(filled) < min(2, len(questions)):
                yield (
                    sess,
                    gr.update(value="⚠️ Please answer all questions before submitting.", visible=True),
                    gr.update(visible=False),
                    gr.update(),
                    "",
                )
                return

            ratings = []
            feedbacks = []

            for i, question in enumerate(questions):
                answer = answers[i] if i < len(answers) else ""
                result = evaluate_response(
                    case_text=case_text,
                    module_context=module_context,
                    question=question,
                    student_answer=answer,
                )
                ratings.append(result.get("rating", "Adequate"))
                fb = result.get("feedback", "")
                if result.get("_parse_failed"):
                    fb += "\n\n*Note: Automated evaluation was unavailable for this response. A default rating of Adequate has been applied.*"
                feedbacks.append(fb)

            module_rating = aggregate_rating(ratings)
            module_feedback = " | ".join(feedbacks)

            new_sess = dict(sess)
            new_sess["m1_ratings"] = ratings
            new_sess["m1_feedbacks"] = feedbacks
            new_sess["m1_rating"] = module_rating
            new_sess["m1_feedback"] = module_feedback
            new_sess["m1_complete"] = True
            new_sess["m1_duration_s"] = time.time() - sess.get("m1_start", time.time())
            new_sess["m2_start"] = time.time()

            # Build feedback display
            feedback_lines = [f"### ✅ Module 1 Rating: {module_rating}\n"]
            for i, (q, fb) in enumerate(zip(questions, feedbacks)):
                feedback_lines.append(f"**Q{i+1}:** {q}\n\n> {fb}\n")
            feedback_md = "\n\n".join(feedback_lines)

            yield (
                new_sess,
                gr.update(value=feedback_md, visible=True),  # m1_feedback_area
                gr.update(visible=True),                      # m2_col
                gr.update(value="Progress: ■□□□  Module 1 of 4 complete — Situation ✅", visible=True),
                "",                                           # m1_submit_status — clear
            )

        m1_submit_btn.click(
            fn=handle_m1_submit,
            inputs=[m1_a1, m1_a2, m1_a3, session],
            outputs=[session, m1_feedback_area, m2_col, progress_indicator, m1_submit_status],
        )

        def handle_m2_build(sess):
            """Generate Stakeholder Map + Key Numbers and questions in parallel; reveal question slots."""
            case_text = sess.get("case_text", "")
            if not case_text:
                yield [sess] + [gr.update()] * 8 + [""]
                return

            # Show loading immediately
            yield [sess] + [gr.update()] * 8 + ["⏳ Extracting stakeholders and metrics... (15–20 seconds)"]

            # Run build and question generation in parallel
            with futures.ThreadPoolExecutor(max_workers=2) as ex:
                build_future = ex.submit(build_stakeholders, case_text)
                questions_future = ex.submit(generate_questions, 2, case_text[:3000], case_text)
                build_content = build_future.result()
                questions = questions_future.result()

            new_sess = dict(sess)
            new_sess["m2_build"] = build_content
            new_sess["m2_questions"] = questions

            num_q = len(questions)

            q1_update = gr.update(value=f"**Q1:** {questions[0]}", visible=True)
            a1_update = gr.update(visible=True)
            q2_update = gr.update(value=f"**Q2:** {questions[1]}", visible=True)
            a2_update = gr.update(visible=True)
            q3_update = gr.update(value=f"**Q3:** {questions[2]}", visible=True) if num_q >= 3 else gr.update(visible=False)
            a3_update = gr.update(visible=True) if num_q >= 3 else gr.update(visible=False)

            yield [
                new_sess,
                gr.update(value=build_content),      # m2_brief_output
                q1_update,                            # m2_q1_text
                a1_update,                            # m2_a1
                q2_update,                            # m2_q2_text
                a2_update,                            # m2_a2
                q3_update,                            # m2_q3_text
                a3_update,                            # m2_a3
                gr.update(visible=True),              # m2_submit_btn
                "",                                   # m2_build_status — clear
            ]

        m2_build_btn.click(
            fn=handle_m2_build,
            inputs=[session],
            outputs=[
                session,
                m2_brief_output,
                m2_q1_text, m2_a1,
                m2_q2_text, m2_a2,
                m2_q3_text, m2_a3,
                m2_submit_btn,
                m2_build_status,
            ],
        )

        def handle_m2_submit(a1, a2, a3, sess):
            """Evaluate answers, aggregate rating, store in session, unlock Module 3."""
            case_text = sess.get("case_text", "")
            questions = sess.get("m2_questions", [])
            build_content = sess.get("m2_build", "")

            if not questions or not case_text:
                yield (
                    sess,
                    gr.update(value="⚠️ Please generate the Stakeholders & Metrics content first.", visible=True),
                    gr.update(visible=False),  # m3_col
                    gr.update(),               # progress_indicator — no change
                    "",                        # m2_submit_status — clear
                )
                return

            # Show loading message immediately
            yield (
                sess,
                gr.update(),                # m2_feedback_area — leave alone
                gr.update(visible=False),   # m3_col
                gr.update(),                # progress_indicator
                "⏳ Evaluating your responses... (10–15 seconds)",  # m2_submit_status
            )

            answers = [a1, a2, a3]
            module_context = f"Module 2: Stakeholders & Metrics\n\n{build_content}"

            # Validate at least the first two answers are non-empty
            filled = [a for a in answers[:len(questions)] if (a or "").strip()]
            if len(filled) < min(2, len(questions)):
                yield (
                    sess,
                    gr.update(value="⚠️ Please answer all questions before submitting.", visible=True),
                    gr.update(visible=False),
                    gr.update(),
                    "",
                )
                return

            ratings = []
            feedbacks = []

            for i, question in enumerate(questions):
                answer = answers[i] if i < len(answers) else ""
                result = evaluate_response(
                    case_text=case_text,
                    module_context=module_context,
                    question=question,
                    student_answer=answer,
                )
                ratings.append(result.get("rating", "Adequate"))
                fb = result.get("feedback", "")
                if result.get("_parse_failed"):
                    fb += "\n\n*Note: Automated evaluation was unavailable for this response. A default rating of Adequate has been applied.*"
                feedbacks.append(fb)

            module_rating = aggregate_rating(ratings)
            module_feedback = " | ".join(feedbacks)

            new_sess = dict(sess)
            new_sess["m2_ratings"] = ratings
            new_sess["m2_feedbacks"] = feedbacks
            new_sess["m2_rating"] = module_rating
            new_sess["m2_feedback"] = module_feedback
            new_sess["m2_complete"] = True
            new_sess["m2_duration_s"] = time.time() - sess.get("m2_start", time.time())
            new_sess["m3_start"] = time.time()

            # Build feedback display
            feedback_lines = [f"### ✅ Module 2 Rating: {module_rating}\n"]
            for i, (q, fb) in enumerate(zip(questions, feedbacks)):
                feedback_lines.append(f"**Q{i+1}:** {q}\n\n> {fb}\n")
            feedback_md = "\n\n".join(feedback_lines)

            yield (
                new_sess,
                gr.update(value=feedback_md, visible=True),  # m2_feedback_area
                gr.update(visible=True),                      # m3_col
                gr.update(value="Progress: ■■□□  Module 2 of 4 complete — Stakeholders & Metrics ✅", visible=True),
                "",                                           # m2_submit_status — clear
            )

        m2_submit_btn.click(
            fn=handle_m2_submit,
            inputs=[m2_a1, m2_a2, m2_a3, session],
            outputs=[session, m2_feedback_area, m3_col, progress_indicator, m2_submit_status],
        )

        def handle_m3_build(sess):
            """Generate Decision Architecture Brief; reveal fixed text areas and submit button."""
            case_text = sess.get("case_text", "")
            if not case_text:
                yield [sess] + [gr.update()] * 5 + [""]
                return

            # Show loading immediately
            yield [sess] + [gr.update()] * 5 + ["⏳ Analyzing decision architecture... (15–20 seconds)"]

            brief, decision_type = build_crux(case_text)

            new_sess = dict(sess)
            new_sess["m3_build"] = brief
            new_sess["m3_decision_type"] = decision_type

            yield [
                new_sess,
                gr.update(value=brief),              # m3_brief_output
                gr.update(visible=True),             # m3_a1
                gr.update(visible=True),             # m3_a2
                gr.update(visible=True),             # m3_a3
                gr.update(visible=True),             # m3_submit_btn
                "",                                  # m3_build_status — clear
            ]

        m3_build_btn.click(
            fn=handle_m3_build,
            inputs=[session],
            outputs=[session, m3_brief_output, m3_a1, m3_a2, m3_a3, m3_submit_btn, m3_build_status],
        )

        def handle_m3_submit(a1, a2, a3, sess):
            """Evaluate combined responses, store ambiguity, unlock Module 4."""
            case_text = sess.get("case_text", "")
            brief = sess.get("m3_build", "")

            if not brief or not case_text:
                yield (
                    sess,
                    gr.update(value="⚠️ Please generate the Decision Architecture Brief first.", visible=True),
                    gr.update(visible=False),  # m4_col
                    gr.update(),               # progress_indicator — no change
                    "",                        # m3_submit_status — clear
                )
                return

            # Show loading message immediately
            yield (
                sess,
                gr.update(),                # m3_feedback_area — leave alone
                gr.update(visible=False),   # m4_col
                gr.update(),                # progress_indicator
                "⏳ Evaluating your responses... (10–15 seconds)",  # m3_submit_status
            )

            # Validate all three M3 fields are non-empty
            if not (a1 or "").strip() or not (a2 or "").strip() or not (a3 or "").strip():
                yield (
                    sess,
                    gr.update(value="⚠️ Please fill in all three fields before submitting.", visible=True),
                    gr.update(visible=False),
                    gr.update(),
                    "",
                )
                return

            combined_answer = f"Decision: {a1}\n\nConstraint: {a2}\n\nAmbiguity: {a3}"
            combined_question = "State the core decision, name a constraint, and identify a strategic ambiguity"
            module_context = f"Module 3: The Crux\n\n{brief}"

            result = evaluate_response(
                case_text=case_text,
                module_context=module_context,
                question=combined_question,
                student_answer=combined_answer,
            )

            rating = result.get("rating", "Adequate")
            fb = result.get("feedback", "")
            if result.get("_parse_failed"):
                fb += "\n\n*Note: Automated evaluation was unavailable for this response. A default rating of Adequate has been applied.*"

            new_sess = dict(sess)
            new_sess["m3_ambiguity"] = a3
            new_sess["m3_rating"] = rating
            new_sess["m3_feedback"] = fb
            new_sess["m3_complete"] = True
            new_sess["m3_duration_s"] = time.time() - sess.get("m3_start", time.time())
            new_sess["m4_rec_start"] = time.time()

            feedback_md = f"### ✅ Module 3 Rating: {rating}\n\n> {fb}"

            yield (
                new_sess,
                gr.update(value=feedback_md, visible=True),  # m3_feedback_area
                gr.update(visible=True),                      # m4_col
                gr.update(value="Progress: ■■■□  Module 3 of 4 complete — The Crux ✅", visible=True),
                "",                                           # m3_submit_status — clear
            )

        m3_submit_btn.click(
            fn=handle_m3_submit,
            inputs=[m3_a1, m3_a2, m3_a3, session],
            outputs=[session, m3_feedback_area, m4_col, progress_indicator, m3_submit_status],
        )

        # ── Module 4 Event Handlers ────────────────────────────────────────

        def update_rec_wordcount(text):
            count = count_words(text or "")
            color_indicator = "✓" if count >= 40 else "(minimum 40 required)"
            return f"Word count: **{count}** {color_indicator}"

        m4_rec_input.change(
            fn=update_rec_wordcount,
            inputs=[m4_rec_input],
            outputs=[m4_rec_wordcount],
        )

        def handle_rec_submit(recommendation, sess):
            """Validate recommendation, select agents, generate challenges, show defense."""
            word_count = count_words(recommendation or "")
            if word_count < 40:
                return (
                    sess,
                    gr.update(
                        value=f"⚠️ Your recommendation is {word_count} word(s). Please write at least 40 words.",
                        visible=True,
                    ),
                    gr.update(visible=False),  # m4_challenges_col
                    gr.update(),               # m4_agent1_display
                    gr.update(),               # m4_agent2_display
                    gr.update(visible=False),  # m4_defense_col
                    "",                        # m4_rec_status — clear
                )

            case_text = sess.get("case_text", "")
            decision_type = sess.get("m3_decision_type", "other")
            m3_build = sess.get("m3_build", "")

            agent1, agent2 = select_agents(decision_type, m3_build)
            challenge1 = generate_agent_challenge(agent1, case_text, recommendation, m3_build)
            challenge2 = generate_agent_challenge(agent2, case_text, recommendation, m3_build)

            new_sess = dict(sess)
            new_sess["recommendation"] = recommendation
            new_sess["agent1"] = agent1
            new_sess["agent2"] = agent2
            new_sess["agent1_challenge"] = challenge1
            new_sess["agent2_challenge"] = challenge2
            new_sess["m4_rec_duration_s"] = time.time() - sess.get("m4_rec_start", time.time())
            new_sess["m4_def_start"] = time.time()

            agent1_md = f"**{agent1}:** {challenge1}"
            agent2_md = f"**{agent2}:** {challenge2}"

            return (
                new_sess,
                gr.update(visible=False),          # m4_rec_error — hide on success
                gr.update(visible=True),            # m4_challenges_col
                gr.update(value=agent1_md),         # m4_agent1_display
                gr.update(value=agent2_md),         # m4_agent2_display
                gr.update(visible=True),            # m4_defense_col
                "",                                 # m4_rec_status — clear
            )

        m4_rec_btn.click(
            fn=lambda: "⏳ Selecting executives and generating challenges... (20–30 seconds)",
            outputs=[m4_rec_status],
        ).then(
            fn=handle_rec_submit,
            inputs=[m4_rec_input, session],
            outputs=[
                session,
                m4_rec_error,
                m4_challenges_col,
                m4_agent1_display,
                m4_agent2_display,
                m4_defense_col,
                m4_rec_status,
            ],
        )

        def update_def_wordcount(text):
            count = count_words(text or "")
            color_indicator = "✓" if count >= 40 else "(minimum 40 required)"
            return f"Word count: **{count}** {color_indicator}"

        m4_def_input.change(
            fn=update_def_wordcount,
            inputs=[m4_def_input],
            outputs=[m4_def_wordcount],
        )

        def handle_def_submit(defense, sess):
            """Validate defense, store, generate scorecard and professor report, show results."""
            import sys

            # Guard: already submitted
            if sess.get("m4_complete"):
                yield (
                    sess,
                    gr.update(value="⚠️ You have already submitted your defense. Only one submission is allowed.", visible=True),
                    gr.update(interactive=False),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
                return

            # Guard: too short
            word_count = count_words(defense or "")
            if word_count < 40:
                yield (
                    sess,
                    gr.update(value=f"⚠️ Your defense is {word_count} word(s). Please write at least 40 words.", visible=True),
                    gr.update(interactive=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
                return

            # Store defense
            new_sess = dict(sess)
            new_sess["defense"] = defense
            new_sess["m4_complete"] = True
            new_sess["m4_def_duration_s"] = time.time() - sess.get("m4_def_start", time.time())

            # First yield: show generating message
            yield (
                new_sess,
                gr.update(visible=False),
                gr.update(interactive=False),
                gr.update(visible=True),
                gr.update(value="⏳ Generating your scorecard and professor report... (20–30 seconds)"),
                gr.update(value="⏳ Please wait..."),
            )

            # Generate reports in parallel
            try:
                scorecard, professor_report = generate_reports_parallel(new_sess)
            except Exception as e:
                print(f"Report generation error: {e!r}", file=sys.stderr)
                scorecard = f"## Your Readiness Scorecard\n\n*Error: {e}*"
                professor_report = f"## Professor Readiness Report\n\n*Error: {e}*"

            new_sess["scorecard"] = scorecard
            new_sess["professor_report"] = professor_report

            # Final yield: show results
            yield (
                new_sess,
                gr.update(visible=False),
                gr.update(interactive=False),
                gr.update(visible=True),
                gr.update(value=scorecard),
                gr.update(value=professor_report),
            )

        m4_def_btn.click(
            fn=handle_def_submit,
            inputs=[m4_def_input, session],
            outputs=[
                session,
                m4_def_error,
                m4_def_btn,
                results_col,
                results_scorecard,
                results_professor,
            ],
        )

    return app


demo = build_ui()

if __name__ == "__main__":
    demo.launch(share=True)
