"""
AI Email Assistant
==================
Streamlit front end + LangGraph agentic workflow + Groq LLM.

Every request (drafting, summarizing, classifying) runs through the same
LangGraph StateGraph:

    START -> detect_intent -> (conditional routing) -> draft_email
                                                    -> summarize_email   -> format_response -> END
                                                    -> classify_email
                                                    -> format_response (on error)

The app only generates text. It never sends emails.
"""

import html
import os
from datetime import datetime
from typing import List, Literal, TypedDict

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()  # reads GROQ_API_KEY from the .env file (or the real environment)

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TONES = ["Professional", "Formal", "Friendly", "Casual"]
CATEGORIES = ["Work", "Personal", "Important", "Urgent", "Promotions", "Spam", "Meetings", "Finance"]
INTENT_LABELS = {"draft": "Draft email", "summarize": "Summarize email", "classify": "Classify email"}


# =============================================================================
# 1. Structured output schemas (what the LLM must return)
# =============================================================================
class IntentResult(BaseModel):
    intent: Literal["draft", "summarize", "classify"] = Field(
        description="draft = write a new email; summarize = shorten an email; "
        "classify = categorize an email or check whether it is spam/urgent."
    )


class DraftResult(BaseModel):
    subject: str = Field(description="Concise, appropriate subject line")
    greeting: str = Field(description="Greeting line, e.g. 'Dear Mr. Sharma,'")
    body: str = Field(description="Email body only. Paragraphs separated by blank lines.")
    closing: str = Field(description="Sign-off, e.g. 'Best regards,' followed by a new line and [Your Name]")


class SummaryResult(BaseModel):
    summary: str = Field(description="2-3 sentence summary")
    main_message: str = Field(description="The single main message of the email in one sentence")
    key_points: List[str] = Field(description="Important points. Empty list if none.")
    action_items: List[str] = Field(description="Things the reader must do. Empty list if none.")
    deadlines: List[str] = Field(description="Deadlines or important dates mentioned. Empty list if none.")


class ClassificationResult(BaseModel):
    category: Literal["Work", "Personal", "Important", "Urgent", "Promotions", "Spam", "Meetings", "Finance"]
    priority: Literal["High", "Medium", "Low"] = Field(description="How urgently the email needs attention")
    reason: str = Field(description="One or two sentences explaining the classification")


# =============================================================================
# 2. LLM helpers
# =============================================================================
class MissingAPIKeyError(Exception):
    """Raised when GROQ_API_KEY is not configured."""


def get_llm(temperature: float = 0.3) -> ChatGroq:
    """Create the Groq chat model. The key is read from the environment only."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise MissingAPIKeyError(
            "GROQ_API_KEY is missing. Add your key to the .env file and restart the app."
        )
    return ChatGroq(model=MODEL_NAME, temperature=temperature, api_key=api_key)


def friendly_error(exc: Exception) -> str:
    """Turn exceptions into short messages a user can act on."""
    text = str(exc)
    low = text.lower()
    if isinstance(exc, MissingAPIKeyError):
        return text
    if "401" in low or "invalid_api_key" in low or "invalid api key" in low:
        return "The Groq API key was rejected. Check GROQ_API_KEY in your .env file."
    if "429" in low or "rate limit" in low:
        return "Groq rate limit reached. Wait a few seconds and try again."
    if "connection" in low or "timeout" in low:
        return "Could not reach the Groq API. Check your internet connection and try again."
    return f"Something went wrong while calling the model: {text[:300]}"


# =============================================================================
# 3. The three core functions
# =============================================================================
def draft_email(user_prompt: str, tone: str) -> dict:
    """Generate a complete email (subject, greeting, body, closing)."""
    system = (
        "You are an expert email writer. Write a complete, ready-to-send email from the "
        f"user's instructions. Tone: {tone}. Match the tone in word choice and level of "
        "formality. Keep it concise and clear. Do not invent facts, names or dates the user "
        "did not give; use placeholders such as [Your Name] or [Manager's Name] instead."
    )
    llm = get_llm(temperature=0.7).with_structured_output(DraftResult)
    return llm.invoke([("system", system), ("human", user_prompt)]).model_dump()


def summarize_email(email_content: str) -> dict:
    """Summarize an email into a short summary, key points, actions and deadlines."""
    system = (
        "You summarize emails accurately. Use ONLY information that appears in the email. "
        "Never invent details, names, dates or actions. If the email has no action items or "
        "deadlines, return an empty list for them."
    )
    llm = get_llm(temperature=0.1).with_structured_output(SummaryResult)
    return llm.invoke([("system", system), ("human", email_content)]).model_dump()


def classify_email(email_content: str) -> dict:
    """Classify an email into a category with a priority and a short reason."""
    system = (
        "You classify emails. Choose exactly one category from: " + ", ".join(CATEGORIES) + ". "
        "Use 'Urgent' only when immediate action is required, 'Spam' for unsolicited or "
        "suspicious messages, 'Promotions' for marketing. Set priority to High, Medium or Low "
        "based on urgency. Base your answer only on the email text."
    )
    llm = get_llm(temperature=0.0).with_structured_output(ClassificationResult)
    return llm.invoke([("system", system), ("human", email_content)]).model_dump()


def detect_intent(user_prompt: str, has_email_text: bool) -> str:
    """Ask the LLM which of the three tasks the user wants."""
    system = (
        "Decide what the user wants. Answer 'draft' if they want a new email written, "
        "'summarize' if they want an email shortened or explained, 'classify' if they want an "
        "email categorized or want to know if it is spam, urgent, or what type it is."
    )
    hint = (
        "\n(The user also pasted a separate email to process.)" if has_email_text else ""
    )
    llm = get_llm(temperature=0.0).with_structured_output(IntentResult)
    return llm.invoke([("system", system), ("human", user_prompt + hint)]).intent


# =============================================================================
# 4. LangGraph workflow
# =============================================================================
class EmailState(TypedDict, total=False):
    """Shared state passed between all nodes."""

    user_prompt: str      # what the user typed
    email_content: str    # pasted email (for summarize / classify)
    tone: str             # tone for drafting
    forced_intent: str    # set by the single-purpose pages to skip LLM detection
    intent: str           # draft | summarize | classify
    result: dict          # structured output from the chosen node
    formatted: str        # plain-text version, ready to copy
    error: str            # error message, empty when all is well


def intent_node(state: EmailState) -> dict:
    """Node 1: work out what the user wants."""
    try:
        if state.get("forced_intent"):  # Draft/Summarize/Classify pages already know the task
            return {"intent": state["forced_intent"]}
        intent = detect_intent(state["user_prompt"], bool(state.get("email_content", "").strip()))
        return {"intent": intent}
    except Exception as exc:  # noqa: BLE001 - shown to the user
        return {"error": friendly_error(exc)}


def draft_node(state: EmailState) -> dict:
    try:
        return {"result": draft_email(state["user_prompt"], state.get("tone", "Professional"))}
    except Exception as exc:  # noqa: BLE001
        return {"error": friendly_error(exc)}


def summarize_node(state: EmailState) -> dict:
    try:
        text = state.get("email_content", "").strip() or state["user_prompt"]
        return {"result": summarize_email(text)}
    except Exception as exc:  # noqa: BLE001
        return {"error": friendly_error(exc)}


def classify_node(state: EmailState) -> dict:
    try:
        text = state.get("email_content", "").strip() or state["user_prompt"]
        return {"result": classify_email(text)}
    except Exception as exc:  # noqa: BLE001
        return {"error": friendly_error(exc)}


def format_node(state: EmailState) -> dict:
    """Last node: build a plain-text version of the result for copying and history."""
    if state.get("error") or not state.get("result"):
        return {"formatted": ""}
    r, intent = state["result"], state.get("intent")
    if intent == "draft":
        text = f"Subject: {r['subject']}\n\n{r['greeting']}\n\n{r['body']}\n\n{r['closing']}"
    elif intent == "summarize":
        def bullets(items):
            return "\n".join(f"- {i}" for i in items) if items else "- None mentioned"
        text = (
            f"Summary:\n{r['summary']}\n\nMain message:\n{r['main_message']}\n\n"
            f"Key points:\n{bullets(r['key_points'])}\n\n"
            f"Action items:\n{bullets(r['action_items'])}\n\n"
            f"Deadlines:\n{bullets(r['deadlines'])}"
        )
    else:
        text = f"Category: {r['category']}\nPriority: {r['priority']}\nReason: {r['reason']}"
    return {"formatted": text}


def route_by_intent(state: EmailState) -> str:
    """Conditional edge: pick the next node from the detected intent."""
    if state.get("error"):
        return "format_response"
    return {
        "draft": "draft_email",
        "summarize": "summarize_email",
        "classify": "classify_email",
    }.get(state.get("intent"), "format_response")


@st.cache_resource
def get_graph():
    """Build and compile the LangGraph workflow once per server process."""
    builder = StateGraph(EmailState)
    builder.add_node("detect_intent", intent_node)
    builder.add_node("draft_email", draft_node)
    builder.add_node("summarize_email", summarize_node)
    builder.add_node("classify_email", classify_node)
    builder.add_node("format_response", format_node)

    builder.add_edge(START, "detect_intent")
    builder.add_conditional_edges(
        "detect_intent",
        route_by_intent,
        {
            "draft_email": "draft_email",
            "summarize_email": "summarize_email",
            "classify_email": "classify_email",
            "format_response": "format_response",
        },
    )
    for node in ("draft_email", "summarize_email", "classify_email"):
        builder.add_edge(node, "format_response")
    builder.add_edge("format_response", END)
    return builder.compile()


# =============================================================================
# 5. Styling
# =============================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, textarea, input { font-family: 'Manrope', sans-serif !important; }
.stApp { background: #0B0D26; color: #E8E9FA; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1100px; }
[data-testid="stSidebar"] { background: #10133A; border-right: 1px solid #23286A; }
[data-testid="stSidebar"] .stRadio label { padding: 0.35rem 0.2rem; }
h1, h2, h3, h4 { color: #F4F4FF; letter-spacing: -0.01em; }
h1 { font-weight: 800; font-size: 2.3rem; }
.muted { color: #9A9FCB; }
.brand { font-weight: 800; font-size: 1.25rem; color: #F4F4FF; margin-bottom: 0.1rem; }
.brand-sub { color: #9A9FCB; font-size: 0.85rem; margin-bottom: 1.2rem; }
.status { font-size: 0.85rem; padding: 0.5rem 0.7rem; border-radius: 8px; margin-top: 1rem; }
.status.ok { background: #12301F; color: #7FE3A8; border: 1px solid #1E5A38; }
.status.bad { background: #3A1420; color: #FF9AAB; border: 1px solid #6B2438; }
.grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1.2rem 0 1.8rem 0; }
@media (max-width: 800px) { .grid { grid-template-columns: 1fr; } }
.card { background: #14173A; border: 1px solid #2B3070; border-radius: 12px; padding: 1.1rem 1.25rem; margin-bottom: 1rem; }
.card h4 { margin: 0 0 0.45rem 0; font-size: 1.02rem; }
.card p, .card li { color: #C9CCF0; font-size: 0.94rem; line-height: 1.55; margin: 0 0 0.3rem 0; }
.card ul { margin: 0; padding-left: 1.2rem; }
.card.feature { border-top: 3px solid #8B6CF6; }
.pill { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px; font-weight: 700; font-size: 0.88rem; margin-right: 0.5rem; }
.pill.cat { background: #2A2269; color: #CDBBFF; border: 1px solid #5A46C7; }
.pill.High { background: #3A1420; color: #FF9AAB; border: 1px solid #6B2438; }
.pill.Medium { background: #3A2E10; color: #FFD97A; border: 1px solid #6B5518; }
.pill.Low { background: #12301F; color: #7FE3A8; border: 1px solid #1E5A38; }
.pill.task { background: #1C2050; color: #B9BEF0; border: 1px solid #2B3070; }
.stTextArea textarea, .stTextInput input { background: #10133A !important; color: #E8E9FA !important; border: 1px solid #2B3070 !important; border-radius: 10px !important; }
.stTextArea textarea:focus { border-color: #8B6CF6 !important; box-shadow: 0 0 0 1px #8B6CF6 !important; }
div[data-baseweb="select"] > div { background: #10133A !important; border: 1px solid #2B3070 !important; border-radius: 10px !important; }
.stButton > button { border-radius: 10px; font-weight: 700; border: 1px solid #3A4090; background: #1C2050; color: #E8E9FA; padding: 0.55rem 1.3rem; }
.stButton > button:hover { border-color: #8B6CF6; color: #FFFFFF; }
.stButton > button[kind="primary"] { background: #7C5CF0; border-color: #7C5CF0; color: #FFFFFF; }
.stButton > button[kind="primary"]:hover { background: #8F73FF; border-color: #8F73FF; }
[data-testid="stExpander"] { border: 1px solid #2B3070; border-radius: 10px; background: #14173A; }
"""


def esc(text) -> str:
    """Escape user/LLM text before putting it into HTML."""
    return html.escape(str(text)).replace("\n", "<br>")


def list_html(items, empty_text="None mentioned") -> str:
    if not items:
        return f'<p class="muted">{empty_text}</p>'
    return "<ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


def card_html(title: str, inner: str) -> str:
    return f'<div class="card"><h4>{title}</h4>{inner}</div>'


# =============================================================================
# 6. Session state, running the workflow, rendering results
# =============================================================================
def init_session():
    st.session_state.setdefault("history", [])  # list of dicts
    st.session_state.setdefault("results", {})  # page key -> last graph state


def run_workflow(page_key, user_prompt, email_content="", tone="Professional", forced_intent=""):
    """Run the LangGraph workflow, store the result, and log it to history."""
    with st.spinner("The AI is working on it..."):
        state = get_graph().invoke(
            {
                "user_prompt": user_prompt,
                "email_content": email_content,
                "tone": tone,
                "forced_intent": forced_intent,
                "error": "",
            }
        )
    state["forced_intent"] = forced_intent
    st.session_state.results[page_key] = state

    if state.get("error"):
        st.toast("Request failed", icon="⚠️")
        return
    st.toast("Done", icon="✅")
    st.session_state.history.insert(
        0,
        {
            "time": datetime.now().strftime("%d %b %Y, %H:%M"),
            "type": INTENT_LABELS.get(state.get("intent"), "Task"),
            "input": (email_content.strip() or user_prompt.strip()),
            "output": state.get("formatted", ""),
        },
    )


def render_result(state: dict):
    """Draw the result of one workflow run."""
    if state.get("error"):
        st.error(state["error"])
        return

    intent, r = state.get("intent"), state.get("result", {})
    st.markdown(
        f'<span class="pill task">Task: {INTENT_LABELS.get(intent, intent)}</span>',
        unsafe_allow_html=True,
    )

    if intent == "draft":
        st.markdown(f'<div class="card"><h4>Subject</h4><p>{esc(r["subject"])}</p></div>', unsafe_allow_html=True)
        st.caption("Use the copy icon at the top right of the box to copy the whole email.")
        st.code(state["formatted"], language=None, wrap_lines=True)
    elif intent == "summarize":
        st.markdown(card_html("Summary", f"<p>{esc(r['summary'])}</p>"), unsafe_allow_html=True)
        st.markdown(card_html("Main message", f"<p>{esc(r['main_message'])}</p>"), unsafe_allow_html=True)
        left, right = st.columns(2)
        left.markdown(card_html("Key points", list_html(r["key_points"])), unsafe_allow_html=True)
        right.markdown(card_html("Action items", list_html(r["action_items"])), unsafe_allow_html=True)
        st.markdown(card_html("Deadlines and dates", list_html(r["deadlines"])), unsafe_allow_html=True)
        with st.expander("Copy as text"):
            st.code(state["formatted"], language=None, wrap_lines=True)
    elif intent == "classify":
        st.markdown(
            f'<div class="card"><span class="pill cat">{esc(r["category"])}</span>'
            f'<span class="pill {r["priority"]}">{esc(r["priority"])} priority</span>'
            f'<p style="margin-top:0.8rem"><b>Reason:</b> {esc(r["reason"])}</p></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Copy as text"):
            st.code(state["formatted"], language=None, wrap_lines=True)


def render_output(page_key: str):
    """Show the stored result for a page, with a Regenerate button for drafts."""
    state = st.session_state.results.get(page_key)
    if not state:
        return
    st.markdown("### Result")
    if state.get("intent") == "draft" and not state.get("error"):
        if st.button("Regenerate email", key=f"regen_{page_key}"):
            run_workflow(
                page_key,
                state["user_prompt"],
                state.get("email_content", ""),
                state.get("tone", "Professional"),
                state.get("forced_intent", ""),
            )
            state = st.session_state.results[page_key]
    render_result(state)


def api_key_banner():
    if not os.getenv("GROQ_API_KEY", "").strip() or os.getenv("GROQ_API_KEY") == "your_groq_api_key_here":
        st.warning("No Groq API key found. Add GROQ_API_KEY to your .env file and restart the app.")


# =============================================================================
# 7. Pages
# =============================================================================
def page_assistant():
    st.title("AI Email Assistant")
    st.markdown(
        '<p class="muted" style="font-size:1.05rem;max-width:42rem">Tell the assistant what you need in plain '
        "English. It works out whether to write, summarize or classify an email, then does it. "
        "Nothing is ever sent for you.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="grid">'
        '<div class="card feature"><h4>Draft email</h4><p>Describe the email you need and pick a tone. '
        "You get a subject, greeting, body and closing.</p></div>"
        '<div class="card feature"><h4>Summarize email</h4><p>Paste a long email and get the main message, '
        "key points, actions and deadlines.</p></div>"
        '<div class="card feature"><h4>Classify email</h4><p>Find out if an email is work, finance, spam or '
        "urgent, and how soon it needs a reply.</p></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    api_key_banner()

    prompt = st.text_area(
        "What should the assistant do?",
        height=110,
        key="assistant_prompt",
        placeholder="Write a leave request email for two days because I am sick.",
    )
    email_text = st.text_area(
        "Email to process (only for summarizing or classifying)",
        height=150,
        key="assistant_email",
        placeholder="Paste an email here if your request is about an existing email.",
    )
    tone = st.selectbox("Tone (used when drafting)", TONES, key="assistant_tone")

    if st.button("Execute AI", type="primary", key="assistant_run"):
        if len(prompt.strip()) < 5:
            st.error("Enter a request of at least 5 characters, for example: Summarize this email.")
        else:
            run_workflow("assistant", prompt.strip(), email_text.strip(), tone)
    render_output("assistant")


def page_draft():
    st.title("Draft Email")
    st.markdown('<p class="muted">Describe the email you need. The AI writes the full draft.</p>', unsafe_allow_html=True)
    api_key_banner()
    prompt = st.text_area(
        "Instructions",
        height=140,
        key="draft_prompt",
        placeholder="Write a leave request email for two days because I am sick.",
    )
    tone = st.selectbox("Tone", TONES, key="draft_tone")
    if st.button("Generate email", type="primary", key="draft_run"):
        if len(prompt.strip()) < 5:
            st.error("Describe the email you need in at least 5 characters.")
        else:
            run_workflow("draft", prompt.strip(), "", tone, forced_intent="draft")
    render_output("draft")


def page_summarize():
    st.title("Summarize Email")
    st.markdown('<p class="muted">Paste an email to get a short summary, key points, actions and deadlines.</p>', unsafe_allow_html=True)
    api_key_banner()
    content = st.text_area("Email content", height=260, key="sum_content", placeholder="Paste the full email here.")
    if st.button("Summarize email", type="primary", key="sum_run"):
        if len(content.strip()) < 20:
            st.error("Paste an email of at least 20 characters.")
        else:
            run_workflow("summarize", "Summarize this email", content.strip(), forced_intent="summarize")
    render_output("summarize")


def page_classify():
    st.title("Classify Email")
    st.markdown(
        '<p class="muted">Paste an email to see its category, priority and the reason. '
        "Categories: " + ", ".join(CATEGORIES) + ".</p>",
        unsafe_allow_html=True,
    )
    api_key_banner()
    content = st.text_area("Email content", height=260, key="cls_content", placeholder="Paste the full email here.")
    if st.button("Classify email", type="primary", key="cls_run"):
        if len(content.strip()) < 20:
            st.error("Paste an email of at least 20 characters.")
        else:
            run_workflow("classify", "Classify this email", content.strip(), forced_intent="classify")
    render_output("classify")


def page_history():
    st.title("History")
    history = st.session_state.history
    if not history:
        st.info("Nothing here yet. Draft, summarize or classify an email and it will appear in this list.")
        return
    st.markdown(f'<p class="muted">{len(history)} item(s) from this session.</p>', unsafe_allow_html=True)
    if st.button("Clear history", key="clear_history"):
        st.session_state.history = []
        st.rerun()
    for i, item in enumerate(history):
        with st.expander(f"{item['type']}  |  {item['time']}", expanded=(i == 0)):
            st.markdown("**Input**")
            st.code(item["input"], language=None, wrap_lines=True)
            st.markdown("**Output**")
            st.code(item["output"], language=None, wrap_lines=True)


def page_about():
    st.title("About Project")
    st.markdown(
        '<p class="muted" style="max-width:42rem">AI Email Assistant is a student portfolio project that shows '
        "how a LangGraph agent can route natural-language requests to different tools. "
        "It generates and processes email text only. It never sends email.</p>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    left.markdown(
        card_html(
            "Tech stack",
            "<ul><li>Python</li><li>Streamlit (interface)</li><li>LangGraph (agent workflow)</li>"
            f"<li>LangChain + Groq, model {esc(MODEL_NAME)}</li><li>python-dotenv (configuration)</li></ul>",
        ),
        unsafe_allow_html=True,
    )
    right.markdown(
        card_html(
            "How a request flows",
            "<p>1. The intent node decides what the user wants.<br>2. A conditional edge routes to the draft, "
            "summarize or classify node.<br>3. The format node prepares copy-ready text.</p>",
        ),
        unsafe_allow_html=True,
    )
    st.markdown("### Workflow graph")
    st.graphviz_chart(
        """
        digraph G {
          rankdir=LR; bgcolor="transparent";
          node [shape=box, style="rounded,filled", fillcolor="#1C2050", color="#5A46C7", fontcolor="#E8E9FA", fontname="Helvetica"];
          edge [color="#9A9FCB"];
          START [shape=oval]; END [shape=oval];
          START -> detect_intent;
          detect_intent -> draft_email; detect_intent -> summarize_email; detect_intent -> classify_email;
          detect_intent -> format_response [style=dashed, label="error"];
          draft_email -> format_response; summarize_email -> format_response; classify_email -> format_response;
          format_response -> END;
        }
        """
    )


# =============================================================================
# 8. App entry point
# =============================================================================
PAGES = {
    "AI Email Assistant": page_assistant,
    "Draft Email": page_draft,
    "Summarize Email": page_summarize,
    "Classify Email": page_classify,
    "History": page_history,
    "About Project": page_about,
}


def main():
    st.set_page_config(page_title="AI Email Assistant", page_icon="✉️", layout="wide")
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    init_session()

    with st.sidebar:
        st.markdown('<div class="brand">AI Email Assistant</div>', unsafe_allow_html=True)
        st.markdown('<div class="brand-sub">Draft, summarize and classify with LangGraph</div>', unsafe_allow_html=True)
        choice = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        key_ok = bool(os.getenv("GROQ_API_KEY", "").strip()) and os.getenv("GROQ_API_KEY") != "your_groq_api_key_here"
        if key_ok:
            st.markdown('<div class="status ok">Groq API key loaded</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status bad">GROQ_API_KEY not set</div>', unsafe_allow_html=True)

    PAGES[choice]()


if __name__ == "__main__":
    main()
