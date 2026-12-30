
import os
import json
import streamlit as st
import faiss
import numpy as np

from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Ocean Explorer AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# LOAD API KEY
# --------------------------------------------------

load_dotenv()

try:
    api_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    api_key = ""

if not api_key:
    api_key = os.getenv("GEMINI_API_KEY", "")


GEMINI_MODEL = "gemini-4-hydrogen"


# --------------------------------------------------
# LIGHT OCEAN THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main page */
.stApp {
    background: #eaf6f8;
    color: #17384a;
}

/* Main content */
[data-testid="stAppViewContainer"] {
    background: #eaf6f8;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #123449;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Main headings */
h1, h2, h3 {
    color: #123c50 !important;
}

/* Normal text */
p, label, .stMarkdown {
    color: #244b5c;
}

/* Topic cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border: 1px solid #c5e0e5;
    border-radius: 16px;
    padding: 10px;
}

/* Buttons */
.stButton > button {
    background: #19a99e;
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover {
    background: #117f7a;
    color: white !important;
    border: none;
}

/* Chat question box */
[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 2px solid #75b9c4 !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] textarea {
    color: #17384a !important;
    -webkit-text-fill-color: #17384a !important;
    caret-color: #17384a !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #526e78 !important;
    opacity: 1 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #d1e6e9;
    border-radius: 12px;
    padding: 12px;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #c5e0e5;
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #c5dfe4;
}

/* Remove unnecessary top spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATABASE FILES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INDEX_PATH = BASE_DIR / "vectorstore" / "ocean_index.faiss"
CHUNKS_PATH = BASE_DIR / "vectorstore" / "chunks.json"


# --------------------------------------------------
# LOAD DATABASE AND EMBEDDING MODEL
# --------------------------------------------------

@st.cache_resource
def load_resources():

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "FAISS database not found. "
            "Please check the vectorstore folder."
        )

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            "chunks.json not found. "
            "Please check the vectorstore folder."
        )

    index = faiss.read_index(str(INDEX_PATH))

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return index, chunks, embedding_model


# --------------------------------------------------
# LOAD GEMINI CLIENT
# --------------------------------------------------

if not api_key:

    st.error(
        "Gemini API key is missing. "
        "Please check your .env file."
    )

    st.stop()


client = genai.Client(api_key=api_key)


# --------------------------------------------------
# RETRIEVE RELEVANT DOCUMENTS
# --------------------------------------------------

def retrieve_documents(question, index, chunks, embedding_model):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    scores, indices = index.search(question_embedding, 4)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        if idx >= len(chunks):
            continue

        results.append({
            "score": float(score),
            "chunk": chunks[idx]
        })

    return results


# --------------------------------------------------
# GENERATE ANSWER USING GEMINI
# --------------------------------------------------

def generate_answer(question, retrieved_documents):

    context_parts = []

    for item in retrieved_documents:

        chunk = item["chunk"]

        source = chunk.get(
            "source",
            chunk.get("filename", "Unknown document")
        )

        page = chunk.get("page", "Unknown")

        content = chunk.get(
            "text",
            chunk.get("content", "")
        )

        context_parts.append(
            f"""
Source: {source}
Page: {page}

Content:
{content}
"""
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
You are Ocean Explorer AI, an educational chatbot
that helps students learn about oceans and marine science.

Answer questions using ONLY the information provided
in the retrieved document context.

Instructions:

1. Give clear, simple and educational answers.
2. Explain concepts in beginner-friendly language.
3. Do not invent information.
4. Do not use outside knowledge.
5. If the provided documents do not contain enough
   information to answer the question, clearly say:

   "I could not find enough information about this
   topic in the available ocean documents."

6. Keep answers relevant to the user's question.
7. Do not pretend to have searched the internet.
"""

    prompt = f"""
Document information:

{context}

User question:
{question}

Provide an answer based only on the document information.
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.3,
                max_output_tokens=1500,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                )
            )
        )

        answer = response.text

        if not answer or not answer.strip():

            return (
                "I received an empty response from Gemini. "
                "Please try asking your question again."
            )

        return answer

    except Exception as error:

        st.error(
            f"Gemini error: {type(error).__name__}: {error}"
        )

        return (
            "Sorry, I could not generate an answer right now. "
            "Please try again."
        )


# --------------------------------------------------
# LOAD RESOURCES
# --------------------------------------------------

try:

    index, chunks, embedding_model = load_resources()

except Exception as error:

    st.error(f"Database loading error: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🌊 Ocean Explorer AI")

    st.caption(
        "Discover the ocean through AI-powered learning."
    )

    st.divider()

    st.markdown("### 📚 Knowledge Base")

    st.metric(
        "Document Chunks",
        len(chunks)
    )

    st.metric(
        "Indexed Vectors",
        index.ntotal
    )

    st.divider()

    st.markdown("### 🔎 Explore Topics")

    st.markdown("""
    - Coral Reefs
    - Deep-Sea Exploration
    - Marine Life
    - Ocean Pollution
    - Marine Conservation
    """)

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.pending_question = ""
        st.rerun()

    st.caption(
        "Learn about marine science with Ocean Explorer AI."
    )


# --------------------------------------------------
# MAIN DASHBOARD HEADING
# --------------------------------------------------

st.markdown(
    "<h1 style='text-align:center;'>🌊 Explore the Ocean</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>"
    "Choose a topic and start discovering marine life."
    "</p>",
    unsafe_allow_html=True
)

st.write("")


# --------------------------------------------------
# TOPIC CARDS
# --------------------------------------------------

topic_data = [

    {
        "title": "Coral Reefs",
        "description": "Discover colourful underwater ecosystems.",
        "image": "https://images.unsplash.com/photo-1546026423-cc4642628d2b",
        "question": "What are coral reefs?"
    },

    {
        "title": "Deep-Sea Life",
        "description": "Explore fascinating deep-sea creatures.",
        "image": "https://images.unsplash.com/photo-1559827260-dc66d52bef19",
        "question": "How do deep-sea animals survive?"
    },

    {
        "title": "Marine Life",
        "description": "Learn about animals living in our oceans.",
        "image": "https://images.unsplash.com/photo-1530053969600-caed2596d242",
        "question": "What types of marine life are found in oceans?"
    },

    {
        "title": "Ocean Pollution",
        "description": "Understand threats to ocean environments.",
        "image": "https://images.unsplash.com/photo-1618477461853-cf6ed80faba5",
        "question": "What causes ocean pollution?"
    }

]


columns = st.columns(4)

for i, topic in enumerate(topic_data):

    with columns[i]:

        with st.container(border=True):

            st.image(
                topic["image"],
                use_container_width=True
            )

            st.markdown(
                f"**{topic['title']}**"
            )

            st.caption(
                topic["description"]
            )

            if st.button(
                "Explore Topic",
                key=f"topic_{i}",
                use_container_width=True
            ):

                st.session_state.pending_question = (
                    topic["question"]
                )

                st.rerun()


# --------------------------------------------------
# CHAT SECTION
# --------------------------------------------------

st.write("")
st.divider()

st.markdown("## 💬 Ask Ocean Explorer AI")

st.write(
    "Have a question about the ocean? "
    "Let's explore it together."
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


if "pending_question" not in st.session_state:

    st.session_state.pending_question = ""


# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View Sources"):

                    for source in sources:

                        st.markdown(
                            f"**{source['name']}** — "
                            f"Page {source['page']}"
                        )


# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

user_question = st.chat_input(
    "Ask a question about oceans, marine life or pollution..."
)


# A topic card can also place a question here.

if st.session_state.pending_question:

    user_question = st.session_state.pending_question

    st.session_state.pending_question = ""


# --------------------------------------------------
# PROCESS USER QUESTION
# --------------------------------------------------

if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):

        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Exploring ocean knowledge..."):

            try:

                retrieved_documents = retrieve_documents(
                    user_question,
                    index,
                    chunks,
                    embedding_model
                )

                # Keep only sufficiently relevant results.

                relevant_documents = [
                    item for item in retrieved_documents
                    if item["score"] >= 0.30
                ]

                if not relevant_documents:

                    answer = (
                        "I could not find enough relevant "
                        "information about this topic in "
                        "the available ocean documents. "
                        "Please try asking a question related "
                        "to the uploaded marine science material."
                    )

                    sources = []

                else:

                    answer = generate_answer(
                        user_question,
                        relevant_documents
                    )

                    sources = []

                    for item in relevant_documents:

                        chunk = item["chunk"]

                        source_name = chunk.get(
                            "source",
                            chunk.get(
                                "filename",
                                "Unknown document"
                            )
                        )

                        page_number = chunk.get(
                            "page",
                            "Unknown"
                        )

                        source_info = {
                            "name": Path(
                                str(source_name)
                            ).name,
                            "page": page_number
                        }

                        if source_info not in sources:
                            sources.append(source_info)

                st.markdown(answer)

                if sources:

                    with st.expander("📚 View Sources"):

                        for source in sources:

                            st.markdown(
                                f"**{source['name']}** — "
                                f"Page {source['page']}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                answer = (
                    "Something went wrong while processing "
                    "your question. Please try again."
                )

                st.error(
                    f"{type(error).__name__}: {error}"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": []
                })


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.write("")
st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#527786;">
        <p>🌊 Ocean Explorer AI | Discover. Explore. Learn.</p>
        <p>Powered by Retrieval-Augmented Generation (RAG)</p>
    </div>
    """,
    unsafe_allow_html=True
)
