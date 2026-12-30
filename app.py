import os
import json
import streamlit as st
import faiss
import numpy as np

from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq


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
# LOAD GROQ API KEY
# --------------------------------------------------

load_dotenv()

try:
    api_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    api_key = ""

if not api_key:
    api_key = os.getenv("GROQ_API_KEY", "")

GROQ_MODEL = "openai/gpt-oss-20b"


# --------------------------------------------------
# LIGHT OCEAN THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: #eaf6f8;
    color: #17384a;
}

[data-testid="stAppViewContainer"] {
    background: #eaf6f8;
}

[data-testid="stSidebar"] {
    background: #123449;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

h1, h2, h3 {
    color: #123c50 !important;
}

p, label, .stMarkdown {
    color: #244b5c;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border: 1px solid #c5e0e5;
    border-radius: 16px;
    padding: 10px;
}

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

[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #d1e6e9;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #c5e0e5;
    border-radius: 10px;
}

hr {
    border-color: #c5dfe4;
}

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
# LOAD GROQ CLIENT
# --------------------------------------------------

if not api_key:

    st.error(
        "Groq API key is missing. "
        "Please check your .env file or Streamlit Secrets."
    )

    st.stop()


client = Groq(api_key=api_key)


# --------------------------------------------------
# RETRIEVE RELEVANT DOCUMENTS
# --------------------------------------------------

def retrieve_documents(question, index, chunks, embedding_model):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    # Retrieve only the three most relevant chunks.
    scores, indices = index.search(question_embedding, 3)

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
# GENERATE ANSWER USING GROQ STREAMING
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

STRICT RULES:

1. Answer ONLY using the supplied document context.
2. Never invent facts or use outside knowledge.
3. Explain concepts in simple, beginner-friendly English.
4. Keep answers clear, relevant and concise.
5. Use short paragraphs or bullet points when useful.
6. If the context does not contain enough information,
   say:

"I could not find enough information about this
topic in the available ocean documents."

7. Never pretend to have searched the internet.
"""

    prompt = f"""
DOCUMENT CONTEXT:

{context}

STUDENT QUESTION:
{question}

Answer using only the document context.
Keep the explanation concise and educational.
"""

    # Stream the answer as Groq generates it.

    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_completion_tokens=700,
        stream=True
    )

    for chunk in stream:

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:
            yield content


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


# Topic cards can also place a question here.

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

        with st.spinner("Searching ocean documents..."):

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

                    st.markdown(answer)
                    sources = []

                else:

                    # Stream the response directly into the chat.

                    answer = st.write_stream(
                        generate_answer(
                            user_question,
                            relevant_documents
                        )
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

                    if sources:

                        with st.expander("📚 View Sources"):

                            for source in sources:

                                st.markdown(
                                    f"**{source['name']}** — "
                                    f"Page {source['page']}"
                                )

                # Save the complete answer in chat history.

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