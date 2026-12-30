# 🌊 Ocean Explorer AI

### An AI-Powered Ocean and Marine Science Chatbot Using Retrieval-Augmented Generation (RAG)

## 1. Introduction

Ocean Explorer AI is an AI-powered educational chatbot designed to help users explore and understand topics related to oceans and marine science.

The chatbot uses educational PDF documents as its knowledge source and applies Retrieval-Augmented Generation (RAG) to retrieve relevant information before generating answers.

Users can ask questions about marine life, coral reefs, deep-sea environments, ocean pollution, and other ocean-related topics. The chatbot provides answers based on the available documents and displays relevant source information.

## 2. Problem Statement

Finding reliable and understandable information about ocean science can sometimes be difficult for learners. Traditional document-based learning also requires users to search through multiple pages to find specific information.

Ocean Explorer AI aims to make this learning process easier through an interactive chatbot that retrieves relevant information from educational documents and presents it in a conversational format.

## 3. Project Objectives

- Develop an AI-powered chatbot focused on ocean and marine science.
- Use educational PDF documents as the chatbot's knowledge base.
- Implement Retrieval-Augmented Generation (RAG).
- Retrieve relevant information using semantic similarity search.
- Generate answers based on retrieved document content.
- Display document sources and page references.
- Restrict responses to the chatbot's selected subject area.

## 4. Key Features

- Interactive chatbot interface.
- Question answering using educational PDF documents.
- Semantic search for relevant information.
- AI-generated responses using Google Gemini.
- Source document and page references.
- Responses restricted to relevant ocean science content.
- User-friendly web interface.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Chatbot web interface |
| PyPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| FAISS | Similarity search and retrieval |
| Google Gemini | AI response generation |
| NumPy | Numerical operations |

## 6. How It Works

Ocean Explorer AI follows a Retrieval-Augmented Generation (RAG) workflow:

1. **Document Collection:** Educational PDF documents are added to the knowledge base.
2. **Text Extraction:** Text is extracted from PDFs using PyPDF.
3. **Text Chunking:** Extracted text is divided into smaller sections.
4. **Embedding Generation:** Sentence Transformers converts text chunks into numerical embeddings.
5. **Vector Storage:** FAISS stores the embeddings for efficient similarity search.
6. **Information Retrieval:** When a user asks a question, the system retrieves relevant text chunks.
7. **Response Generation:** Google Gemini uses the retrieved information to generate an answer.
8. **Source Display:** The chatbot displays relevant document names and page references.

## 7. RAG Architecture

PDF Documents → Text Extraction → Text Chunking → Embeddings → FAISS Vector Database → User Query → Relevant Information Retrieval → Gemini Response → Answer with Sources

## 8. Project Structure

```text
OceanExplorerAI/
│
├── documents/
│   └── Educational PDF documents
│
├── vectorstore/
│   ├── ocean_index.faiss
│   └── chunks.json
│
├── app.py
├── build_database.py
├── test_gemini.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 9. Installation and Setup

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Open the project folder**

```bash
cd OceanExplorerAI
```

**Step 3: Create a virtual environment**

```bash
python -m venv venv
```

**Step 4: Activate the virtual environment**

Windows:

```bash
venv\Scripts\activate
```

**Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 6: Configure the Gemini API key**

Create a `.env` file in the main project folder and add:

```env
GEMINI_API_KEY=your_api_key_here
```

Do not upload your actual API key to GitHub.

**Step 7: Run the chatbot**

```bash
streamlit run app.py
```

The application will open in your web browser.

## 10. Future Improvements

- Improve response generation speed.
- Expand the educational knowledge base.
- Enhance the chatbot interface.
- Deploy the application online for wider accessibility.

## 11. Project Information

**Project Name:** Ocean Explorer AI

**Project Type:** AI-Powered RAG Chatbot

**Domain:** Ocean and Marine Science

**Purpose:** Educational assistance and information retrieval

---

*Ocean Explorer AI aims to make learning about oceans and marine science more interactive, accessible, and engaging.*
