
import os
import json
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

DOCUMENT_FOLDER = "documents"
VECTOR_FOLDER = "vectorstore"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


# ==========================================
# STAGE 1: READ PDF DOCUMENTS
# ==========================================

def load_documents():

    all_pages = []

    if not os.path.exists(DOCUMENT_FOLDER):
        print("Documents folder not found.")
        return all_pages

    pdf_files = [
        filename
        for filename in os.listdir(DOCUMENT_FOLDER)
        if filename.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print("No PDF documents found.")
        return all_pages

    for filename in pdf_files:

        file_path = os.path.join(
            DOCUMENT_FOLDER,
            filename
        )

        print(f"Reading: {filename}")

        try:

            reader = PdfReader(file_path)

            for page_number, page in enumerate(reader.pages, start=1):

                text = page.extract_text()

                if text and text.strip():

                    all_pages.append({
                        "text": text.strip(),
                        "source": filename,
                        "page": page_number
                    })

        except Exception as error:

            print(f"Error reading {filename}: {error}")

    return all_pages


# ==========================================
# STAGE 2: SPLIT TEXT INTO CHUNKS
# ==========================================

def split_text(pages):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"]
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ==========================================
# STAGE 3: CREATE EMBEDDINGS
# ==========================================

def create_embeddings(chunks):

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Converting text into embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    return embeddings


# ==========================================
# STAGE 4: CREATE FAISS DATABASE
# ==========================================

def create_vector_database(chunks, embeddings):

    os.makedirs(
        VECTOR_FOLDER,
        exist_ok=True
    )

    dimension = embeddings.shape[1]

    # Inner product on normalized vectors
    # gives cosine similarity.

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    index_path = os.path.join(
        VECTOR_FOLDER,
        "ocean_index.faiss"
    )

    faiss.write_index(
        index,
        index_path
    )

    chunks_path = os.path.join(
        VECTOR_FOLDER,
        "chunks.json"
    )

    with open(
        chunks_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nFAISS DATABASE CREATED SUCCESSFULLY")

    print("Total stored vectors:", index.ntotal)

    print("Index saved at:", index_path)

    print("Chunks saved at:", chunks_path)


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("================================")
    print("       OCEAN EXPLORER AI")
    print("   DOCUMENT PROCESSING SYSTEM")
    print("================================")

    # Read PDF documents
    pages = load_documents()

    if not pages:

        print("\nNo readable documents found.")
        raise SystemExit

    # Split text into chunks
    chunks = split_text(pages)

    if not chunks:

        print("\nNo text chunks were created.")
        raise SystemExit

    print("\nTotal readable pages:", len(pages))
    print("Total text chunks:", len(chunks))

    # Generate embeddings
    embeddings = create_embeddings(chunks)

    # Create FAISS database
    create_vector_database(
        chunks,
        embeddings
    )

    print("\nALL PROCESSING COMPLETED SUCCESSFULLY!")
