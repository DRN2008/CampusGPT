"""
rag.py - CampusGPT backend
Pipeline: PDF -> text -> chunks -> embeddings -> FAISS index -> top-k search -> Gemini answer
"""

import os
import time

import faiss
import google.generativeai as genai
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()  # reads GOOGLE_API_KEY from the .env file when running locally

GEN_MODEL_NAME = "gemini-3.5-flash-lite"
EMBED_MODEL_NAME = "models/gemini-embedding-001"
NOT_FOUND_MSG = "I couldn't find that information in the uploaded PDF(s)."

# Answer styles (a custom feature: the user picks how the answer is written)
MODES = {
    "Normal": "Give a clear, accurate answer.",
    "Explain simply": "Explain like I'm a beginner. Use simple words and a short everyday example.",
    "Exam answer": "Write a structured exam-style answer: a one-line definition, key points as bullets, and a short conclusion.",
    "Short (2-3 lines)": "Answer in at most 3 short lines.",
}


# ---------- setup ----------
def configure(api_key=None):
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")
    genai.configure(api_key=key)


# ---------- module 1: PDF loader ----------
def load_pdf(file, name=None):
    """file can be a path (str) or an uploaded file object. Returns a list of page dicts."""
    reader = PdfReader(file)
    source_name = name or os.path.basename(str(file))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"source": source_name, "page": i, "text": text})
    return pages


# ---------- module 2: chunking ----------
def chunk_pages(pages, chunk_size=250, overlap=50):
    chunks = []
    chunk_id = 0
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunks.append({
                "id": chunk_id,
                "text": " ".join(words[start:end]),
                "source": page["source"],
                "page": page["page"],
            })
            chunk_id += 1
            if end >= len(words):
                break
            start = end - overlap
    return chunks


# ---------- module 3: embeddings (batched, with retry) ----------
def embed_texts(texts, task_type="retrieval_document", batch_size=50):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(4):
            try:
                result = genai.embed_content(
                    model=EMBED_MODEL_NAME,
                    content=batch,
                    task_type=task_type,
                )
                all_embeddings.extend(result["embedding"])
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (2 ** attempt))  # wait and retry (handles rate limits)
    return np.array(all_embeddings, dtype="float32")


# ---------- module 4: FAISS index ----------
def build_vector_index(chunks):
    embeddings = embed_texts([c["text"] for c in chunks], "retrieval_document")
    faiss.normalize_L2(embeddings)  # so inner product == cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


# ---------- module 5: retriever ----------
def retrieve_relevant_chunks(question, index, chunks, top_k=4, min_score=0.45):
    """Returns chunks scoring >= min_score. Empty list means 'nothing relevant found'."""
    q = embed_texts([question], "retrieval_query")
    faiss.normalize_L2(q)
    scores, indices = index.search(q, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or score < min_score:
            continue
        chunk = chunks[idx].copy()
        chunk["score"] = float(score)
        results.append(chunk)
    return results


# ---------- module 6: prompt builder ----------
def build_prompt(question, retrieved_chunks, chat_history=None, mode="Normal"):
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}, Page: {c['page']}]\n{c['text']}" for c in retrieved_chunks
    )

    history_text = ""
    if chat_history:
        for turn in chat_history[-6:]:
            history_text += f"{turn['role'].capitalize()}: {turn['content']}\n"

    style = MODES.get(mode, MODES["Normal"])

    return f"""You are CampusGPT, an AI learning assistant for students.
Answer ONLY using the context below, which comes from the student's uploaded documents.

If the answer is not present in the context, reply exactly with:
"{NOT_FOUND_MSG}"

Cite the source and page for facts you use, like this: (Source: file.pdf, Page: 3)

Answer style: {style}

Previous conversation (if relevant):
{history_text}

Context:
{context}

Question:
{question}
"""


# ---------- module 7: answer generation ----------
def generate_answer(prompt, model_name=GEN_MODEL_NAME, temperature=0.3):
    model = genai.GenerativeModel(
        model_name,
        generation_config={"temperature": temperature},
    )
    try:
        return model.generate_content(prompt).text
    except Exception as e:
        return f"Sorry, the model could not produce an answer ({e})."


# ---------- full pipeline ----------
def ask(question, index, chunks, chat_history=None, top_k=4, min_score=0.45, mode="Normal"):
    retrieved = retrieve_relevant_chunks(question, index, chunks, top_k, min_score)
    if not retrieved:
        return NOT_FOUND_MSG, []
    prompt = build_prompt(question, retrieved, chat_history, mode)
    return generate_answer(prompt), retrieved


# ---------- extra feature: practice questions ----------
def generate_practice_questions(chunks, n=5):
    """Makes n practice questions from chunks spread across the document."""
    step = max(1, len(chunks) // 12)
    sample = chunks[::step][:12]
    material = "\n\n".join(c["text"] for c in sample)
    prompt = f"""Using only the study material below, write {n} practice questions
(a mix of short-answer and conceptual) that a student could use to test themselves.
Number them 1 to {n}. Do not include answers.

Material:
{material}
"""
    return generate_answer(prompt, temperature=0.7)
