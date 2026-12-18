"""
rag.py - CampusGPT backend (hierarchical version)

Big-document strategy:
  1. Split the PDF into SECTIONS (PDF bookmarks if present, otherwise page groups). No API calls.
  2. A free local keyword router picks the most relevant sections for a question.
  3. Only those sections are chunked + embedded (lazily, then cached), and searched with FAISS.
  4. Gemini writes the answer from the best chunks.
"""

import math
import os
import re
import time
from collections import Counter

import faiss
import google.generativeai as genai
import numpy as np
from dotenv import load_dotenv
from google.api_core import exceptions as gexc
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
    "Solve step-by-step": "Solve the problem step by step.",
}

STOPWORDS = set(
    "the a an of to in and or is are for on with as by at from that this it be was were "
    "which what how why when where does do did can could would should explain tell me about "
    "give define describe solve question between difference types type".split()
)


class QuotaError(Exception):
    """Raised when the Gemini free-tier quota is used up."""


# ---------- setup ----------
def configure(api_key=None):
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")
    genai.configure(api_key=key)


# ---------- module 1: PDF loader (text + bookmarks) ----------
def _read_outline(reader):
    """Top-level bookmarks as [(title, page_number_1_based)]. Returns [] if none."""
    entries = []
    try:
        for item in reader.outline:
            if isinstance(item, list):  # nested children, skip
                continue
            try:
                page_no = reader.get_destination_page_number(item) + 1
                entries.append((str(item.title).strip(), page_no))
            except Exception:
                continue
    except Exception:
        return []
    entries.sort(key=lambda e: e[1])
    seen, cleaned = set(), []
    for title, page_no in entries:
        if page_no in seen:
            continue
        seen.add(page_no)
        cleaned.append((title, page_no))
    return cleaned


def load_pdf(file, name=None):
    """Returns (pages, outline). pages = list of page dicts, outline = bookmarks."""
    reader = PdfReader(file)
    source_name = name or os.path.basename(str(file))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            pages.append({"source": source_name, "page": i, "text": text})
    return pages, _read_outline(reader)


# ---------- module 2: sections ----------
def build_sections(pages, outline=None, pages_per_section=10, max_section_pages=12):
    """Splits one PDF's pages into sections. Uses bookmarks if there are at least 3."""
    if not pages:
        return []
    source = pages[0]["source"]
    first_page, last_page = pages[0]["page"], pages[-1]["page"]

    bounds = []  # (title, start_page, end_page)
    if outline and len(outline) >= 3:
        starts = list(outline)
        if starts[0][1] > first_page:
            starts.insert(0, ("Introduction", first_page))
        for i, (title, start) in enumerate(starts):
            end = starts[i + 1][1] - 1 if i + 1 < len(starts) else last_page
            bounds.append((title, start, max(start, end)))
    else:
        for i in range(0, len(pages), pages_per_section):
            group = pages[i:i + pages_per_section]
            first_line = group[0]["text"].split("\n")[0].strip()[:60]
            title = f"Pages {group[0]['page']}-{group[-1]['page']}"
            if first_line:
                title += f": {first_line}"
            bounds.append((title, group[0]["page"], group[-1]["page"]))

    sections = []
    for title, start, end in bounds:
        sec_pages = [p for p in pages if start <= p["page"] <= end]
        if not sec_pages:
            continue
        # split very large sections so lazy indexing stays cheap
        parts = [sec_pages[j:j + max_section_pages] for j in range(0, len(sec_pages), max_section_pages)]
        for n, part in enumerate(parts, start=1):
            part_title = title if len(parts) == 1 else f"{title} (part {n})"
            sections.append({
                "source": source,
                "title": part_title,
                "start": part[0]["page"],
                "end": part[-1]["page"],
                "pages": part,
                "text": " ".join(p["text"] for p in part),
            })
    return sections


def number_sections(sections):
    for i, s in enumerate(sections):
        s["id"] = i
    return sections


def section_label(s):
    return f"{s['source']} · {s['title']} (p.{s['start']}-{s['end']})"


# ---------- module 3: local router (free keyword search over sections) ----------
def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def tokenize(text):
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) > 1 and w not in STOPWORDS]


def build_router(sections):
    docs = [Counter(tokenize(s["title"] + " " + s["text"])) for s in sections]
    n = len(docs)
    df = Counter()
    for d in docs:
        df.update(d.keys())
    idf = {t: math.log((n + 1) / (c + 0.5)) + 1 for t, c in df.items()}
    lens = [sum(d.values()) for d in docs]
    return {"docs": docs, "idf": idf, "lens": lens}


def route_sections(question, router, n_sections=2):
    """Returns ids of the most relevant sections (empty list if no keyword matches)."""
    q_terms = set(tokenize(question))
    scored = []
    for i, doc in enumerate(router["docs"]):
        score = sum(router["idf"].get(t, 0) * (1 + math.log(doc[t])) for t in q_terms if t in doc)
        score /= (1 + math.log(1 + router["lens"][i]))
        if score > 0:
            scored.append((score, i))
    scored.sort(reverse=True)
    return [i for _, i in scored[:n_sections]]


# ---------- module 4: chunking ----------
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


# ---------- module 5: embeddings (batched, paced, with retry) ----------
def embed_texts(texts, task_type="retrieval_document", batch_size=20, progress=None):
    all_embeddings = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        max_attempts = 6
        for attempt in range(max_attempts):
            try:
                result = genai.embed_content(
                    model=EMBED_MODEL_NAME,
                    content=batch,
                    task_type=task_type,
                )
                all_embeddings.extend(result["embedding"])
                break
            except gexc.ResourceExhausted:
                if attempt == max_attempts - 1:
                    raise QuotaError("Gemini quota exhausted.")
                time.sleep(20 * (attempt + 1))
            except Exception:
                if attempt == max_attempts - 1:
                    raise
                time.sleep(3 * (attempt + 1))
        if progress:
            progress(min(i + batch_size, total) / total)
        if total > batch_size:
            time.sleep(1)
    return np.array(all_embeddings, dtype="float32")


# ---------- module 6: FAISS index per section (built lazily, cached) ----------
def build_vector_index(chunks, progress=None):
    embeddings = embed_texts([c["text"] for c in chunks], "retrieval_document", progress=progress)
    faiss.normalize_L2(embeddings)  # inner product == cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def get_section_index(section, cache):
    """Builds (once) and returns (faiss_index, chunks) for a section."""
    key = section["id"]
    if key not in cache:
        chunks = chunk_pages(section["pages"])
        for c in chunks:
            c["section"] = section["title"]
        cache[key] = (build_vector_index(chunks), chunks)
    return cache[key]


# ---------- module 7: prompt builder ----------
def build_prompt(question, retrieved_chunks, chat_history=None, mode="Normal"):
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}, Section: {c.get('section', '-')}, Page: {c['page']}]\n{c['text']}"
        for c in retrieved_chunks
    )

    history_text = ""
    if chat_history:
        for turn in chat_history[-6:]:
            history_text += f"{turn['role'].capitalize()}: {turn['content']}\n"

    if mode == "Solve step-by-step":
        rules = """You are CampusGPT, an AI tutor for students.
The context below comes from the student's uploaded document and contains the
question or topic they are asking about.
1. Find the exact question the student means in the context.
2. Then SOLVE it fully, step by step, using your own subject knowledge.
   Show all working clearly (for Boolean functions: minterm list, K-map or
   simplification, final expression, then the gate-level implementation).
3. Mention where the question came from, like (Source: file.pdf, Page: 2).
If you cannot find the question in the context, say so."""
    else:
        style = MODES.get(mode, MODES["Normal"])
        rules = f"""You are CampusGPT, an AI learning assistant for students.
Answer ONLY using the context below, which comes from the student's uploaded documents.

If the answer is not present in the context, reply exactly with:
"{NOT_FOUND_MSG}"

Cite the source and page for facts you use, like this: (Source: file.pdf, Page: 3)

Answer style: {style}"""

    return f"""{rules}

Previous conversation (if relevant):
{history_text}

Context:
{context}

Question:
{question}
"""


# ---------- module 8: answer generation ----------
def generate_answer(prompt, model_name=GEN_MODEL_NAME, temperature=0.3):
    model = genai.GenerativeModel(
        model_name,
        generation_config={"temperature": temperature},
    )
    try:
        return model.generate_content(prompt).text
    except gexc.ResourceExhausted:
        raise QuotaError("Gemini quota exhausted.")
    except Exception as e:
        return f"Sorry, the model could not produce an answer ({e})."


# ---------- full pipeline: route -> deep search -> answer ----------
def ask(question, sections, router, cache, scope_ids=None, chat_history=None,
        top_k=4, min_score=0.45, mode="Normal", n_sections=2):
    """
    scope_ids: section ids the user picked; if empty, sections are chosen automatically.
    Returns (answer, retrieved_chunks, searched_section_titles).
    """
    selected = list(scope_ids) if scope_ids else route_sections(question, router, n_sections)
    if not selected:
        return (NOT_FOUND_MSG + " (No section matched your question's keywords. "
                "Try different words, or pick a section in the sidebar.)"), [], []

    q_vec = embed_texts([question], "retrieval_query")
    faiss.normalize_L2(q_vec)

    candidates = []
    for sid in selected:
        index, chunks = get_section_index(sections[sid], cache)
        k = min(top_k, index.ntotal)
        scores, ids = index.search(q_vec, k)
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1 or score < min_score:
                continue
            chunk = chunks[idx].copy()
            chunk["score"] = float(score)
            candidates.append(chunk)

    searched = [sections[i]["title"] for i in selected]
    candidates.sort(key=lambda c: c["score"], reverse=True)
    retrieved = candidates[:top_k]
    if not retrieved:
        return NOT_FOUND_MSG, [], searched

    prompt = build_prompt(question, retrieved, chat_history, mode)
    return generate_answer(prompt), retrieved, searched


# ---------- feature: topic map (read the sub-topics first) ----------
def generate_topic_map(sections, batch=20):
    """One Gemini call per ~20 sections: lists the main subtopics of each section."""
    parts = []
    for i in range(0, len(sections), batch):
        group = sections[i:i + batch]
        material = "\n\n".join(
            f"[{s['id']}] {s['title']} (pages {s['start']}-{s['end']})\n"
            f"{' '.join(s['text'].split()[:200])}"
            for s in group
        )
        prompt = f"""Below are the sections of a study document, each with its opening text.
For EACH section write exactly one line in this format:
**[id] Short title** (pages a-b): 3 to 5 main subtopics, comma-separated.
Use only the text shown. Do not add anything else.

{material}
"""
        parts.append(generate_answer(prompt, temperature=0.2))
    return "\n\n".join(parts)


# ---------- feature: practice questions ----------
def generate_practice_questions(sections, n=5):
    """Makes n practice questions from text sampled across the document."""
    step = max(1, len(sections) // 10)
    sample = sections[::step][:10]
    material = "\n\n".join(" ".join(s["text"].split()[:150]) for s in sample)
    prompt = f"""Using only the study material below, write {n} practice questions
(a mix of short-answer and conceptual) that a student could use to test themselves.
Number them 1 to {n}. Do not include answers.

Material:
{material}
"""
    return generate_answer(prompt, temperature=0.7)
