"""
Telegram Matchmaker Bot
- Role selection via inline keyboard (Employer / Employee)
- Employer sends job text; Employee uploads resume PDF
- Users can send natural-language prompts to search for matches
- Employers can /change_job ; Employees can /change_resume

Requirements:
- python-telegram-bot>=20
- openai
- faiss-cpu (or faiss)
- PyMuPDF (fitz)
- numpy

Place your OpenAI API key in OPENAI_API_KEY environment variable or edit the placeholder.
Place your Telegram Bot Token in TELEGRAM_BOT_TOKEN environment variable or edit the placeholder.

This is a single-file example intended for local testing / small scale use.
For production, replace FAISS in-memory storage with a persistent vector DB (Pinecone, Weaviate, Milvus) and secure secrets appropriately.
"""
from typing import Tuple, Dict, Any
import os
import json
import logging
from typing import Dict, Any, List

import numpy as np
import faiss
import fitz  # PyMuPDF
import openai
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, Document
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

# ----------------------------- Configuration -----------------------------
OPENAI_API_KEY = os.getenv("API_Key") or "API_Key"
TELEGRAM_BOT_TOKEN = os.getenv("Bot_Token") or "Bot_Token"
EMBEDDING_MODEL = "text-embedding-3-small"  # adjust as desired
TOP_K = 5  # number of matches to return

openai.api_key = OPENAI_API_KEY

# ----------------------------- Logging -----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------- Persistence -----------------------------
# Simple JSON-based persistence for metadata; FAISS indexes are rebuilt from metadata when necessary.
DATA_DIR = "data_matchmaker"
os.makedirs(DATA_DIR, exist_ok=True)
META_FILE = os.path.join(DATA_DIR, "metadata.json")

# metadata structure:
# {
#   "users": {user_id: {"role":"employer"/"employee", "job_id": str or None, "resume_id": str or None}},
#   "jobs": {job_id: {"user_id":..., "text":..., "embedding":[...] }},
#   "resumes": {resume_id: {"user_id":..., "text":..., "embedding":[...] }}
# }

if os.path.exists(META_FILE):
    with open(META_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
else:
    metadata = {"users": {}, "jobs": {}, "resumes": {}}

# ----------------------------- FAISS Indexes -----------------------------
# We'll lazily build FAISS indexes from metadata. Keep global references.
index_jobs = None
index_resumes = None
embedding_dim = None

# ----------------------------- Helpers -----------------------------

def save_metadata():
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def embed_text(text: str) -> List[float]:
    """Call OpenAI embeddings API and return a vector (list of floats)."""
    if not text:
        return []
    resp = openai.embeddings.create(model=EMBEDDING_MODEL, input=text)
    vec = resp.data[0].embedding
    return vec


def build_index_from_items(items: Dict[str, Dict[str, Any]]) -> Tuple[faiss.IndexFlatL2, Tuple[int, str]]:
    """
    Build a FAISS IndexFlatL2 from items mapping id -> {embedding: [...], ...}
    Returns (index, mapping) where mapping maps faiss-row-index -> original item id
    """
    global embedding_dim
    ids = []
    embs = []
    for item_id, item in items.items():
        if not item.get("embedding"):
            continue
        vec = np.array(item["embedding"], dtype="float32")
        embs.append(vec)
        ids.append(item_id)
    if not embs:
        # return empty index placeholder
        if embedding_dim is None:
            # set a default (1536) — will be updated on first real embed
            dim = 1536
        else:
            dim = embedding_dim
        idx = faiss.IndexFlatL2(dim)
        return idx, {}

    matrix = np.vstack(embs)
    dim = matrix.shape[1]
    embedding_dim = dim
    idx = faiss.IndexFlatL2(dim)
    idx.add(matrix)
    mapping = {i: ids[i] for i in range(len(ids))}
    return idx, mapping


def rebuild_indexes():
    """Rebuild both indexes from metadata."""
    global index_jobs, index_resumes, jobs_mapping, resumes_mapping
    index_jobs, jobs_mapping = build_index_from_items(metadata.get("jobs", {}))
    index_resumes, resumes_mapping = build_index_from_items(metadata.get("resumes", {}))
    logger.info("Rebuilt indexes: jobs=%d, resumes=%d" % (len(jobs_mapping), len(resumes_mapping)))


# Build at startup
rebuild_indexes()


def extract_text_from_pdf(path: str) -> str:
    """Extract text from PDF file using PyMuPDF (fitz)."""
    try:
        doc = fitz.open(path)
        text_chunks = []
        for page in doc:
            text_chunks.append(page.get_text()
                               .replace("\n\n", "\n")
                               .strip())
        doc.close()
        return "\n".join([t for t in text_chunks if t])
    except Exception as e:
        logger.exception("PDF parse failed: %s", e)
        return ""


def register_job(user_id: int, job_text: str) -> str:
    """Create or update a job posting for a user. Returns job_id."""
    job_id = f"job_{user_id}"
    vec = embed_text(job_text)
    metadata["jobs"][job_id] = {"user_id": user_id, "text": job_text, "embedding": vec}
    user_entry = metadata["users"].setdefault(str(user_id), {})
    user_entry["role"] = "employer"
    user_entry["job_id"] = job_id
    save_metadata()
    rebuild_indexes()
    return job_id


def register_resume(user_id: int, resume_text: str) -> str:
    resume_id = f"resume_{user_id}"
    vec = embed_text(resume_text)
    metadata["resumes"][resume_id] = {"user_id": user_id, "text": resume_text, "embedding": vec}
    user_entry = metadata["users"].setdefault(str(user_id), {})
    user_entry["role"] = "employee"
    user_entry["resume_id"] = resume_id
    save_metadata()
    rebuild_indexes()
    return resume_id


# ----------------------------- Search functions -----------------------------

def search_jobs(query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    """Search job postings for a candidate query (employee searching for jobs)."""
    if index_jobs is None or len(jobs_mapping) == 0:
        return []
    qvec = np.array(embed_text(query), dtype="float32")
    qvec = qvec.reshape(1, -1)
    k = min(top_k, index_jobs.ntotal)
    D, I = index_jobs.search(qvec, k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        item_id = jobs_mapping.get(int(idx))
        if not item_id:
            continue
        item = metadata["jobs"].get(item_id)
        score = 1.0 / (1.0 + float(dist))  # convert L2 distance into a rough score
        results.append({"job_id": item_id, "text": item["text"], "score": score, "user_id": item["user_id"]})
    return results


def search_resumes(query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    """Search resumes for an employer query (employer searching for candidates)."""
    if index_resumes is None or len(resumes_mapping) == 0:
        return []
    qvec = np.array(embed_text(query), dtype="float32")
    qvec = qvec.reshape(1, -1)
    k = min(top_k, index_resumes.ntotal)
    D, I = index_resumes.search(qvec, k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        item_id = resumes_mapping.get(int(idx))
        if not item_id:
            continue
        item = metadata["resumes"].get(item_id)
        score = 1.0 / (1.0 + float(dist))
        results.append({"resume_id": item_id, "text_excerpt": item["text"][:600] + ("..." if len(item["text"]) > 600 else ""), "score": score, "user_id": item["user_id"]})
    return results


# ----------------------------- Telegram Handlers -----------------------------

async def start_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = [
        [InlineKeyboardButton("Employer (I want to hire)", callback_data="role_employer")],
        [InlineKeyboardButton("Employee (I want a job)", callback_data="role_employee")],
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text("Welcome! Please choose your role:", reply_markup=reply_markup)


async def role_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    user_id = query.from_user.id
    data = query.data
    if data == "role_employer":
        metadata["users"].setdefault(str(user_id), {})["role"] = "employer"
        save_metadata()
        await query.edit_message_text("You chose: Employer. Please send the job position as a text message.\nYou can later update it with /change_job.")
    else:
        metadata["users"].setdefault(str(user_id), {})["role"] = "employee"
        save_metadata()
        await query.edit_message_text("You chose: Employee. Please upload your resume as a PDF file.\nYou can later update it with /change_resume.")


async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    text = update.message.text.strip()
    user_entry = metadata["users"].get(str(user_id))

    # If user hasn't chosen role, prompt them
    if not user_entry or "role" not in user_entry:
        await update.message.reply_text("Please select your role first by sending /start and choosing Employer or Employee.")
        return

    role = user_entry.get("role")

    # Special commands in plain text: allow quick update if they say "update" after role selection
    if role == "employer":
        if user_entry.get("awaiting_job_update", False):
            job_id = register_job(user_id, text)
            user_entry["awaiting_job_update"] = False
            save_metadata()
            await update.message.reply_text(f"Job posting updated (id={job_id}).")
            return
        if not user_entry.get("job_id"):
            job_id = register_job(user_id, text)
            await update.message.reply_text(f"Job registered (id={job_id}).")
            return
        # Otherwise treat as a search query that the employer is sending to find candidates
        results = search_resumes(text)
        if not results:
            await update.message.reply_text("No candidates found (index empty). Consider uploading resumes first or try a different query.")
            return
        reply = "Top candidate matches:\n\n"
        for r in results:
            reply += f"Candidate user_id: {r['user_id']} — Score: {r['score']:.3f}\nExcerpt:\n{r['text_excerpt']}\n\n"
        await update.message.reply_text(reply)

    elif role == "employee":
        # If the user hasn't registered a resume yet, maybe they are sending resume text instead of PDF — accept it
        if not user_entry.get("resume_id"):
            resume_id = register_resume(user_id, text)
            await update.message.reply_text(f"Resume (text) registered (id={resume_id}). I will now use this as your official resume.")
            return
        # Otherwise treat the text as a search query for jobs
        results = search_jobs(text)
        if not results:
            await update.message.reply_text("No jobs found (index empty). Consider employers posting jobs first or try a different query.")
            return
        reply = "Top job matches:\n\n"
        for r in results:
            reply += f"Job user_id: {r['user_id']} — Score: {r['score']:.3f}\n{r['text']}\n\n"
        await update.message.reply_text(reply)


async def handle_pdf_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Handles PDF uploaded by an employee as resume
    user_id = update.message.from_user.id
    user_entry = metadata["users"].get(str(user_id))
    if not user_entry or user_entry.get("role") != "employee":
        await update.message.reply_text("Please select the Employee role first (use /start). Only employees should upload PDFs as resumes.")
        return

    doc: Document = update.message.document
    if not doc.file_name.lower().endswith(".pdf"):
        await update.message.reply_text("Please upload a PDF file for your resume.")
        return

    tg_file = await doc.get_file()
    local_path = os.path.join(DATA_DIR, f"resume_{user_id}.pdf")
    await tg_file.download_to_drive(local_path)
    await update.message.reply_text("PDF received — extracting text...")

    text = extract_text_from_pdf(local_path)
    if not text:
        await update.message.reply_text("Failed to extract text from PDF. Please try a different file or upload your resume as plain text.")
        return

    resume_id = register_resume(user_id, text)
    await update.message.reply_text(f"Resume registered (id={resume_id}). You can now send prompts like 'I want a backend developer position' to find jobs.")


# ----------------------------- Commands for changing data -----------------------------

async def change_job_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    user_entry = metadata["users"].get(str(user_id), {})
    if user_entry.get("role") != "employer":
        await update.message.reply_text("Only employers can change jobs...")
        return
    user_entry["awaiting_job_update"] = True
    save_metadata()
    await update.message.reply_text("Please send the new job posting text now.")
    # Next plain text message will be handled by handle_text_message which will see no job_id and register


async def change_resume_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    user_entry = metadata["users"].get(str(user_id))
    if not user_entry or user_entry.get("role") != "employee":
        await update.message.reply_text("Only users who chose Employee can change resumes. Use /start to select Employee.")
        return
    await update.message.reply_text("Please upload your new resume as a PDF now. It will replace your previous resume.")


# ----------------------------- Admin / Utility Commands -----------------------------

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "/start - choose role (Employer / Employee)\n"
        "/change_job - replace your job posting (employers only)\n"
        "/change_resume - replace your resume with a new PDF (employees only)\n"
        "Then: send plain text prompts to search for matches. Employers searching candidates; Employees searching jobs.\n"
    )


# ----------------------------- Main -----------------------------

def main():
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_handler))
    app.add_handler(CallbackQueryHandler(role_callback, pattern="^role_"))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("change_job", change_job_cmd))
    app.add_handler(CommandHandler("change_resume", change_resume_cmd))

    # PDF document handler
    app.add_handler(MessageHandler(filters.Document.PDF, handle_pdf_document))

    # Text messages (both initial job text and search queries)
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_text_message))

    logger.info("Bot starting...")
    app.run_polling()


if __name__ == "__main__":
    main()
