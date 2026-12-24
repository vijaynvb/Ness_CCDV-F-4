import os
import uuid
from io import BytesIO

import anthropic
import numpy as np
import voyageai
from pypdf import PdfReader

# Claude model used to answer - override with CLAUDE_MODEL env var. Needs ANTHROPIC_API_KEY.
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

# Voyage AI embedding model used for retrieval - override with VOYAGE_MODEL. Needs VOYAGE_API_KEY.
EMBEDDING_MODEL = os.getenv("VOYAGE_MODEL", "voyage-3.5")

# Keep the last 3 question/answer pairs plus the new question, so the prompt stays small.
MAX_MESSAGES = 7

SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions about the \
user's uploaded PDF documents.

Rules:
- Answer questions about the documents only from the document excerpts below.
- Use the earlier conversation to understand follow-up questions and to answer questions \
about the conversation itself.
- If the excerpts do not contain the answer, say you don't know.
- If the user just greets you, greet them back and invite a question about the documents.
- Keep answers concise and mention the file and page you used.

Document excerpts:
{context}
"""

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# Step 1 - Load: one record per PDF page, with the file name and page number as metadata
def load_pdfs(pdf_files) -> list[dict]:
    """Load uploaded PDFs (objects with .name and .getvalue(), like Streamlit's UploadedFile)."""
    docs = []
    for pdf in pdf_files:
        reader = PdfReader(BytesIO(pdf.getvalue()))
        for number, page in enumerate(reader.pages, start=1):
            docs.append(
                {"text": page.extract_text() or "", "source": pdf.name, "page_label": str(number)}
            )
    return docs


# Split text into overlapping chunks, preferring paragraph, line, then word boundaries
def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            for separator in ("\n\n", "\n", " "):
                cut = text.rfind(separator, start + chunk_size // 2, end)
                if cut != -1:
                    end = cut
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def embed(texts: list[str], input_type: str) -> list[list[float]]:
    """Embed texts with Voyage AI (Anthropic's recommended embeddings provider)."""
    client = voyageai.Client()  # reads VOYAGE_API_KEY from the environment
    vectors = []
    for i in range(0, len(texts), 128):  # Voyage accepts up to 128 texts per request
        batch = texts[i : i + 128]
        vectors += client.embed(batch, model=EMBEDDING_MODEL, input_type=input_type).embeddings
    return vectors


class VectorStore:
    """In-memory vector index: Voyage embeddings searched by cosine similarity."""

    def __init__(self, ids, texts, metadatas):
        self.ids, self.texts, self.metadatas = ids, texts, metadatas
        vectors = np.array(embed(texts, input_type="document"), dtype=float)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def get(self) -> dict:
        return {"ids": self.ids}

    def search(self, query: str, k: int) -> list[tuple[str, dict]]:
        query_vector = np.array(embed([query], input_type="query")[0], dtype=float)
        query_vector /= np.linalg.norm(query_vector)
        best = np.argsort(self.vectors @ query_vector)[::-1][:k]
        return [(self.texts[i], self.metadatas[i]) for i in best]


# Steps 2 and 3 - Split into overlapping chunks, then embed them with Voyage into an index (in memory, no persistence)
def build_vectorstore(docs: list[dict]) -> VectorStore:
    ids, texts, metadatas = [], [], []
    for doc in docs:
        for chunk in split_text(doc["text"]):
            ids.append(uuid.uuid4().hex)
            texts.append(chunk)
            metadatas.append({"source": doc["source"], "page_label": doc["page_label"]})
    if not texts:
        raise ValueError("No text found in these PDFs. Scanned PDFs need OCR before they can be searched.")
    return VectorStore(ids, texts, metadatas)


class PDFChatAgent:
    """Retrieval-augmented chat over one index, calling Claude through the Anthropic SDK."""

    def __init__(self, vectorstore: VectorStore):
        self.vectorstore = vectorstore
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.threads: dict[str, list[dict]] = {}  # thread_id -> conversation messages

    # Step 5 - Retrieve: vector-search the PDFs for every question and put the best passages in the
    # system prompt, so retrieval always runs and the model needs no tool.
    def _search(self, query: str, k: int) -> list[tuple[str, dict]]:
        return self.vectorstore.search(query, k)

    def _system_prompt(self, messages: list[dict]) -> str:
        questions = [m["content"] for m in messages if m["role"] == "user"]
        queries = [(questions[-1], 3)]
        if len(questions) > 1:
            # Also search the recent questions together, so a follow-up like
            # "can I use it for homework?" still finds the passages the earlier answer used
            queries.append((" ".join(questions[-3:]), 2))
        hits = [hit for query, k in queries for hit in self._search(query, k)]
        unique_hits = list({text: (text, meta) for text, meta in hits}.values())
        excerpts = "\n\n".join(
            f"[{meta['source']}, page {meta['page_label']}]\n{text}" for text, meta in unique_hits
        )
        return SYSTEM_PROMPT_TEMPLATE.format(context=excerpts)

    def ask(self, question: str, thread_id: str) -> str:
        history = self.threads.setdefault(thread_id, [])
        history.append({"role": "user", "content": question})
        # Step 4 - Memory: send only the recent turns (must start with a user message)
        messages = history[-MAX_MESSAGES:]
        if messages[0]["role"] != "user":
            messages = messages[1:]

        response = self.client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=self._system_prompt(messages),
            messages=messages,
        )
        answer = "".join(block.text for block in response.content if block.type == "text")
        history.append({"role": "assistant", "content": answer})
        return answer


# Create an agent for one vector store: retrieval on every question plus conversation memory
def build_agent(vectorstore: VectorStore) -> PDFChatAgent:
    return PDFChatAgent(vectorstore)


# Ask the agent a question; the thread_id keeps each conversation separate
def ask_question(agent: PDFChatAgent, question: str, thread_id: str) -> str:
    return agent.ask(question, thread_id)
