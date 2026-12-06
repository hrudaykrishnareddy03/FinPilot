from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "chroma_store"
EMBEDDINGS = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


def _read(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8", errors="ignore")


import time

def build_library(docs_dir="data/docs", batch_size=80, pause=65):
    # Imported here, not at module scope: keeps torch out of the serving app.
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    files = [p for p in sorted(Path(docs_dir).glob("**/*"))
             if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}]
    docs = [Document(page_content=_read(p), metadata={"source": str(p)}) for p in files]
    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise SystemExit(f"No documents found in {docs_dir!r} - add .txt/.md/.pdf files and re-run.")

    chunks = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150).split_documents(docs)
    print(f"{len(chunks)} chunks to embed (free tier: ~{batch_size} per minute)")

    store = Chroma(persist_directory=CHROMA_DIR, embedding_function=EMBEDDINGS)
    for i in range(0, len(chunks), batch_size):
        store.add_documents(chunks[i:i + batch_size])
        print(f"  embedded {min(i + batch_size, len(chunks))}/{len(chunks)}")
        if i + batch_size < len(chunks):
            time.sleep(pause)                      # stay under 100 requests/minute
    print(f"Indexed {len(chunks)} chunks into ChromaDB")

def get_retriever(k=4):
    store = Chroma(persist_directory=CHROMA_DIR, embedding_function=EMBEDDINGS)
    return store.as_retriever(search_kwargs={"k": k})


if __name__ == "__main__":
    build_library()