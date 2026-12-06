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


def build_library(docs_dir="data/docs"):
    # Imported here, not at module scope: keeps torch out of the serving app.
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    files = [p for p in sorted(Path(docs_dir).glob("**/*"))
             if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}]
    docs = [Document(page_content=_read(p), metadata={"source": str(p)}) for p in files]
    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise SystemExit(f"No documents found in {docs_dir!r} - add .txt/.md/.pdf files and re-run.")
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
    Chroma.from_documents(chunks, EMBEDDINGS, persist_directory=CHROMA_DIR)
    print(f"Indexed {len(chunks)} chunks into ChromaDB")


def get_retriever(k=4):
    store = Chroma(persist_directory=CHROMA_DIR, embedding_function=EMBEDDINGS)
    return store.as_retriever(search_kwargs={"k": k})


if __name__ == "__main__":
    build_library()