import re
import argparse
from uuid import uuid4

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, SparseVectorParams, Distance, Modifier
from settings import DATA_FOLDER, DB_PATH, COLLECTION_NAME, DENSE_MODEL, SPARSE_MODEL


def load_documents():
    files = sorted(DATA_FOLDER.glob("*.pdf"))
    if not files:
        raise FileNotFoundError("No PDFs in data/. Run python download_data.py or add PDFs manually.")
    documents = []
    for path in files:
        reader = PdfReader(str(path))
        count = 0
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = re.sub(r"[ \t]+", " ", text).strip()
            if text:
                documents.append(Document(page_content=text, metadata={
                    "source_file": path.name, "page": number
                }))
                count += 1
        print(f"{path.name}: {count}/{len(reader.pages)} pages with text")
        if count == 0:
            raise ValueError(f"{path.name} has no extractable text. Use a searchable/OCR PDF.")
        if count < len(reader.pages):
            print("Warning: some pages had no text; check whether OCR is needed.")
    return documents


def build_hybrid_knowledge_base(rebuild=False):
    docs = load_documents()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    ).split_documents(docs)
    if not chunks:
        raise ValueError("No text chunks were created.")
    print(f"Created {len(chunks)} chunks. Loading embedding models...")
    dense = HuggingFaceEmbeddings(
        model_name=DENSE_MODEL, encode_kwargs={"normalize_embeddings": True}
    )
    sparse = FastEmbedSparse(model_name=SPARSE_MODEL)
    client = QdrantClient(path=str(DB_PATH))
    created = False
    try:
        if client.collection_exists(COLLECTION_NAME):
            if not rebuild:
                raise RuntimeError("Database already exists. To replace the index deliberately, stop Streamlit and run python build.py --rebuild.")
            client.delete_collection(COLLECTION_NAME)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)}
        )
        created = True
        store = QdrantVectorStore(
            client=client, collection_name=COLLECTION_NAME, embedding=dense,
            sparse_embedding=sparse, retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense", sparse_vector_name="sparse"
        )
        store.add_documents(chunks, ids=[str(uuid4()) for _ in chunks])
        count = client.count(COLLECTION_NAME, exact=True).count
        if count != len(chunks):
            raise RuntimeError(f"Expected {len(chunks)} chunks, got {count}.")
        print(f"Hybrid indexing completed! Total chunks stored: {count}")
    except Exception:
        if created:
            client.delete_collection(COLLECTION_NAME)
        raise
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Replace the existing collection")
    build_hybrid_knowledge_base(parser.parse_args().rebuild)
