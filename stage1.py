from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load
text = Path("notes.txt").read_text(encoding="utf-8")

# 2. Chunk (sizes are in characters)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_text(text)
for i, chunk in enumerate(chunks):
    print(f"--- chunk {i} ({len(chunk)} chars) ---\n{chunk}\n")

# 3. Embed and store (in memory for now, so reruns don't create duplicates)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = Chroma.from_texts(chunks, embeddings)

# 4. Retrieve
while True:
    question = input("\nQuestion (Enter to quit): ").strip()
    if not question:
        break
    for doc, distance in store.similarity_search_with_score(question, k=3):
        print(f"\n[distance {distance:.3f}] {doc.page_content}")
