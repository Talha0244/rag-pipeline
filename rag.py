import os
import json
import numpy as np
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ─── Step 1: Document Load ─────────────────────────────
def load_document(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"✅ Document loaded!")
    print(f"📄 Total characters: {len(text)}\n")
    return text


def create_chunks(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


# ─── Step 2: Embeddings Banao ──────────────────────────
def get_embeddings(chunks):
    print("🔢 Embeddings ban rahi hain Groq se...")

    embeddings = []

    for i, chunk in enumerate(chunks):
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": """Given a text, return ONLY a JSON array of exactly 
                    20 numbers between -1 and 1 that represent the semantic meaning 
                    of the text. Return nothing else, no explanation."""
                },
                {
                    "role": "user",
                    "content": f"Text: {chunk}"
                }
            ]
        )

        raw = response.choices[0].message.content.strip()
        numbers = json.loads(raw)
        embeddings.append(numbers)
        print(f"  ✓ Chunk {i+1}/{len(chunks)} done")

    embeddings = np.array(embeddings)

    print(f"\n✅ Embeddings ban gayi!")
    print(f"📊 Total embeddings: {len(embeddings)}")
    print(f"📐 Har embedding ki size: {len(embeddings[0])} numbers\n")

    return embeddings


# ─── Step 3A: Vector Store ─────────────────────────────
def create_vector_store(chunks, embeddings):
    vector_store = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vector_store.append({
            "id": i,
            "text": chunk,
            "embedding": embedding
        })

    print(f"✅ Vector store ready! {len(vector_store)} chunks stored\n")
    return vector_store


# ─── Step 3B: Cosine Similarity ────────────────────────
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    magnitude1 = np.linalg.norm(vec1)
    magnitude2 = np.linalg.norm(vec2)
    similarity = dot_product / (magnitude1 * magnitude2)
    return similarity


# ─── Step 3C: Search ───────────────────────────────────
def search(query, vector_store, top_k=2):
    print(f"🔍 Searching: '{query}'")

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """Given a text, return ONLY a JSON array of exactly 
                20 numbers between -1 and 1 that represent the semantic meaning 
                of the text. Return nothing else, no explanation."""
            },
            {
                "role": "user",
                "content": f"Text: {query}"
            }
        ]
    )

    raw = response.choices[0].message.content.strip()
    query_embedding = np.array(json.loads(raw))

    scores = []
    for item in vector_store:
        score = cosine_similarity(query_embedding, item["embedding"])
        scores.append((score, item["text"]))

    scores.sort(key=lambda x: x[0], reverse=True)

    top_chunks = [text for score, text in scores[:top_k]]
    return top_chunks


# ─── Step 4: Final Answer Banao ────────────────────────
def generate_answer(query, relevant_chunks):
    print("🤖 Answer generate ho raha hai...\n")

    # Chunks ko ek saath mila do — context banega
    context = "\n\n".join(relevant_chunks)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """Tum ek helpful assistant ho.
                Tumhe ek context diya jayega aur usi context ki 
                basis pe question ka jawab dena hai.
                Agar context mein jawab nahi hai toh kaho:
                'Mujhe is topic ke baare mein information nahi hai.'
                Context ke bahar ki information mat do."""
            },
            {
                "role": "user",
                "content": f"""Context:
{context}

Question: {query}"""
            }
        ]
    )

    answer = response.choices[0].message.content
    return answer


# ─── Full RAG Pipeline ─────────────────────────────────
def rag_pipeline(query, vector_store):
    print("=" * 50)

    # Step 3 — Relevant chunks dhoondo
    relevant_chunks = search(query, vector_store)

    # Step 4 — Answer generate karo
    answer = generate_answer(query, relevant_chunks)

    print(f"❓ Question: {query}")
    print(f"\n💡 Answer:\n{answer}")
    print("=" * 50)


# ─── Run Karo ──────────────────────────────────────────
if __name__ == "__main__":

    # Step 1 — Document + Chunks
    text = load_document("document.txt")
    chunks = create_chunks(text)
    print(f"📦 Total chunks: {len(chunks)}\n")

    # Step 2 — Embeddings
    embeddings = get_embeddings(chunks)

    # Step 3 — Vector Store
    vector_store = create_vector_store(chunks, embeddings)

    # Full RAG — Questions Poochho!
    rag_pipeline("What is Machine Learning?", vector_store)
    rag_pipeline("What is RAG?",              vector_store)
    rag_pipeline("What is cricket?",          vector_store)
