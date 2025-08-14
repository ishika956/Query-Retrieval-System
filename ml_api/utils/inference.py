from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import google.generativeai as genai
import re
import json
from concurrent.futures import ThreadPoolExecutor

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')


def get_chunks(text, chunk_size=1000, overlap=100):
    """
    Split text into chunks of `chunk_size` words with `overlap` words overlap.
    Larger chunk_size -> fewer chunks -> faster FAISS index build.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        if len(chunk_words) > 0:
            chunks.append(" ".join(chunk_words))
        start += chunk_size - overlap
    return chunks

import os
import pickle

def get_faiss_index(chunks, cache_key="default"):
    index_path = f"cache/{cache_key}.index"
    chunks_path = f"cache/{cache_key}_chunks.pkl"
    embeddings_path = f"cache/{cache_key}_embeddings.pkl"  # NEW

    if os.path.exists(index_path) and os.path.exists(chunks_path) and os.path.exists(embeddings_path):
        print(f"🔁 Loading FAISS index, chunks, and embeddings from cache for key: {cache_key}")
        index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        with open(embeddings_path, "rb") as f:  # NEW
            embeddings = pickle.load(f)         # NEW
        return index, chunks

    print(f"⚙️ Building FAISS index for key: {cache_key}")
    embeddings = model.encode(chunks, batch_size=32, show_progress_bar=False)  # UPDATED
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    os.makedirs("cache", exist_ok=True)
    faiss.write_index(index, index_path)
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)
    with open(embeddings_path, "wb") as f:  # NEW
        pickle.dump(embeddings, f)          # NEW

    print(f"💾 FAISS index, chunks, and embeddings cached at: {index_path}")
    return index, chunks


def retrieve_clauses(index, chunks, query, k=20):
    q_embed = model.encode([query])
    _, I = index.search(np.array(q_embed), k)
    return [chunks[i] for i in I[0]]


from mistralai import Mistral
import os
import hashlib
import json

def get_llm_decision(query, parsed, clauses):
    # Create unique cache key
    combined_input = json.dumps({
        "query": query,
        "parsed": parsed,
        "clauses": clauses
    }, sort_keys=True)
    cache_key = hashlib.md5(combined_input.encode()).hexdigest()

    cache_dir = "cache/llm_responses"
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{cache_key}.txt")

    # If cached, load and return
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            print(f"✅ Loaded LLM response from cache: {cache_path}")
            return f.read().strip()

    # Connect to Mistral
    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

    prompt = f"""
User Query: {query}
Parsed Info: {parsed}

Relevant Clauses:
{chr(10).join(f"- {c}" for c in clauses)}

Answer the user's query strictly and concisely.
If the query asks for a list, return each item on a separate line using real newlines.
Do not use numbering, bullets, or extra formatting.
"""

    # Generate completion
    response = client.chat.complete(
        model="mistral-medium",  # you can also use mistral-large-latest or mistral-small
        messages=[{"role": "user", "content": prompt}]
    )

    reply = response.choices[0].message.content.strip()
    reply = reply.replace("\\n", "\n")

    # Save to cache
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(reply)

    print(f"💾 LLM response cached at: {cache_path}")
    return reply




def parse_query(query):
    age = re.search(r"(\d+)[- ]?year[- ]?old", query)
    gender = "male" if "male" in query.lower() else "female"
    procedure = re.findall(r"(surgery|operation|treatment|procedure)[^,]*", query)
    location = re.search(r"in (\w+)", query)
    duration = re.search(r"(\d+)[- ]?(month|year)", query)

    return {
        "age": int(age.group(1)) if age else None,
        "gender": gender,
        "procedure": procedure[0] if procedure else None,
        "location": location.group(1) if location else None,
        "policy_duration": f"{duration.group(1)} {duration.group(2)}" if duration else None
    }


import hashlib

def get_cache_key_from_text(text):
    return hashlib.md5(text.encode()).hexdigest()

# Prepare the index and chunks once per text batch
def prepare_index_and_chunks(text, chunk_size=1000, overlap=100):
    chunks = get_chunks(text, chunk_size=chunk_size, overlap=overlap)
    cache_key = get_cache_key_from_text(text)
    index, all_chunks = get_faiss_index(chunks, cache_key=cache_key)
    return index, all_chunks

# Process a single query but using precomputed index and chunks
def process_single_query(query, index, all_chunks):
    relevant = retrieve_clauses(index, all_chunks, query)
    parsed = parse_query(query)
    answer = get_llm_decision(query, parsed, relevant)
    return answer


from concurrent.futures import ThreadPoolExecutor

def process_queries_parallel(queries, text, max_workers=5, chunk_size=1000, overlap=100):
    index, all_chunks = prepare_index_and_chunks(
        text, 
        chunk_size=chunk_size, 
        overlap=overlap
    )

    def handle_query(q):
        return process_single_query(q, index, all_chunks)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(handle_query, queries))

    return results

