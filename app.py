import os
import json
import numpy as np
from flask import Flask, request, jsonify, render_template
from openai import OpenAI, APIError, RateLimitError
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# --- Global State for In-Memory Storage ---
vector_db = []
sessions = {}  # Format: {"session_id": [{"role": "user", "content": "..."}]}
MAX_HISTORY = 5 # Store last 5 message pairs (10 messages total)
SIMILARITY_THRESHOLD = 0.70 # Minimum cosine similarity to use a chunk

# --- Helper Functions ---

def chunk_text(text, chunk_size=400, overlap=50):
    """Approximates chunking by words to simulate token limits."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def get_embedding(text):
    """Generates an embedding vector using OpenAI."""
    try:
        response = client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Embedding error: {e}")
        return None

def initialize_knowledge_base():
    """Loads docs, chunks them, and generates embeddings."""
    print("Initializing knowledge base...")
    try:
        with open('docs.json', 'r') as f:
            docs = json.load(f)
    except FileNotFoundError:
        print("docs.json not found.")
        return

    for doc in docs:
        chunks = chunk_text(doc['content'])
        for chunk in chunks:
            embedding = get_embedding(chunk)
            if embedding:
                vector_db.append({
                    "title": doc['title'],
                    "content": chunk,
                    "embedding": embedding
                })
    print(f"Successfully vectorized {len(vector_db)} chunks.")

# Initialize the vector DB when the server starts
initialize_knowledge_base()

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    session_id = data.get("sessionId")
    user_message = data.get("message")

    if not session_id or not user_message:
        return jsonify({"error": "Missing sessionId or message"}), 400

    # 1. Generate embedding for user query
    query_embedding = get_embedding(user_message)
    if not query_embedding:
        return jsonify({"error": "Failed to generate query embedding"}), 500

    # 2. Similarity Search (RAG Retrieval)
    retrieved_context = []
    if vector_db:
        # Extract all embeddings from the DB
        db_embeddings = [item['embedding'] for item in vector_db]
        
        # Calculate cosine similarity using scikit-learn
        similarities = cosine_similarity([query_embedding], db_embeddings)[0]
        
        # Get top 3 indices sorted by highest similarity
        top_3_indices = np.argsort(similarities)[-3:][::-1]

        for idx in top_3_indices:
            score = similarities[idx]
            if score >= SIMILARITY_THRESHOLD:
                retrieved_context.append(vector_db[idx]['content'])
            
    # 3. Handle Context & Fallback
    if not retrieved_context:
        context_str = "No relevant documents found. State clearly that you do not have sufficient information to answer the question based on the knowledge base."
    else:
        context_str = "\n\n".join(retrieved_context)

    # 4. Conversation History Handling
    if session_id not in sessions:
        sessions[session_id] = []
    
    history = sessions[session_id]

    # 5. Construct Prompt
    system_prompt = (
        "You are a helpful IT support assistant. "
        "Answer the user's question ONLY using the provided retrieved context. "
        "If the answer is not contained in the context, do not guess. Say you don't have enough information.\n\n"
        f"RETRIEVED CONTEXT:\n{context_str}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    # 6. Call LLM
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages,
            temperature=0.2, # Low temperature for grounded responses
            max_tokens=250
        )
        
        assistant_reply = response.choices[0].message.content
        tokens_used = response.usage.total_tokens

        # Update History
        sessions[session_id].append({"role": "user", "content": user_message})
        sessions[session_id].append({"role": "assistant", "content": assistant_reply})
        
        # Enforce history limit
        if len(sessions[session_id]) > MAX_HISTORY * 2:
            sessions[session_id] = sessions[session_id][-(MAX_HISTORY * 2):]

        return jsonify({
            "reply": assistant_reply,
            "tokensUsed": tokens_used,
            "retrievedChunks": len(retrieved_context)
        })

    except RateLimitError:
        return jsonify({"error": "API Rate limit exceeded. Try again later."}), 429
    except APIError as e:
        return jsonify({"error": f"OpenAI API Error: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": "An unexpected error occurred."}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)