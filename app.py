# app.py

import os
import gradio as gr
from huggingface_hub import InferenceClient
from rag_pipeline import load_documents, chunk_text, create_vector_store, retrieve


# 🔐 HuggingFace token
HF_TOKEN = os.getenv("HF_TOKEN")

MODEL_NAME = "Qwen/Qwen3-Coder-Next"

client = InferenceClient(token=HF_TOKEN)


# 1️⃣ Load + Prepare Documents
raw_text = load_documents("data/docs.txt")
chunks = chunk_text(raw_text, chunk_size=500, overlap=100)
index = create_vector_store(chunks)


# 2️⃣ RAG Chat Function
def chat_with_rag(message, history):

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(message, index, chunks, k=3)

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are a technical documentation assistant.

Answer ONLY using the context below.
If the answer is not in the context, say:
"I don't know based on the provided documents."

Context:
----------------
{context}
----------------

Question:
{message}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "system", "content": prompt}],
        max_tokens=200,
        temperature=0.3,
    )

    answer = response.choices[0].message.content

    # Show sources for transparency
    sources = "\n\n--- SOURCES ---\n"
    for i, chunk in enumerate(retrieved_chunks):
        sources += f"\n[Chunk {i+1}]\n{chunk}\n"

    return answer + sources


# 3️⃣ Gradio Interface
demo = gr.ChatInterface(
    fn=chat_with_rag,
    title="📚 Technical Documentation RAG Assistant",
)

demo.launch()
