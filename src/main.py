import streamlit as st
import pdfplumber
from huggingface_hub import InferenceClient
import os

# ==========================
# CONFIGURATION
# ==========================
HF_TOKEN = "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"  # <--- paste your HF token here
MODEL_ID = "ibm-granite/granite-3.3-8b-instruct"  # ✅ Correct Granite model

# Initialize Granite client
client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)


# ==========================
# FUNCTIONS
# ==========================
def extract_text_from_pdf(pdf_file):
    """Extract all text from an uploaded PDF file."""
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
    return text


def chunk_text(text, chunk_size=800):
    """Split text into smaller overlapping chunks for better retrieval."""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks


def ask_granite(context, query):
    """Send prompt to IBM Granite and return response."""
    prompt = f"""You are StudyMate, a helpful study assistant.
Context:
{context}

Question: {query}
Answer:"""

    try:
        response = client.text_generation(
            prompt,
            max_new_tokens=400,
            temperature=0.7,
            return_full_text=False
        )
        return response
    except Exception as e:
        return f"❌ Granite API Error: {e}"


# ==========================
# STREAMLIT UI
# ==========================
st.set_page_config(page_title="📘 StudyMate", layout="wide")
st.title("📘 StudyMate - AI Powered Learning Assistant")

st.sidebar.header("Upload your study material")
uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    all_text = extract_text_from_pdf(uploaded_file)

    if all_text.strip():
        st.success("✅ PDF loaded successfully!")
        chunks = chunk_text(all_text)

        query = st.text_input("🔍 Ask a question about your material:")
        if query:
            # For now, send full text (or top chunks)
            context = "\n".join(chunks[:5])
            answer = ask_granite(context, query)

            st.subheader("🤖 StudyMate Answer")
            st.write(answer)
    else:
        st.error("❌ No text extracted from the PDF. Try another file.")
else:
    st.info("📂 Please upload a PDF to get started.")