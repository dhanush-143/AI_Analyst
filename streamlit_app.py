import streamlit as st
import google.generativeai as genai

from pdf_reader import read_pdf
from rag_utils import create_chunks
from rag_utils import retrieve_relevant_chunks
import os

API_KEY = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

st.set_page_config(
    page_title="AI Analyst",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CSS ----------------

st.markdown("""
<style>

.hero {
    text-align:center;
    padding:25px;
    border-radius:15px;
    background:linear-gradient(90deg,#2563EB,#7C3AED);
    color:white;
    margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- Sidebar ----------------

with st.sidebar:

    st.title("🤖 AI Analyst")

    st.success("System Online")

    st.markdown("---")

    st.write("### Features")

    st.write("✅ PDF Analysis")
    st.write("✅ Semantic Search")
    st.write("✅ Gemini AI")
    st.write("✅ Chat Mode")
    st.write("✅ Multi PDF Support")

    st.markdown("---")

    st.caption("Version 2.0")

# ---------------- Header ----------------

st.markdown("""
<div class="hero">
<h1>🤖 AI Analyst</h1>
<h3>ChatGPT + PDF RAG Assistant</h3>
</div>
""", unsafe_allow_html=True)

# ---------------- Metrics ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("AI Model", "Gemini")

with col2:
    st.metric("Retrieval", "Mini RAG")

with col3:
    st.metric("Documents", "PDF")

# ---------------- Upload ----------------

pdf_files = st.file_uploader(
    "📂 Upload PDF Files (Optional)",
    type=["pdf"],
    accept_multiple_files=True
)

# ---------------- Chat History ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- User Input ----------------

question = st.chat_input("Ask anything...")

if question:

    # show user message

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    combined_text = ""

    # PDF Mode

    if pdf_files:

        for pdf in pdf_files:

            with open(pdf.name, "wb") as f:
                f.write(pdf.getbuffer())

            combined_text += read_pdf(pdf.name)
            combined_text += "\n"

    if combined_text:

        chunks = create_chunks(combined_text)

        relevant_chunks = retrieve_relevant_chunks(
            chunks,
            question
        )

        context = "\n".join(relevant_chunks)

        prompt = f"""
You are an AI Analyst.

Answer using ONLY the information below.

Information:
{context}

Question:
{question}
"""

    else:

        # Normal ChatGPT Mode

        prompt = question

    response = model.generate_content(prompt)

    answer = response.text

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    # Show Sources only if PDF used

    if combined_text:

        st.subheader("📄 Source Chunks")

        for i, chunk in enumerate(relevant_chunks):

            with st.expander(
                f"📄 Source Chunk {i+1}"
            ):
                st.write(chunk)