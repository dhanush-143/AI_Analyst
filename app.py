import google.generativeai as genai

from pdf_reader import read_pdf
from rag_utils import create_chunks
from rag_utils import retrieve_relevant_chunks
import os

API_KEY = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

pdf_text = read_pdf("The_AI_Analyst.pdf")
pdf_text = pdf_text.replace("\n", " ")

chunks = create_chunks(pdf_text)

question = input("Ask a question about the PDF: ")

relevant_chunks = retrieve_relevant_chunks(
    chunks,
    question
)

context = "\n".join(relevant_chunks)

prompt = f"""
You are an AI Analyst.

Answer using ONLY the retrieved information.

Retrieved Content:
{context}

Question:
{question}
"""

response = model.generate_content(prompt)

print("\nAnswer:\n")
print(response.text)