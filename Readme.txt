# 📄 Agentic PDF + API Question Answering App

An intelligent **Agentic AI** application built with **Streamlit**, **LangChain**, **FAISS**, and **Google Gemini** that can:
- Extract and process text from uploaded PDF files.
- Answer questions based on the document’s content.
- Automatically fall back to an **external API (Google Gemini)** if local search doesn’t find relevant results.
- Store conversation history and responses locally.

---

## 🚀 Features

✅ **Agentic Decision Making**  
The app decides whether to answer from the local PDF knowledge base or query an online API, ensuring accurate results.

✅ **PDF Text Extraction**  
Uses `PyMuPDF` to extract clean text from uploaded PDF files.

✅ **Vector Search with FAISS**  
Converts PDF text into embeddings for semantic search and retrieval.

✅ **External API Integration**  
If a question can’t be answered locally, the app queries **Google Gemini** for a broader knowledge base.

✅ **Local Storage**  
- Stores embeddings in FAISS.
- Maintains chat history in SQLite.
- Saves session data in a local JSON file.

✅ **Streamlit UI**  
A clean and interactive interface for document upload and Q&A.

---

## 🛠️ Tech Stack

- **Python 3.11+**
- **Streamlit** – UI Framework
- **LangChain** – Orchestrating LLM and tools
- **FAISS** – Vector database for embeddings
- **PyMuPDF** – PDF text extraction
- **Hugging Face Transformers** – Local model inference
- **Google Gemini API** – External fallback knowledge source
- **SQLite** – Chat history storage

---


## ⚙️ Installation

1. Clone the repository
```bash
git clone https://github.com/Charansingh8178/Smart-Doc-Assistant.git

- pip install -r requirements.txt

2. Create a .env file: 

- GOOGLE_API_KEY=your_google_gemini_api_key
- Get your API key from here :- "https://aistudio.google.com/apikey"

3. Once all requirements done run the app by:
- streamlit run phase1.py

🤖 Agent Workflow

- User uploads PDF

- Text extracted → split into chunks → embeddings generated → stored in FAISS

- User asks a question

- System searches FAISS:

- If found: Answer from local PDF data using Hugging Face LLM

- If not found: Query Google Gemini API

- Store Q&A in SQLite and JSON


I have included one pdf named "India" which is contains data copied from wikipedia "https://en.wikipedia.org/wiki/History_of_India" and asked to summarize it and attached the screenshot in Demo folder. 
