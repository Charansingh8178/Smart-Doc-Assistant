import fitz  # PyMuPDF
from PIL import Image
from io import BytesIO
import streamlit as st
import sqlite3
import json
import os
import time
import torch
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings

# Load .env file
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Google Gemini integration
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    st.warning(" Error setting Gemini")

def setup_gemini(api_key):
    if GEMINI_AVAILABLE and api_key:
        try:
            genai.configure(api_key=api_key)
            return genai.GenerativeModel("gemini-2.0-flash")
        except Exception as e:
            st.error(f"Error setting up Gemini: {str(e)}")
            return None
    return None

def search_with_gemini(model, query):
    if not model:
        return "Gemini  not available"
    try:
        prompt = f"You are a helpful AI assistant. Answer the following question:\n\n{query}"
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error getting response from Gemini: {str(e)}"

@st.cache_resource
def load_models():
    embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    model_id = "microsoft/phi-2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            max_memory={0: "7GB", "cpu": "4GB"},
            torch_dtype=torch.float16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=150,
        temperature=0.1,
        repetition_penalty=1.2,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_full_text=False
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    return embedding_model, llm

DATA_FILE = 'data.json'

def load_data():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return []
    return []

def save_data(data):
    try:
        with open(DATA_FILE, 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        st.error(f"Error saving data: {str(e)}")

def split_paragraphs(rawtext):
    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=800,
        chunk_overlap=100,
        length_function=len
    )
    texts = text_splitter.split_text(rawtext)
    return [text for text in texts if len(text.strip()) > 50]

def parsing(file_bytes):
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        texts, images, text_chunks = [], [], []
        for page_number in range(len(doc)):
            page = doc[page_number]
            text = page.get_text()
            if text.strip():
                texts.append(text)
                chunks = split_paragraphs(text)
                text_chunks.extend(chunks)
            for img in page.get_images(full=True):
                xref = img[0]
                image_data = doc.extract_image(xref)
                image = Image.open(BytesIO(image_data["image"]))
                images.append(image)
        doc.close()
        return texts, images, text_chunks
    except Exception as e:
        st.error(f"Error parsing PDF: {str(e)}")
        return [], [], []

def save_to_db(doc_name, user_query, answer, answer_type="PDF"):
    try:
        conn = sqlite3.connect("pdf.db")
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS info (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                Document_name TEXT,
                Your_query TEXT,
                Answer TEXT,
                Answer_type TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("INSERT INTO info (Document_name, Your_query, Answer, Answer_type) VALUES (?, ?, ?, ?)", 
                      (doc_name, user_query, answer, answer_type))
        conn.commit()
        conn.close()
    except Exception as e:
        st.error(f"Error saving to database: {str(e)}")

def main():
    st.set_page_config(page_title="PDF Q&A with AI", layout="wide")
    st.title("PDF Q&A ")
    gemini_model = setup_gemini(GEMINI_API_KEY)
    if gemini_model:
        st.sidebar.success(" Gemini configured ")
    else:
        st.sidebar.success("Not able to setup Gemini")

    with st.spinner("Loading AI models..."):
        embedding_model, llm = load_models()
        st.success("Models loaded successfully!")
    uploaded_file = st.file_uploader(
        "Select your PDF file",
        type=['pdf']
    )

    if st.button("Process PDF", type="primary"):
        if uploaded_file:
            file_bytes = uploaded_file.read()
            texts, images, text_chunks = parsing(file_bytes)
            if text_chunks:
                store = FAISS.from_texts(text_chunks, embedding_model)
                os.makedirs("./vectorstore", exist_ok=True)
                store.save_local("./vectorstore")
                st.session_state.vectorstore_created = True
                st.session_state.processed_file = uploaded_file.name
                st.success("PDF processed and vector DB created")
        else:
            st.warning(" Please upload a PDF file.")

    user_query = st.text_input("Enter your question:")

    if user_query:
        answer_source = None
        final_answer = None
        if st.session_state.get("vectorstore_created", False):
            try:
                loaded_store = FAISS.load_local(
                    "./vectorstore",
                    embedding_model,
                    allow_dangerous_deserialization=True
                )
                retriever = loaded_store.as_retriever(search_kwargs={"k": 3})
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm, chain_type="stuff", retriever=retriever
                )
                result = qa_chain({"query": user_query})
                if result["result"].strip():
                    final_answer = result["result"]
                    answer_source = "PDF"
            except Exception as e:
                st.error(f"Error in PDF search: {e}")
        if not final_answer and gemini_model:
            final_answer = search_with_gemini(gemini_model, user_query)
            answer_source = "Gemini"
        if final_answer:
            st.markdown(f"**Answer Source:** {answer_source}")
            st.write(final_answer)

            save_to_db(
                st.session_state.get("processed_file", "No PDF"),
                user_query,
                final_answer,
                answer_type=answer_source
            )
        else:
            st.warning("No answer found from either PDF or Gemini.")


if __name__ == "__main__":
    main()
