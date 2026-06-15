import fitz  # PyMuPDF
import os
from groq import Groq
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Embedding model loading
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

def extract_text_with_pages(uploaded_file):
    """PDF se page-wise text extract karo"""
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append({
                "page_num": i + 1,
                "text": text
            })
    
    return pages

def create_vector_store(pages):
    """Break the pages in chunks and create FAISS vector store"""
    
    # prepare all the pages in document format
    documents = []
    metadatas = []
    
    for page in pages:
        documents.append(page["text"])
        metadatas.append({"page_num": page["page_num"]})
    
    # Chunking — every chunk ~500 words, 50 words overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    
    chunks = []
    chunk_metadatas = []
    
    for i, doc in enumerate(documents):
        splits = text_splitter.split_text(doc)
        for split in splits:
            chunks.append(split)
            chunk_metadatas.append(metadatas[i])  # Page number tracking
    
    # FAISS vector store banao
    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=chunk_metadatas
    )
    
    return vector_store

def ask_question(vector_store, user_question, language="English"):
    """User question ke basis pe relevant chunks dhundo aur answer do"""
    
    # Top 3 relevant chunks retrieve karo
    results = vector_store.similarity_search(user_question, k=5)
    
    # Context aur page numbers prepare karo
    context = ""
    page_nums = set()
    
    for doc in results:
        context += f"\n[Page {doc.metadata['page_num']}]\n{doc.page_content}\n"
        page_nums.add(doc.metadata['page_num'])
    
    # Language instruction
    if language == "Hindi":
        lang_instruction = "Answer in Hindi language only."
    elif language == "Hinglish":
        lang_instruction = "Answer in Hinglish (mix of Hindi and English) — easy aur conversational tone mein."
    else:
        lang_instruction = "Answer in English."
    
    prompt = f"""You are a helpful assistant. Answer the user's question based ONLY on the provided PDF content.
Always mention the page number(s) where you found the answer at the end, like: (Source: Page X) or (Source: Pages X, Y).
If the answer is not found in the content, say so clearly.
{lang_instruction}

Relevant PDF Content:
{context}

User Question: {user_question}
"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
    )
    
    return response.choices[0].message.content