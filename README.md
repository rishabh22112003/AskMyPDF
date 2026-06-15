[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ask-mypdf2003.streamlit.app/)

# 📄 AskMyPDF — Intelligent PDF Q&A with RAG

An AI-powered document assistant that lets you upload any PDF and ask questions about its content — with accurate answers and page number references.

## ✨ Features

- 📄 **PDF Upload** — Upload any PDF document
- 🧠 **RAG Pipeline** — Retrieval Augmented Generation for accurate answers
- 📍 **Page References** — Every answer includes source page numbers
- 🌐 **Multilingual** — Get answers in English, Hindi, or Hinglish
- ⚡ **Fast Inference** — Powered by Groq (Llama 3.3 70B)

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend & UI | Streamlit |
| LLM | Groq (Llama 3.3 70B Versatile) |
| Embeddings | HuggingFace (all-MiniLM-L6-v2) |
| Vector Store | FAISS |
| PDF Extraction | PyMuPDF |
| RAG Framework | LangChain |

## 🔄 How It Works

```
1. Upload PDF  →  Text extracted page-wise (PyMuPDF)
2. Text        →  Chunks (RecursiveCharacterTextSplitter)
3. Chunks      →  Embeddings (HuggingFace Sentence Transformers)
4. Embeddings  →  Stored in FAISS Vector Store
5. User Question → Similar chunks retrieved from FAISS
6. Chunks + Question → Groq LLM → Answer with Page Numbers
```

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Groq API Key — free at [console.groq.com](https://console.groq.com)

### Installation

```bash
# Clone the repository
git clone https://github.com/rishabh22112003/AskMyPDF.git
cd AskMyPDF

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the root directory:

```
GROQ_API_KEY=your_groq_api_key_here
```

### Run

```bash
streamlit run app.py
```

## 📁 Project Structure

```
AskMyPDF/
├── app.py              # Streamlit UI
├── utils.py            # RAG pipeline logic
├── requirements.txt    # Dependencies
├── .env                # API keys (not uploaded)
└── .gitignore
```

## 🎯 Use Cases

- 📚 Study from textbooks — ask questions instead of reading
- 📋 Understand long reports quickly
- 🔍 Extract specific information from documents
- 🌐 Get answers in your preferred language