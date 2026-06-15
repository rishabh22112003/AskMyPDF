import streamlit as st
from utils import extract_text_with_pages, create_vector_store, ask_question

st.set_page_config(page_title="PDF Q&A (RAG)", page_icon="📄")

st.title("📄 PDF Q&A with RAG")
st.markdown("Upload a PDF and ask anything — answers with page numbers!")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    language = st.radio(
        "Response Language",
        ["English", "Hindi", "Hinglish"],
        index=0
    )
    st.info(f"Current: **{language}**")
    
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. PDF upload → Text extract")
    st.markdown("2. Text → Chunks → Embeddings")
    st.markdown("3. Question → Relevant chunks fetch")
    st.markdown("4. Chunks + Question → LLM → Answer")

# PDF Upload
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    
    if "filename" not in st.session_state or st.session_state.filename != uploaded_file.name:
        
        with st.spinner("📖 Extracting text from PDF..."):
            pages = extract_text_with_pages(uploaded_file)
            st.session_state.pages = pages
        
        with st.spinner("🧠 Creating embeddings & vector store... (Please wait..)"):
            vector_store = create_vector_store(pages)
            st.session_state.vector_store = vector_store
        
        st.session_state.filename = uploaded_file.name
        st.session_state.chat_history = []
        
    st.success(f"✅ PDF loaded! ({len(st.session_state.pages)} pages processed)")

    # Chat history display
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # User input
    user_question = st.chat_input("Ask a question about the PDF...")

    if user_question:
        with st.chat_message("user"):
            st.write(user_question)
        st.session_state.chat_history.append({"role": "user", "content": user_question})

        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching relevant content..."):
                answer = ask_question(
                    st.session_state.vector_store,
                    user_question,
                    language=language
                )
            st.write(answer)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

else:
    st.info("👆 Please upload a PDF to get started.")