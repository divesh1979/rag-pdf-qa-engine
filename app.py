import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from src.document_loader import DocumentProcessor
from src.vector_store import DEFAULT_MIN_COSINE_SIMILARITY, VectorStoreManager
from src.rag_engine import AdvancedRAGEngine

load_dotenv()

# Streamlit Page Configuration
st.set_page_config(
    page_title="Enterprise RAG Document Q&A",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1E88E5; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.05rem; color: #555; margin-bottom: 1.5rem; }
    .citation-box { background-color: #F0F4F8; padding: 0.8rem; border-radius: 8px; border-left: 4px solid #1E88E5; margin-top: 0.5rem; }
    .badge { background-color: #E3F2FD; color: #0D47A1; padding: 3px 8px; border-radius: 12px; font-weight: 600; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


def initialize_session():
    """Initialize persistent Streamlit session variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_manager" not in st.session_state:
        st.session_state.vector_manager = None
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []


def build_or_load_vector_store(pdf_directory: str, chunk_size: int, chunk_overlap: int, api_key: str):
    """Load PDFs, split into chunks, and build FAISS vector index."""
    with st.spinner("Processing PDF documents and generating vector index..."):
        try:
            processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            documents = processor.load_directory(pdf_directory)

            if not documents:
                st.warning("No PDF documents found in the specified directory.")
                return False

            chunks = processor.split_documents(documents)
            
            vector_mgr = VectorStoreManager()
            vector_mgr.create_vector_store(chunks)
            
            rag = AdvancedRAGEngine(vector_manager=vector_mgr, api_key=api_key)
            
            st.session_state.vector_manager = vector_mgr
            st.session_state.rag_engine = rag
            st.session_state.indexed_files = list(set([doc.metadata.get("source_file", "PDF") for doc in documents]))
            
            return True
        except Exception as e:
            st.error(f"Error initializing vector index: {str(e)}")
            return False


def main():
    initialize_session()

    # Header Section
    st.markdown('<div class="main-header">Enterprise RAG Document Q&A System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Retrieval-Augmented Generation with Groq Llama-3.1, FAISS Vector Search, and Page-Level Citations</div>', unsafe_allow_html=True)

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Configuration & Settings")
        
        # Groq API Key Input
        env_api_key = os.getenv("GROQ_API_KEY", "")
        api_key = st.text_input(
            "Groq API Key", 
            value=env_api_key, 
            type="password", 
            help="Get your free API key at console.groq.com"
        )
        
        st.divider()
        st.subheader("📄 Document Ingestion")
        
        # File Upload
        uploaded_files = st.file_uploader("Upload PDF Documents", type=["pdf"], accept_multiple_files=True)
        
        pdf_dir = os.path.join(os.path.dirname(__file__), "data", "pdf")
        os.makedirs(pdf_dir, exist_ok=True)

        if uploaded_files:
            for uploaded_file in uploaded_files:
                target_path = os.path.join(pdf_dir, uploaded_file.name)
                with open(target_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            st.success(f"Saved {len(uploaded_files)} PDF(s) to index directory!")

        st.divider()
        st.subheader("🔍 Retrieval Hyperparameters")
        chunk_size = st.slider("Chunk Size (chars)", min_value=300, max_value=2000, value=800, step=100)
        chunk_overlap = st.slider("Chunk Overlap (chars)", min_value=0, max_value=400, value=150, step=25)
        top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=10, value=4)
        min_score = st.slider(
            "Minimum Dense Cosine Similarity",
            min_value=-1.0,
            max_value=1.0,
            value=DEFAULT_MIN_COSINE_SIMILARITY,
            step=0.05,
            help="Filters dense-search candidates only; BM25 keyword matches are also considered. Scores are not confidence probabilities.",
        )

        if st.button("🚀 Index / Rebuild Vector DB", use_container_width=True):
            if build_or_load_vector_store(pdf_dir, chunk_size, chunk_overlap, api_key):
                st.toast("Vector database successfully indexed!", icon="✅")

    # Auto-initialize vector store on first run if documents exist
    pdf_dir = os.path.join(os.path.dirname(__file__), "data", "pdf")
    if st.session_state.vector_manager is None and os.path.exists(pdf_dir):
        pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]
        if pdf_files:
            build_or_load_vector_store(pdf_dir, 800, 150, api_key)

    # Status Cards Display
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Indexed Documents", len(st.session_state.indexed_files))
    with col2:
        st.metric("Retrieval", "FAISS + BM25 + reranker" if st.session_state.vector_manager else "Not Loaded")
    with col3:
        st.metric("LLM Model", "Llama-3.1-8B (Groq)" if api_key else "Missing Key")
    with col4:
        st.metric("Retrieved Top-K", top_k)

    st.divider()

    # Indexed Files List
    if st.session_state.indexed_files:
        with st.expander("📚 View Currently Indexed Document Files"):
            for f in st.session_state.indexed_files:
                st.markdown(f"• `{f}`")

    # Chat Message History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citation_note"):
                st.caption(message["citation_note"])
            if "sources" in message and message["sources"]:
                with st.expander("📌 Source Citations & Document References"):
                    for src in message["sources"]:
                        st.text(
                            f"[Doc {src['index']}] {src['source_file']} (Page {src['page']}) "
                            f"— Reranker: {src['rerank_score']} | "
                            f"Dense cosine: {src['similarity_score'] if src['similarity_score'] is not None else 'BM25 only'}"
                        )
                        for quote in src.get("evidence_quotes", []) or [src["preview"]]:
                            st.code(quote)

    # User Query Input
    if prompt := st.chat_input("Ask a question about your indexed documents..."):
        if not st.session_state.rag_engine:
            st.error("Please click 'Index / Rebuild Vector DB' in the sidebar to initialize the RAG pipeline.")
            return

        # Display User message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate RAG response
        with st.chat_message("assistant"):
            with st.spinner("Retrieving document context and generating answer..."):
                response = st.session_state.rag_engine.query(
                    question=prompt, 
                    top_k=top_k, 
                    min_score=min_score,
                    summarize=False
                )
                
                answer_text = response["answer"]
                sources = response["sources"]
                
                st.markdown(answer_text)
                if response.get("status") == "unverified":
                    st.warning(response["citation_note"])
                elif response.get("citation_note"):
                    st.caption(response["citation_note"])
                
                if sources:
                    with st.expander("📌 Source Citations & Document References"):
                        for src in sources:
                            st.text(
                                f"[Doc {src['index']}] {src['source_file']} (Page {src['page']}) "
                                f"— Reranker: {src['rerank_score']} | "
                                f"Dense cosine: {src['similarity_score'] if src['similarity_score'] is not None else 'BM25 only'}"
                            )
                            for quote in src.get("evidence_quotes", []) or [src["preview"]]:
                                st.code(quote)

        # Save assistant message to session state
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text,
            "sources": sources,
            "citation_note": response.get("citation_note"),
            "status": response.get("status")
        })


if __name__ == "__main__":
    main()
