"""Simple Streamlit UI for RAG Legal QA Assistant."""

import streamlit as st
from src.ingestion import ingest_documents
from src.chain import create_rag_chain_with_sources
from config import config, reload_config

# Re-read .env on every Streamlit rerun so changes take effect without restart
reload_config()

st.set_page_config(page_title="Wedding QA", page_icon="⚖️")


@st.cache_resource
def load_pipeline():
    """Load and cache the vectorstore and chunks."""
    return ingest_documents()


st.title("Wedding QA Assistant")
st.caption("Consultas sobre el Código Civil Argentino - Matrimonio")

# Load pipeline
with st.spinner("Cargando documentos..."):
    vectorstore, _chunks = load_pipeline()

# Sidebar config
with st.sidebar:
    st.header("Configuración")
    top_k = st.slider("Documentos a recuperar (top_k)", 1, 10, config.DEFAULT_TOP_K)
    temperature = st.slider("Temperatura", 0.0, 1.0, config.DEFAULT_TEMPERATURE, 0.1)
    relevance_threshold = st.slider(
        "Umbral de relevancia", 0.0, 1.0, config.RELEVANCE_SCORE_THRESHOLD, 0.05,
        help="Chunks con score debajo de este umbral se descartan. Subir filtra más; bajar permite más contexto.",
    )
    st.divider()
    st.caption(f"Modelo: {config.LLM_MODEL}")
    st.caption(f"Embeddings: {config.EMBEDDING_MODEL}")

# Create chain
chain = create_rag_chain_with_sources(
    vectorstore, top_k=top_k, temperature=temperature, relevance_threshold=relevance_threshold,
)

# Chat interface
question = st.text_input("💬 Tu pregunta:", placeholder="¿Cuáles son los impedimentos para casarse?")

if question:
    with st.spinner("Buscando en documentos legales..."):
        result = chain.invoke(question)

    st.markdown("### Respuesta")
    st.write(result["answer"])

    with st.expander("📄 Contexto recuperado"):
        st.text(result["context"][:1500] + "..." if len(result["context"]) > 1500 else result["context"])

    with st.expander("⏱️ Métricas"):
        col1, col2 = st.columns(2)
        col1.metric("Retrieval", f"{result['retrieval_time']*1000:.0f}ms")
        col2.metric("LLM", f"{result['llm_time']*1000:.0f}ms")
