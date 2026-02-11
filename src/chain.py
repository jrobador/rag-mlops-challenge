import time
from dataclasses import dataclass
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda, Runnable
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI

from config import config, logger


PROMPT_TEMPLATE = """Eres un asistente legal especializado en el Código Civil argentino.
Responde basándote ÚNICAMENTE en el contexto proporcionado.
Si la información no está en el contexto, di "No tengo información suficiente para responder esa pregunta."

Contexto:
{context}

Pregunta: {question}

Respuesta:"""

DEFAULT_LLM_MAX_RETRIES = 3


def format_docs(docs: List[Document]) -> str:
    """Format retrieved documents into a single context string.

    Args:
        docs: List of retrieved documents.

    Returns:
        Formatted string with document contents separated by double newlines.
    """
    return "\n\n".join(doc.page_content for doc in docs)


@dataclass
class RAGComponents:
    retriever: VectorStoreRetriever
    prompt: ChatPromptTemplate
    llm: ChatOpenAI

def _create_rag_components(
    vectorstore: Chroma,
    top_k: Optional[int] = None,
    temperature: Optional[float] = None,
    model_name: Optional[str] = None,
) -> RAGComponents:
    """Create shared RAG components (retriever, prompt, LLM).

    Args:
        vectorstore: ChromaDB vectorstore for retrieval.
        top_k: Number of documents to retrieve. Defaults to config value.
        temperature: LLM temperature. Defaults to config value.
        model_name: LLM model name. Defaults to config value.

    Returns:
        RAGComponents dataclass with retriever, prompt, and llm.
    """
    config.validate_required()

    top_k = top_k if top_k is not None else config.DEFAULT_TOP_K
    temperature = temperature if temperature is not None else config.DEFAULT_TEMPERATURE
    model_name = model_name or config.LLM_MODEL

    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    llm_kwargs = dict(model=model_name, temperature=temperature, max_retries=DEFAULT_LLM_MAX_RETRIES)
    if config.SEED is not None:
        llm_kwargs["seed"] = config.SEED
    llm = ChatOpenAI(**llm_kwargs)

    return RAGComponents(retriever=retriever, prompt=prompt, llm=llm)


def create_rag_chain(
    vectorstore: Chroma,
    top_k: Optional[int] = None,
    temperature: Optional[float] = None,
    model_name: Optional[str] = None,
) -> Runnable:
    """Create an LCEL RAG chain for question answering.

    Args:
        vectorstore: ChromaDB vectorstore for retrieval.
        top_k: Number of documents to retrieve. Defaults to config value.
        temperature: LLM temperature. Defaults to config value.
        model_name: LLM model name. Defaults to config value.

    Returns:
        LCEL chain that takes a question string and returns an answer string.
    """
    components = _create_rag_components(vectorstore, top_k, temperature, model_name)

    rag_chain = (
        RunnableParallel(
            context=components.retriever | format_docs,
            question=RunnablePassthrough(),
        )
        | components.prompt
        | components.llm
        | StrOutputParser()
    )

    return rag_chain


def create_rag_chain_with_sources(
    vectorstore: Chroma,
    top_k: Optional[int] = None,
    temperature: Optional[float] = None,
    model_name: Optional[str] = None,
    relevance_threshold: Optional[float] = None,
) -> Runnable:
    """Create an LCEL RAG chain that also returns source documents.

    Args:
        vectorstore: ChromaDB vectorstore for retrieval.
        top_k: Number of documents to retrieve. Defaults to config value.
        temperature: LLM temperature. Defaults to config value.
        model_name: LLM model name. Defaults to config value.
        relevance_threshold: Minimum relevance score (0-1) for retrieved chunks.
            Chunks below this threshold are filtered out. Defaults to config value.

    Returns:
        LCEL chain that returns dict with 'answer', 'context', 'source_documents', and timing.
    """
    # Resolve effective values before passing to components
    effective_top_k = top_k if top_k is not None else config.DEFAULT_TOP_K
    effective_temperature = temperature if temperature is not None else config.DEFAULT_TEMPERATURE
    effective_model = model_name or config.LLM_MODEL
    threshold = relevance_threshold if relevance_threshold is not None else config.RELEVANCE_SCORE_THRESHOLD

    components = _create_rag_components(vectorstore, effective_top_k, effective_temperature, effective_model)

    pipeline_params = {
        "top_k": effective_top_k,
        "temperature": effective_temperature,
        "model": effective_model,
        "relevance_threshold": threshold,
    }

    NO_INFO_ANSWER = "No tengo información suficiente para responder esa pregunta."

    # Chain that preserves source documents and timing
    def retrieve_and_format(question: str):
        start = time.time()
        results = vectorstore.similarity_search_with_relevance_scores(
            question, k=effective_top_k
        )
        all_scores = [score for _, score in results]

        # Filter by relevance threshold
        filtered = [(doc, score) for doc, score in results if score >= threshold]
        if not filtered:
            logger.warning(
                "All %d retrieved chunks scored below relevance threshold %.2f — "
                "returning no-info answer (scores: %s)",
                len(results),
                threshold,
                [f"{s:.3f}" for s in all_scores],
            )
        docs = [doc for doc, _ in filtered]
        filtered_scores = [score for _, score in filtered]
        retrieval_time = time.time() - start
        return {
            "context": format_docs(docs),
            "question": question,
            "source_documents": docs,
            "retrieval_time": retrieval_time,
            "relevance_scores": filtered_scores,
            "chunks_retrieved": len(results),
            "chunks_after_filter": len(filtered),
            "pipeline_params": pipeline_params,
        }

    def generate_answer(inputs: dict):
        if not inputs["context"]:
            return {
                "answer": NO_INFO_ANSWER,
                "context": inputs["context"],
                "source_documents": inputs["source_documents"],
                "retrieval_time": inputs["retrieval_time"],
                "llm_time": 0.0,
                "relevance_scores": inputs["relevance_scores"],
                "chunks_retrieved": inputs["chunks_retrieved"],
                "chunks_after_filter": inputs["chunks_after_filter"],
                "prompt_text": "",
                "pipeline_params": inputs["pipeline_params"],
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }

        start = time.time()
        prompt_value = components.prompt.invoke({
            "context": inputs["context"],
            "question": inputs["question"],
        })
        response = components.llm.invoke(prompt_value)
        llm_time = time.time() - start

        # Extract token usage from LLM response metadata
        token_usage = getattr(response, "response_metadata", {}).get("token_usage", {})

        return {
            "answer": response.content,
            "context": inputs["context"],
            "source_documents": inputs["source_documents"],
            "retrieval_time": inputs["retrieval_time"],
            "llm_time": llm_time,
            "relevance_scores": inputs["relevance_scores"],
            "chunks_retrieved": inputs["chunks_retrieved"],
            "chunks_after_filter": inputs["chunks_after_filter"],
            "prompt_text": prompt_value.to_string(),
            "pipeline_params": inputs["pipeline_params"],
            "input_tokens": token_usage.get("prompt_tokens", 0),
            "output_tokens": token_usage.get("completion_tokens", 0),
            "total_tokens": token_usage.get("total_tokens", 0),
        }

    # Compose chain
    rag_chain_with_sources = RunnableLambda(retrieve_and_format) | RunnableLambda(generate_answer)

    return rag_chain_with_sources