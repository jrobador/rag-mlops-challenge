import json
import uuid
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from config import config, logger

_MAX_CONTEXT_LEN = 2000


class Observer(ABC):
    """Abstract base class for observability implementations."""

    @abstractmethod
    def trace(
        self,
        question: str,
        context: str,
        answer: str,
        retrieval_time: float,
        llm_time: float,
        metadata: Optional[Dict[str, Any]] = None,
        trace_start_time: Optional[datetime] = None,
        prompt_text: str = "",
    ) -> str:
        """Record a trace for a RAG query.

        Args:
            question: User's input question.
            context: Retrieved context.
            answer: LLM-generated answer.
            retrieval_time: Time spent on retrieval in seconds.
            llm_time: Time spent on LLM generation in seconds.
            metadata: Pipeline metadata (params, scores, chunk counts).
            trace_start_time: When the trace started (for accurate span timing).
            prompt_text: The fully formatted prompt sent to the LLM.

        Returns:
            Trace ID for correlation.
        """
        pass

    @abstractmethod
    def get_callback_handler(self) -> Optional[Any]:
        """Get a LangChain callback handler for automatic tracing.

        Returns:
            Callback handler instance or None if not available.
        """
        pass


def _truncate(text: str, max_len: int = _MAX_CONTEXT_LEN) -> str:
    """Truncate text with ellipsis indicator if it exceeds max_len."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + f"... [{len(text) - max_len} chars truncated]"


class LangfuseObserver(Observer):
    """Langfuse-based observability implementation (v3 SDK)."""

    def __init__(self):
        """Initialize Langfuse observer with credentials from env vars."""
        from langfuse import get_client
        from langfuse.langchain import CallbackHandler

        # Langfuse v3 reads credentials from env vars:
        # LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
        self.langfuse = get_client()
        self._callback_handler = CallbackHandler()
        logger.info("Langfuse observer initialized")

    def trace(
        self,
        question: str,
        context: str,
        answer: str,
        retrieval_time: float,
        llm_time: float,
        metadata: Optional[Dict[str, Any]] = None,
        trace_start_time: Optional[datetime] = None,
        prompt_text: str = "",
    ) -> str:
        """Record a trace in Langfuse with full pipeline metadata."""
        metadata = metadata or {}

        # Langfuse v3: context manager creates trace + root span
        with self.langfuse.start_as_current_observation(
            as_type="span",
            name="rag-query",
            input={"question": question},
            metadata=metadata,
        ) as root:
            trace_id = root.trace_id

            # Retrieval span
            with self.langfuse.start_as_current_observation(
                as_type="span",
                name="retrieval",
                input=question,
                metadata={
                    "duration_ms": round(retrieval_time * 1000, 1),
                    "relevance_scores": metadata.get("relevance_scores", []),
                    "chunks_retrieved": metadata.get("chunks_retrieved"),
                    "chunks_after_filter": metadata.get("chunks_after_filter"),
                },
            ) as retrieval_span:
                retrieval_span.update(output=_truncate(context))

            # LLM generation span
            with self.langfuse.start_as_current_observation(
                as_type="span",
                name="llm_generation",
                input=_truncate(prompt_text) if prompt_text else "N/A",
                metadata={
                    "duration_ms": round(llm_time * 1000, 1),
                    "model": metadata.get("model"),
                    "temperature": metadata.get("temperature"),
                },
            ) as llm_span:
                llm_span.update(output=answer)

            root.update(output={"answer": answer})

        self.langfuse.flush()
        return trace_id

    def get_callback_handler(self) -> Any:
        """Get Langfuse callback handler for LangChain."""
        return self._callback_handler


class StubObserver(Observer):
    """Stub observer that logs traces to file when Langfuse is unavailable."""

    def __init__(self, output_file: str = None):
        """Initialize stub observer.

        Args:
            output_file: Path to output JSONL file. Defaults to config value.
        """
        self.output_file = output_file or config.TRACES_FILE
        logger.info(f"Stub observer initialized (traces -> {self.output_file})")

    def trace(
        self,
        question: str,
        context: str,
        answer: str,
        retrieval_time: float,
        llm_time: float,
        metadata: Optional[Dict[str, Any]] = None,
        trace_start_time: Optional[datetime] = None,
        prompt_text: str = "",
    ) -> str:
        """Record a trace to JSONL file with full pipeline metadata."""
        trace_id = str(uuid.uuid4())
        total_duration = retrieval_time + llm_time
        trace_start = trace_start_time or datetime.now(timezone.utc)
        metadata = metadata or {}

        retrieval_start = trace_start
        retrieval_end = retrieval_start + timedelta(seconds=retrieval_time)
        llm_start = retrieval_end
        llm_end = llm_start + timedelta(seconds=llm_time)

        trace_data = {
            "trace_id": trace_id,
            "timestamp": trace_start.isoformat(),
            "input": {"question": question},
            "output": {"answer": answer},
            "total_duration_ms": round(total_duration * 1000, 1),
            "spans": [
                {
                    "name": "retrieval",
                    "input": question,
                    "output": _truncate(context),
                    "start_time": retrieval_start.isoformat(),
                    "end_time": retrieval_end.isoformat(),
                    "duration_ms": round(retrieval_time * 1000, 1),
                    "relevance_scores": metadata.get("relevance_scores", []),
                    "chunks_retrieved": metadata.get("chunks_retrieved"),
                    "chunks_after_filter": metadata.get("chunks_after_filter"),
                },
                {
                    "name": "llm_generation",
                    "input": _truncate(prompt_text) if prompt_text else "N/A",
                    "output": answer,
                    "start_time": llm_start.isoformat(),
                    "end_time": llm_end.isoformat(),
                    "duration_ms": round(llm_time * 1000, 1),
                },
            ],
            "metadata": {
                "model": metadata.get("model"),
                "temperature": metadata.get("temperature"),
                "top_k": metadata.get("top_k"),
                "relevance_threshold": metadata.get("relevance_threshold"),
                "chunks_retrieved": metadata.get("chunks_retrieved"),
                "chunks_after_filter": metadata.get("chunks_after_filter"),
                "relevance_scores": metadata.get("relevance_scores", []),
            },
        }

        # Log readable summary to console
        scores_str = ", ".join(f"{s:.3f}" for s in metadata.get("relevance_scores", []))
        logger.info(
            "TRACE %s | %s | %.0fms (retrieval: %.0fms, llm: %.0fms) | "
            "chunks: %s/%s | scores: [%s]",
            trace_id[:8],
            question[:60],
            total_duration * 1000,
            retrieval_time * 1000,
            llm_time * 1000,
            metadata.get("chunks_after_filter", "?"),
            metadata.get("chunks_retrieved", "?"),
            scores_str,
        )

        # Append to file
        with open(self.output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace_data, ensure_ascii=False) + "\n")

        return trace_id

    def get_callback_handler(self) -> Optional[Any]:
        """Stub has no callback handler."""
        return None


class TracingRAGWrapper:
    """Wrapper that adds observability tracing to RAG chain invocations.

    Works with chains created via create_rag_chain_with_sources to capture
    real context, measured timing, relevance scores, and pipeline parameters.
    """

    def __init__(self, chain, observer: Observer, chain_returns_sources: bool = False):
        """Initialize wrapper with chain and observer.

        Args:
            chain: LCEL RAG chain to wrap.
            observer: Observer instance for tracing.
            chain_returns_sources: If True, chain returns dict with full
                result data. If False, chain returns string answer only.
        """
        self.chain = chain
        self.observer = observer
        self.chain_returns_sources = chain_returns_sources

    def invoke(self, question: str, **kwargs) -> Dict[str, Any]:
        """Invoke the RAG chain with tracing.

        Args:
            question: User question.
            **kwargs: Additional arguments passed to chain.

        Returns:
            Dict with 'answer', 'trace_id', and timing information.
        """
        # Add callback handler if available
        callback_handler = self.observer.get_callback_handler()
        if callback_handler:
            config_arg = kwargs.get("config", {})
            callbacks = config_arg.get("callbacks", [])
            callbacks.append(callback_handler)
            kwargs["config"] = {**config_arg, "callbacks": callbacks}

        # Capture start time for accurate span timing
        trace_start_time = datetime.now(timezone.utc)
        start_time = time.time()
        result = self.chain.invoke(question, **kwargs)
        total_time = time.time() - start_time

        # Default timing estimation ratios
        RETRIEVAL_TIME_RATIO = 0.3
        LLM_TIME_RATIO = 0.7

        if self.chain_returns_sources and isinstance(result, dict):
            answer = result["answer"]
            context = result.get("context", "")
            retrieval_time = result.get("retrieval_time", total_time * RETRIEVAL_TIME_RATIO)
            llm_time = result.get("llm_time", total_time * LLM_TIME_RATIO)
            prompt_text = result.get("prompt_text", "")

            # Build rich metadata from chain result (real params, not config defaults)
            params = result.get("pipeline_params", {})
            metadata = {
                "model": params.get("model", config.LLM_MODEL),
                "temperature": params.get("temperature", config.DEFAULT_TEMPERATURE),
                "top_k": params.get("top_k", config.DEFAULT_TOP_K),
                "relevance_threshold": params.get("relevance_threshold", config.RELEVANCE_SCORE_THRESHOLD),
                "relevance_scores": [
                    round(s, 4) for s in result.get("relevance_scores", [])
                ],
                "chunks_retrieved": result.get("chunks_retrieved"),
                "chunks_after_filter": result.get("chunks_after_filter"),
            }
        else:
            answer = result
            context = ""
            retrieval_time = total_time * RETRIEVAL_TIME_RATIO
            llm_time = total_time * LLM_TIME_RATIO
            prompt_text = ""
            metadata = {"model": config.LLM_MODEL}

        trace_id = self.observer.trace(
            question=question,
            context=context,
            answer=answer,
            retrieval_time=retrieval_time,
            llm_time=llm_time,
            metadata=metadata,
            trace_start_time=trace_start_time,
            prompt_text=prompt_text,
        )

        ret = {
            "answer": answer,
            "trace_id": trace_id,
            "total_time_ms": total_time * 1000,
            "retrieval_time_ms": retrieval_time * 1000,
            "llm_time_ms": llm_time * 1000,
        }

        # Pass through context data for downstream evaluation (e.g., RAGAS)
        if self.chain_returns_sources and isinstance(result, dict):
            ret["context"] = result.get("context", "")
            ret["source_documents"] = result.get("source_documents", [])
            ret["relevance_scores"] = result.get("relevance_scores", [])
            ret["input_tokens"] = result.get("input_tokens", 0)
            ret["output_tokens"] = result.get("output_tokens", 0)
            ret["total_tokens"] = result.get("total_tokens", 0)

        return ret


def get_observer() -> Observer:
    """Get the appropriate observer based on available credentials.

    Returns:
        LangfuseObserver if credentials are available, StubObserver otherwise.
    """
    if config.has_langfuse_credentials():
        try:
            return LangfuseObserver()
        except Exception as e:
            logger.warning(f"Failed to initialize Langfuse: {e}")
            logger.info("Falling back to stub observer")
            return StubObserver()
    else:
        logger.info("Langfuse credentials not found, using stub observer")
        return StubObserver()
