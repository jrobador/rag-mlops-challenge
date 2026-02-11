import json
import statistics
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import mlflow
from langchain_chroma import Chroma
from scipy.stats import t as t_dist

from config import config, logger
from src.chain import create_rag_chain_with_sources, PROMPT_TEMPLATE
from src.ingestion import get_vectorstore_count
from src.observability import get_observer, TracingRAGWrapper


DEFAULT_EVALUATION_FILE = "data/evaluation.json"


def load_evaluation_data(
    evaluation_file: Optional[str] = None,
) -> Tuple[List[str], List[List[str]], List[str]]:
    """Load test questions, expected indicators, and reference answers from JSON file.

    Args:
        evaluation_file: Path to evaluation JSON file. Defaults to data/evaluation.json.

    Returns:
        Tuple of (questions, expected_indicators, references).
    """
    if evaluation_file is None:
        possible_paths = [
            Path(DEFAULT_EVALUATION_FILE),
            Path(__file__).parent.parent / DEFAULT_EVALUATION_FILE,
        ]
        for path in possible_paths:
            if path.exists():
                evaluation_file = str(path)
                break

    if evaluation_file is None or not Path(evaluation_file).exists():
        logger.warning("Evaluation file not found, using fallback test data")
        return _get_fallback_evaluation_data()

    try:
        with open(evaluation_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        questions = []
        indicators = []
        references = []
        for item in data.get("test_questions", []):
            questions.append(item["question"])
            indicators.append(item.get("expected_indicators", []))
            references.append(item.get("reference", ""))

        logger.info(f"Loaded {len(questions)} test questions from {evaluation_file}")
        return questions, indicators, references

    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"Error loading evaluation file: {e}, using fallback")
        return _get_fallback_evaluation_data()


def _get_fallback_evaluation_data() -> Tuple[List[str], List[List[str]], List[str]]:
    """Return fallback test data if evaluation file is not available."""
    questions = [
        "¿Cuáles son los impedimentos para contraer matrimonio?",
        "¿Qué edad mínima se requiere para casarse?",
        "¿Puede casarse alguien que ya está casado?",
        "¿Dónde se celebra el matrimonio?",
        "¿Qué es el matrimonio según el Código Civil?",
    ]
    indicators = [
        ["impedimentos", "parentesco", "edad", "matrimonio anterior"],
        ["dieciocho", "18", "16", "dispensa"],
        ["impedimento", "subsista", "anterior", "vínculo"],
        ["oficial público", "Registro", "domicilio"],
        ["unión", "dos personas", "efectos jurídicos"],
    ]
    references = [""] * len(questions)
    return questions, indicators, references


# Lazy-loaded evaluation data (avoid I/O at import time)
_TEST_QUESTIONS = None
_EXPECTED_INDICATORS = None
_REFERENCES = None


def _get_default_evaluation_data():
    """Lazy-load default evaluation data on first access."""
    global _TEST_QUESTIONS, _EXPECTED_INDICATORS, _REFERENCES
    if _TEST_QUESTIONS is None:
        _TEST_QUESTIONS, _EXPECTED_INDICATORS, _REFERENCES = load_evaluation_data()
    return _TEST_QUESTIONS, _EXPECTED_INDICATORS, _REFERENCES


def evaluate_answer(answer: str, expected_indicators: List[str]) -> float:
    """Simple quality evaluation based on expected content indicators.

    Args:
        answer: The generated answer.
        expected_indicators: List of terms that should appear in a good answer.

    Returns:
        Score between 0 and 1 based on indicator presence.
    """
    answer_lower = answer.lower()
    matches = sum(1 for indicator in expected_indicators if indicator.lower() in answer_lower)
    return matches / len(expected_indicators) if expected_indicators else 0.0


def evaluate_with_ragas(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    references: List[str],
) -> Dict[str, float]:
    """Evaluate answers using RAGAS metrics (LLM-as-judge).

    Uses Faithfulness and AnswerRelevancy (reference-free) always.
    Adds ContextRecall and FactualCorrectness if reference answers are available.

    Args:
        questions: User questions.
        answers: Generated answers.
        contexts: List of retrieved context strings per question.
        references: Reference answers (empty strings if not available).

    Returns:
        Dict with metric names as keys and average scores as values.
    """
    import asyncio
    import nest_asyncio
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy
    from ragas.llms import llm_factory
    from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings
    from openai import AsyncOpenAI

    # Allow nested event loops (needed when running inside Jupyter)
    nest_asyncio.apply()

    # Configure RAGAS evaluator LLM and embeddings (native RAGAS API)
    # AsyncOpenAI is required because collections metrics use async internally
    async_client = AsyncOpenAI()
    evaluator_llm = llm_factory(config.LLM_MODEL, client=async_client)
    evaluator_embeddings = RagasOpenAIEmbeddings(
        client=async_client, model=config.EMBEDDING_MODEL
    )

    def _run_metric(metric, inputs):
        """Run metric.abatch_score via asyncio.run, works in both sync and Jupyter contexts."""
        return asyncio.run(metric.abatch_score(inputs))

    # Build input dicts for each metric
    n = len(questions)
    scores = {}

    # Faithfulness: user_input, response, retrieved_contexts
    logger.info("  RAGAS: scoring faithfulness...")
    faith_inputs = [
        {"user_input": questions[i], "response": answers[i], "retrieved_contexts": contexts[i] or [""]}
        for i in range(n)
    ]
    faith_metric = Faithfulness(llm=evaluator_llm)
    faith_results = _run_metric(faith_metric, faith_inputs)
    scores["faithfulness"] = statistics.mean(r.value for r in faith_results)

    # AnswerRelevancy: user_input, response
    logger.info("  RAGAS: scoring answer_relevancy...")
    relev_inputs = [
        {"user_input": questions[i], "response": answers[i]}
        for i in range(n)
    ]
    relev_metric = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    relev_results = _run_metric(relev_metric, relev_inputs)
    scores["answer_relevancy"] = statistics.mean(r.value for r in relev_results)

    # Reference-dependent metrics
    has_references = any(ref for ref in references)
    if has_references:
        from ragas.metrics.collections import ContextRecall, FactualCorrectness

        # ContextRecall: user_input, retrieved_contexts, reference
        logger.info("  RAGAS: scoring context_recall...")
        recall_inputs = [
            {"user_input": questions[i], "retrieved_contexts": contexts[i] or [""], "reference": references[i]}
            for i in range(n) if references[i]
        ]
        if recall_inputs:
            recall_metric = ContextRecall(llm=evaluator_llm)
            recall_results = _run_metric(recall_metric, recall_inputs)
            scores["context_recall"] = statistics.mean(r.value for r in recall_results)

        # FactualCorrectness: response, reference
        logger.info("  RAGAS: scoring factual_correctness...")
        fact_inputs = [
            {"response": answers[i], "reference": references[i]}
            for i in range(n) if references[i]
        ]
        if fact_inputs:
            fact_metric = FactualCorrectness(llm=evaluator_llm)
            fact_results = _run_metric(fact_metric, fact_inputs)
            scores["factual_correctness"] = statistics.mean(r.value for r in fact_results)

    return scores


def _compute_stats(scores: List[float]) -> Dict[str, float]:
    """Compute mean, stdev, and 95% CI for a list of scores.

    Args:
        scores: List of numeric scores.

    Returns:
        Dict with mean, stdev, ci_lower, ci_upper, min, max.
    """
    n = len(scores)
    mean = statistics.mean(scores)

    if n >= 2:
        stdev = statistics.stdev(scores)
        se = stdev / (n ** 0.5)
        t_crit = t_dist.ppf(0.975, df=n - 1)
        ci_lower = mean - t_crit * se
        ci_upper = mean + t_crit * se
    else:
        stdev = 0.0
        ci_lower = mean
        ci_upper = mean

    return {
        "mean": mean,
        "stdev": stdev,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "min": min(scores),
        "max": max(scores),
    }


def run_single_experiment(
    vectorstore: Chroma,
    top_k: int,
    temperature: float,
    run_name: str,
    questions: Optional[List[str]] = None,
    expected_indicators: Optional[List[List[str]]] = None,
    references: Optional[List[str]] = None,
    evaluation_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a single experiment with given parameters.

    Args:
        vectorstore: ChromaDB vectorstore for retrieval.
        top_k: Number of documents to retrieve.
        temperature: LLM temperature.
        run_name: Name for the MLflow run.
        questions: Test questions. Defaults to loaded evaluation data.
        expected_indicators: Expected indicators per question.
        references: Reference answers for RAGAS evaluation.
        evaluation_file: Path to custom evaluation JSON file.

    Returns:
        Dict with experiment results including RAGAS scores and statistics.
    """
    # Load evaluation data
    if evaluation_file:
        loaded_q, loaded_i, loaded_r = load_evaluation_data(evaluation_file)
        questions = questions or loaded_q
        expected_indicators = expected_indicators or loaded_i
        references = references or loaded_r
    else:
        default_q, default_i, default_r = _get_default_evaluation_data()
        questions = questions or default_q
        expected_indicators = expected_indicators or default_i
        references = references or default_r

    # Create chain with sources for real context/timing capture
    chain = create_rag_chain_with_sources(vectorstore, top_k=top_k, temperature=temperature)

    # Get observer for tracing
    observer = get_observer()
    traced_chain = TracingRAGWrapper(chain, observer, chain_returns_sources=True)

    results = []
    total_latency = 0.0
    quality_scores = []

    # Accumulators for RAGAS and token tracking
    all_questions_for_ragas = []
    all_answers_for_ragas = []
    all_contexts_for_ragas = []
    all_references_for_ragas = []
    token_counts = {"input": [], "output": [], "total": []}

    with mlflow.start_run(run_name=run_name):
        # Log parameters
        mlflow.log_params({
            "model_name": config.LLM_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "top_k": top_k,
            "temperature": temperature,
            "seed": config.SEED if config.SEED is not None else "none",
            "relevance_threshold": config.RELEVANCE_SCORE_THRESHOLD,
            "chunk_method": "article_separator",
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "corpus_size": get_vectorstore_count(vectorstore),
            "prompt_version": "v1",
        })

        # Log prompt template as artifact for reproducibility
        mlflow.log_text(PROMPT_TEMPLATE, "prompt_template.txt")

        # Evaluate each question
        for i, question in enumerate(questions):
            logger.info(f"[{i+1}/{len(questions)}] Evaluating: {question[:50]}...")

            try:
                start_time = time.time()
                result = traced_chain.invoke(question)
                latency = time.time() - start_time

                answer = result["answer"]
                trace_id = result["trace_id"]

                # Calculate indicator-based quality score
                indicators = expected_indicators[i] if i < len(expected_indicators) else []
                quality_score = evaluate_answer(answer, indicators)
                quality_scores.append(quality_score)

                total_latency += latency

                # Collect data for RAGAS evaluation
                source_docs = result.get("source_documents", [])
                context_list = (
                    [doc.page_content for doc in source_docs]
                    if source_docs
                    else [result.get("context", "")]
                )
                all_questions_for_ragas.append(question)
                all_answers_for_ragas.append(answer)
                all_contexts_for_ragas.append(context_list)
                ref = references[i] if i < len(references) else ""
                all_references_for_ragas.append(ref)

                # Token tracking
                token_counts["input"].append(result.get("input_tokens", 0))
                token_counts["output"].append(result.get("output_tokens", 0))
                token_counts["total"].append(result.get("total_tokens", 0))

                results.append({
                    "question": question,
                    "answer": answer,
                    "trace_id": trace_id,
                    "latency_ms": latency * 1000,
                    "quality_score": quality_score,
                    "input_tokens": result.get("input_tokens", 0),
                    "output_tokens": result.get("output_tokens", 0),
                })

                logger.debug(f"   Answer: {answer[:100]}...")
                logger.info(f"   Quality: {quality_score:.2f}, Latency: {latency*1000:.0f}ms")

            except Exception as e:
                logger.error(f"   Error evaluating question {i+1}: {e}")
                quality_scores.append(0.0)
                results.append({
                    "question": question,
                    "answer": f"ERROR: {e}",
                    "trace_id": "",
                    "latency_ms": 0.0,
                    "quality_score": 0.0,
                })

        # Compute aggregate statistics
        avg_latency_ms = (total_latency / len(questions)) * 1000
        quality_stats = _compute_stats(quality_scores)

        latency_values = [r["latency_ms"] for r in results if r["latency_ms"] > 0]
        latency_stats = _compute_stats(latency_values) if len(latency_values) >= 2 else {}

        # Build metrics dict
        metrics_to_log = {
            "avg_latency_ms": avg_latency_ms,
            "indicator_quality_score": quality_stats["mean"],
            "quality_stdev": quality_stats["stdev"],
            "quality_ci_lower": quality_stats["ci_lower"],
            "quality_ci_upper": quality_stats["ci_upper"],
            "quality_min": quality_stats["min"],
            "quality_max": quality_stats["max"],
            "questions_evaluated": len(questions),
            "total_latency_ms": total_latency * 1000,
        }

        # Latency stats
        if latency_stats:
            metrics_to_log["latency_stdev_ms"] = latency_stats["stdev"]
            metrics_to_log["latency_p50_ms"] = statistics.median(latency_values)

        # Token metrics
        if any(token_counts["total"]):
            metrics_to_log["avg_input_tokens"] = statistics.mean(token_counts["input"])
            metrics_to_log["avg_output_tokens"] = statistics.mean(token_counts["output"])
            metrics_to_log["avg_total_tokens"] = statistics.mean(token_counts["total"])
            metrics_to_log["total_tokens"] = sum(token_counts["total"])

        # RAGAS evaluation
        ragas_scores = {}
        try:
            logger.info("Running RAGAS evaluation (LLM-as-judge)...")
            ragas_scores = evaluate_with_ragas(
                all_questions_for_ragas,
                all_answers_for_ragas,
                all_contexts_for_ragas,
                all_references_for_ragas,
            )
            logger.info(f"RAGAS scores: {ragas_scores}")

            for metric_name, score in ragas_scores.items():
                metrics_to_log[f"ragas_{metric_name}"] = score

        except Exception as e:
            logger.warning(f"RAGAS evaluation failed: {e}")
            logger.info("Continuing with indicator-based scores only")

        mlflow.log_metrics(metrics_to_log)

        # Log individual question results as artifact
        results_json = json.dumps(results, indent=2, ensure_ascii=False)
        mlflow.log_text(results_json, "evaluation_results.json")

        logger.info(
            f"Run '{run_name}' complete: "
            f"Indicator={quality_stats['mean']:.2f} (±{quality_stats['stdev']:.3f}), "
            f"Latency={avg_latency_ms:.0f}ms"
        )

    return {
        "run_name": run_name,
        "top_k": top_k,
        "temperature": temperature,
        "avg_latency_ms": avg_latency_ms,
        "indicator_score": quality_stats["mean"],
        "quality_stdev": quality_stats["stdev"],
        "quality_ci": (quality_stats["ci_lower"], quality_stats["ci_upper"]),
        "ragas_scores": ragas_scores,
        "token_stats": {
            "avg_input": statistics.mean(token_counts["input"]) if any(token_counts["input"]) else 0,
            "avg_output": statistics.mean(token_counts["output"]) if any(token_counts["output"]) else 0,
            "total": sum(token_counts["total"]),
        },
        "results": results,
    }


def run_experiments(
    vectorstore: Chroma,
    num_runs: int = 4,
    experiment_name: Optional[str] = None,
    evaluation_file: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Run grid search experiments with different configurations.

    Runs a grid of top_k x temperature combinations and compares results
    with indicator scores, RAGAS metrics, and statistical confidence intervals.

    Args:
        vectorstore: ChromaDB vectorstore for retrieval.
        num_runs: Number of experiment runs. Default is 4 (full grid).
        experiment_name: MLflow experiment name. Defaults to config value.
        evaluation_file: Path to custom evaluation JSON file.

    Returns:
        List of experiment results.
    """
    experiment_name = experiment_name or config.MLFLOW_EXPERIMENT_NAME

    # Configure MLflow
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)

    logger.info(f"Starting MLflow Experiments: {experiment_name}")
    logger.info(f"Tracking URI: {config.MLFLOW_TRACKING_URI}")

    # Grid search: vary one parameter at a time
    configurations = [
        {"top_k": 3, "temperature": 0.0, "run_name": "k3_t0"},
        {"top_k": 3, "temperature": 0.3, "run_name": "k3_t03"},
        {"top_k": 5, "temperature": 0.0, "run_name": "k5_t0"},
        {"top_k": 5, "temperature": 0.3, "run_name": "k5_t03"},
    ][:num_runs]

    all_results = []

    for i, config_params in enumerate(configurations):
        logger.info(
            f"Experiment Run {i+1}/{len(configurations)}: "
            f"top_k={config_params['top_k']}, temperature={config_params['temperature']}"
        )

        result = run_single_experiment(
            vectorstore=vectorstore,
            top_k=config_params["top_k"],
            temperature=config_params["temperature"],
            run_name=config_params["run_name"],
            evaluation_file=evaluation_file,
        )
        all_results.append(result)

    # Print comparison table
    _print_comparison_table(all_results)

    return all_results


def _print_comparison_table(all_results: List[Dict[str, Any]]) -> None:
    """Print a formatted comparison table of experiment results."""
    print("\n" + "=" * 110)
    print("EXPERIMENT COMPARISON")
    print("=" * 110)
    header = (
        f"{'Run':<12} {'top_k':>5} {'temp':>5} "
        f"{'Indicator':>10} {'Stdev':>7} {'95% CI':>16} "
        f"{'Faithful':>9} {'Relevant':>9} "
        f"{'Tokens':>7} {'Latency':>10}"
    )
    print(header)
    print("-" * 110)
    for r in all_results:
        ci = r.get("quality_ci", (0, 0))
        ragas = r.get("ragas_scores", {})
        tokens = r.get("token_stats", {})
        faith = ragas.get("faithfulness", 0)
        relev = ragas.get("answer_relevancy", 0)
        total_tok = tokens.get("total", 0)

        print(
            f"{r['run_name']:<12} {r['top_k']:>5} {r['temperature']:>5.1f} "
            f"{r['indicator_score']:>10.2f} {r.get('quality_stdev', 0):>7.3f} "
            f"[{ci[0]:>5.2f}, {ci[1]:>5.2f}]  "
            f"{faith:>9.3f} {relev:>9.3f} "
            f"{total_tok:>7} {r['avg_latency_ms']:>8.0f}ms"
        )
    print("-" * 110)
    print(f"\nView full results:  mlflow ui --backend-store-uri {config.MLFLOW_TRACKING_URI}")
    print(f"Then open:          http://localhost:5000\n")


if __name__ == "__main__":
    from src.ingestion import ingest_documents

    # Run experiments
    vectorstore, _chunks = ingest_documents()
    results = run_experiments(vectorstore, num_runs=4)
