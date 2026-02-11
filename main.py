#!/usr/bin/env python3
"""CLI entrypoint for RAG-based QA Assistant."""

import argparse
import sys

from config import config, logger


def cmd_ingest(args):
    """Ingest documents into the vectorstore."""
    import os
    from src.ingestion import ingest_documents

    logger.info("Starting document ingestion...")
    vectorstore, chunks = ingest_documents(
        corpus_path=args.corpus_path,
        chunk_size=args.chunk_size,
    )

    print(f"\nIngestion complete: {len(chunks)} chunks stored in ChromaDB")
    print(f"Chunk size: {args.chunk_size}  |  Corpus: {args.corpus_path}\n")

    # Display chunk table
    print(f"{'#':<4} {'Chars':>6}  {'Source':<35} {'Preview'}")
    print("-" * 90)
    for i, chunk in enumerate(chunks):
        source = os.path.basename(chunk.metadata.get("source", "unknown"))
        preview = chunk.page_content.replace("\n", " ")[:60]
        print(f"{i+1:<4} {len(chunk.page_content):>6}  {source:<35} {preview}...")

    if args.show_chunks:
        print("\n" + "=" * 90)
        print("FULL CHUNK CONTENT")
        print("=" * 90)
        for i, chunk in enumerate(chunks):
            source = os.path.basename(chunk.metadata.get("source", "unknown"))
            print(f"\n--- Chunk {i+1} | {len(chunk.page_content)} chars | {source} ---")
            print(chunk.page_content)

    return vectorstore


def cmd_query(args):
    """Run a single query against the RAG pipeline."""
    from src.ingestion import ingest_documents
    from src.chain import create_rag_chain_with_sources
    from src.observability import get_observer, TracingRAGWrapper

    logger.info("Initializing RAG pipeline...")
    vectorstore, _chunks = ingest_documents()

    chain = create_rag_chain_with_sources(
        vectorstore,
        top_k=args.top_k,
        temperature=args.temperature,
    )

    observer = get_observer()
    traced_chain = TracingRAGWrapper(chain, observer, chain_returns_sources=True)

    print(f"\nQuestion: {args.question}")
    print("-" * 60)

    result = traced_chain.invoke(args.question)

    print(f"\nAnswer: {result['answer']}")
    print(f"\nTrace ID: {result['trace_id']}")
    print(f"Total time: {result['total_time_ms']:.0f}ms")
    print(f"Retrieval: {result['retrieval_time_ms']:.0f}ms | LLM: {result['llm_time_ms']:.0f}ms")


def cmd_experiment(args):
    """Run MLflow experiments."""
    from src.ingestion import ingest_documents
    from src.experiment import run_experiments

    logger.info("Initializing RAG pipeline...")
    vectorstore, _chunks = ingest_documents()

    logger.info(f"Running {args.num_runs} experiment(s)...")
    run_experiments(vectorstore, num_runs=args.num_runs)

    logger.info("Experiments complete!")


def cmd_interactive(args):
    """Run interactive Q&A session."""
    from src.ingestion import ingest_documents
    from src.chain import create_rag_chain_with_sources
    from src.observability import get_observer, TracingRAGWrapper

    logger.info("Initializing RAG pipeline...")
    vectorstore, _chunks = ingest_documents()

    chain = create_rag_chain_with_sources(
        vectorstore,
        top_k=args.top_k,
        temperature=args.temperature,
    )

    observer = get_observer()
    traced_chain = TracingRAGWrapper(chain, observer, chain_returns_sources=True)

    print("\n" + "=" * 60)
    print("RAG Legal QA Assistant")
    print("Type 'quit' or 'exit' to stop")
    print("=" * 60 + "\n")

    while True:
        try:
            question = input("\nPregunta: ").strip()

            if not question:
                continue

            if question.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            result = traced_chain.invoke(question)
            print(f"\nRespuesta: {result['answer']}")
            print(f"\n[Trace: {result['trace_id']} | {result['total_time_ms']:.0f}ms]")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


def main():
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="RAG-based QA Assistant for Argentine Legal Documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py ingest                      # Ingest documents
  python main.py query "¿Qué es el matrimonio?"  # Single query
  python main.py experiment                  # Run MLflow experiments
  python main.py interactive                 # Interactive Q&A mode
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into vectorstore")
    ingest_parser.add_argument(
        "--corpus-path",
        default=config.CORPUS_PATH,
        help="Path to corpus directory",
    )
    ingest_parser.add_argument(
        "--chunk-size",
        type=int,
        default=config.CHUNK_SIZE,
        help="Maximum chunk size in characters",
    )
    ingest_parser.add_argument(
        "--show-chunks",
        action="store_true",
        default=False,
        help="Print full content of every chunk",
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Run a single query")
    query_parser.add_argument("question", help="Question to ask")
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=config.DEFAULT_TOP_K,
        help="Number of documents to retrieve",
    )
    query_parser.add_argument(
        "--temperature",
        type=float,
        default=config.DEFAULT_TEMPERATURE,
        help="LLM temperature",
    )

    # Experiment command
    experiment_parser = subparsers.add_parser("experiment", help="Run MLflow experiments")
    experiment_parser.add_argument(
        "--num-runs",
        type=int,
        default=4,
        help="Number of experiment runs (max 4 grid search configurations)",
    )

    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Interactive Q&A mode")
    interactive_parser.add_argument(
        "--top-k",
        type=int,
        default=config.DEFAULT_TOP_K,
        help="Number of documents to retrieve",
    )
    interactive_parser.add_argument(
        "--temperature",
        type=float,
        default=config.DEFAULT_TEMPERATURE,
        help="LLM temperature",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Validate config
    try:
        config.validate_required()
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        logger.error("Please set the required environment variables. See .env.example")
        sys.exit(1)

    # Run command
    commands = {
        "ingest": cmd_ingest,
        "query": cmd_query,
        "experiment": cmd_experiment,
        "interactive": cmd_interactive,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
