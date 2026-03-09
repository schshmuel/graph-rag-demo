#!/usr/bin/env python3
"""Entry point: ingest corpus, build GraphRAG index, print stats."""
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graph_rag.ingest import ingest_corpus
from graph_rag.pipeline import GraphRAGPipeline


def main() -> None:
    root = Path(__file__).parent.parent

    print("Step 1: Ingesting corpus...")
    ingest_corpus(
        corpus_path=root / "data" / "corpus.json",
        input_dir=root / "input",
    )

    print("\nStep 2: Building knowledge graph index (this may take 5-10 minutes)...")
    pipeline = GraphRAGPipeline(root_dir=root)
    results = pipeline.build_index()

    errors = [r for r in results if r.error]
    if errors:
        print("\nIndexing completed with errors:")
        for r in errors:
            print(f"  Workflow '{r.workflow}': {r.error}")
        sys.exit(1)
    else:
        print(f"\nIndexing completed successfully ({len(results)} workflows).")

    print("\nStep 3: Knowledge graph statistics:")
    pipeline.print_stats()

    print("Done! Run queries with:")
    print("  from graph_rag.pipeline import GraphRAGPipeline")
    print("  pipeline = GraphRAGPipeline()")
    print('  answer = pipeline.search("How do I fix BSOD MEMORY_MANAGEMENT?")')
    print("  print(answer)")


if __name__ == "__main__":
    main()
