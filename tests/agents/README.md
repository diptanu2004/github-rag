# Evaluation Agents

This directory contains instructions for IDE-level LLM agents to generate benchmarks and grade RAG responses.

1. First, use an IDE LLM Agent with `question_generator.md` to scan the repository and build `benchmark.json`.
2. Run the `run_benchmark.py` pipeline to execute questions against the backend, generating `results.json`.
3. Use an IDE LLM Agent with `response_grader.md` to evaluate `results.json` and generate `report.json`.
