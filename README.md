# RAG-NavAgent

Offline MVP for a change-aware retrieval-augmented semantic navigation agent.

The first runnable version focuses on the decision loop:

1. Load a semantic map, occupancy map, task, and memory store.
2. Generate or read candidate paths.
3. Build path-centric summaries.
4. Retrieve semantic and trajectory memories.
5. Retrieve a task-relevant scene subgraph.
6. Select one constrained candidate path.
7. Verify the selected path before returning it.

## Quick Start

```powershell
python main.py
```

Run the change-aware sample:

```powershell
python main.py --task data/tasks/mug_change_task.json
```

Return full JSON:

```powershell
python main.py --json
```

Run tests:

```powershell
python -m unittest discover -s tests -p "test*.py" -v
```

## Current Scope

- Week 1 MVP: semantic map input, candidate paths, path summaries, memory retrieval, constrained decision output, safety verifier.
- Week 2 core additions: scene graph construction, task-relevant subgraph retrieval, retrieval-augmented path scoring.
- No robot control, RGB-D input, SLAM, external vector database, or online LLM dependency yet.

The default decision backend is deterministic and local so the project runs without network access. The `LLMDecisionAgent` interface is intentionally isolated so a real LLM backend can be added later without changing planner, memory, graph, or verifier modules.
