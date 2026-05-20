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

Use Qwen/DashScope API for the decision agent:

```powershell
$env:DASHSCOPE_API_KEY="sk-..."
python -B main.py --backend qwen --qwen-model qwen-plus
```

Parse local photos with Qwen-VL into structured JSON:

```powershell
$env:DASHSCOPE_API_KEY="sk-..."
python -B parse_photos.py --input data/photos --output-dir data/photo_descriptions --model qwen-vl-plus
```

Each image produces one JSON file such as:

```text
data/photo_descriptions/实验室.description.json
```

Build no-geometry candidate semantic maps from photo descriptions:

```powershell
python -B build_observation_map.py --input data/photo_descriptions --output-dir data/observation_maps
```

This creates soft semantic graph files such as:

```text
data/observation_maps/实验室.candidate_map.json
```

Run a no-geometry visual semantic navigation demo:

```powershell
python -B demo_visual_nav.py --list-targets
python -B demo_visual_nav.py --goal door
python -B demo_visual_nav.py --goal desk
python -B demo_visual_nav.py --goal mug
```

The demo also prints a coarse visual action suggestion, such as `turn_left 25 deg`
and `move_forward short`. These actions are based only on image regions and are
not verified robot control.
If the target is not directly observed, the demo can use a small hand-written
semantic prior table, for example `mug -> desk/table/counter`, and reports that
there was no direct visual match.

The default Qwen base URL is the Beijing OpenAI-compatible endpoint:

```text
https://dashscope.aliyuncs.com/compatible-mode/v1
```

For another region, set `QWEN_BASE_URL` or pass `--qwen-base-url`, for example:

```powershell
$env:QWEN_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
python -B main.py --backend qwen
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
