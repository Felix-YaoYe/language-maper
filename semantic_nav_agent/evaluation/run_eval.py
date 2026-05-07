from __future__ import annotations

from semantic_nav_agent.main import run_task


def main() -> None:
    for task in ["data/tasks/mug_task.json", "data/tasks/mug_change_task.json"]:
        result = run_task(task)
        print(task, result["decision"]["selected_path"], result["verification"]["message"])


if __name__ == "__main__":
    main()
