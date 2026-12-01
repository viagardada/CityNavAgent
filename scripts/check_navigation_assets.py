"""Check the downloaded official single-episode assets without calling an API."""
import argparse
import json
from pathlib import Path
import pickle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", type=int, default=3)
    parser.add_argument("--split", default="val_seen")
    parser.add_argument("--episode-id")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    annotation = root / f"data/gt_by_env/{args.scene_id}/{args.split}_landmk.json"
    action_graph = root / f"data/mem_graphs/{args.scene_id}.pkl"
    binary = root / f"ENVs/env_{args.scene_id}/LinuxNoEditor/AirVLN/Binaries/Linux/AirVLN-Linux-Shipping"
    episode_id = args.episode_id
    if not episode_id:
        plan = json.loads((root / "output/data-setup/env3-download-plan.json").read_text())
        if plan["scene"] != args.scene_id or plan["split"] != args.split:
            parser.error("Specify --episode-id for a different scene/split")
        episode_id = plan["episode_id"]
    episode_graph = root / f"data/mem_graphs_pruned/{args.scene_id}/{args.split}/{episode_id}.pkl"
    required = [annotation, action_graph, binary, episode_graph]
    missing = [str(p.relative_to(root)) for p in required if not p.is_file()]
    report = {"passed": False, "scene_id": args.scene_id, "split": args.split,
              "episode_id": episode_id, "missing": missing}
    if not missing:
        try:
            episodes = json.loads(annotation.read_text())["episodes"]
            episode = next(e for e in episodes if e["episode_id"] == episode_id)
            for key in ("start_position", "start_rotation", "reference_path", "goals", "instruction"):
                if not episode.get(key):
                    raise ValueError(f"Missing episode field: {key}")
            if not episode["instruction"].get("landmarks"):
                raise ValueError("Episode has no landmarks")
            # These files came from the reviewed official Drive directory.
            with episode_graph.open("rb") as stream:
                graph = pickle.load(stream)
            for key in ("pos", "images", "json_graph"):
                if key not in graph:
                    raise ValueError(f"Missing memory graph field: {key}")
            with action_graph.open("rb") as stream:
                actions = pickle.load(stream)
            if not hasattr(actions, "number_of_nodes") or actions.number_of_nodes() == 0:
                raise ValueError("Action memory must contain a nonempty NetworkX graph")
            report.update(passed=True, total_annotated_episodes=len(episodes),
                          prepared_episode_graphs=len(list(episode_graph.parent.glob("*.pkl"))),
                          memory_positions=len(graph["pos"]), memory_images=len(graph["images"]),
                          action_graph_nodes=actions.number_of_nodes(), action_graph_edges=actions.number_of_edges(),
                          reference_path_points=len(episode["reference_path"]),
                          landmark_count=len(episode["instruction"]["landmarks"]))
        except Exception as error:
            report["error"] = f"{type(error).__name__}: {error}"
    destination = root / "output/data-setup/navigation-assets-check.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
