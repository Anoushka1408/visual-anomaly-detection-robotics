"""Export completed local measurements to W&B offline; never sync or upload."""
import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.artifacts import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/tracking/_work"))
    parser.add_argument("--receipt", type=Path, default=Path("results/tracking/export.json"))
    args = parser.parse_args()
    # Explicit allowlist excludes raw datasets, images, checkpoints and credentials.
    folders = ["temporal_robustness", "mvtec_reference/bottle",
               "mvtec_reference/cable", "mvtec_reference/carpet",
               "scenario_transfer", "scenario_transfer_clip", "scenario_comparison"]
    sources = []
    for folder in folders:
        directory = args.results / folder
        status = directory / "run.json"
        if status.exists() and json.loads(status.read_text())["status"] == "complete":
            sources.extend(p for p in [status, directory / "identity.json",
                                       directory / "comparison.csv"] if p.is_file())
    runtime = args.results / "runtime/summary.json"
    if runtime.is_file():
        sources.append(runtime)
    if not sources:
        raise SystemExit("No completed measurements to export")
    import wandb
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = [{"path": p.relative_to(args.results).as_posix(), "sha256": sha256(p)}
                 for p in sources]
    with wandb.init(project="visual-anomaly-detection", job_type="local-results-export",
                    mode="offline", dir=str(args.output.resolve()),
                    config={"sources": inventory, "scope": "Completed measurements; exploratory limitations remain."},
                    settings=wandb.Settings(disable_git=True, disable_code=True,
                                            x_disable_stats=True)) as run:
        artifact = wandb.Artifact("completed-measurements", type="evaluation")
        for path in sources:
            relative = path.relative_to(args.results).as_posix()
            artifact.add_file(str(path), name=relative)
            if path.suffix == ".csv":
                table = pd.read_csv(path)
                run.log({relative: wandb.Table(dataframe=table)})
        run.log_artifact(artifact)
        write_json(args.receipt,
                   {"mode": "offline", "run_id": run.id, "sources": inventory,
                    "uploaded": False})
    print(f"Offline tracking saved under {args.output}; no upload performed.")


if __name__ == "__main__":
    main()
