"""Execute the recorded five-seed experiment plan, or print it without running."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def plan(a):
    cfg = json.loads((ROOT / "configs/paper.json").read_text())
    common = []
    for key, value in cfg["train_args"].items():
        if isinstance(value, bool):
            if value:
                common += ["--" + key]
        else:
            common += ["--" + key, str(value)]
    if a.cpu:
        common[common.index("--device") + 1] = "cpu"
        common.remove("--amp")
    seeds = a.seeds or cfg["seeds"]
    runs = a.runs.resolve()
    def model_commands(manifest, model, seed, train_prefix, eval_prefix, external=False):
        run = runs / f"{train_prefix}_{model}_seed{seed}"
        train = [str(ROOT / "train.py"), "--manifest", str(manifest), "--model", model,
                 "--seed", str(seed), "--out", str(run), *common]
        test = [str(ROOT / "evaluate.py"), "--manifest", str(manifest),
                "--checkpoint", str(run / "best.pt"), "--split", "test",
                "--out", str(runs / f"{eval_prefix}_{model}_seed{seed}"), "--batch-size", "4", "--workers", "0"]
        if a.cpu:
            test += ["--device", "cpu"]
        if a.phase in ("train", "all"):
            yield train
        if a.phase in ("evaluate", "all"):
            yield test
            if external and a.catas:
                prefix = "eval_catas_ablation" if train_prefix == "ablation" else "eval_catas"
                cmd = [str(ROOT / "evaluate.py"), "--manifest", str(a.catas.resolve()),
                       "--source-manifest", str(manifest), "--checkpoint", str(run / "best.pt"),
                       "--split", "external", "--out", str(runs / f"{prefix}_{model}_seed{seed}"),
                       "--batch-size", "4", "--workers", "0"]
                if a.cpu:
                    cmd += ["--device", "cpu"]
                yield cmd
    for seed in seeds:
        for experiment in a.experiment:
            if experiment in ("main", "ablation"):
                models = cfg["main_models"] if experiment == "main" else cfg["ablation_models"]
                for model in models:
                    yield from model_commands(a.manifest.resolve(), model, seed, experiment, f"eval_{experiment}", True)
            else:
                for domain in cfg["loso_domains"]:
                    mf = a.loso_dir.resolve() / f"holdout_{domain}.csv"
                    for model in cfg["main_models"]:
                        yield from model_commands(mf, model, seed, f"loso_{domain}", f"eval_loso_{domain}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/public_lpfs_pilot.csv"))
    p.add_argument("--catas", type=Path, help="Optional audited external manifest")
    p.add_argument("--loso-dir", type=Path, default=Path("data/loso"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--experiment", nargs="+", choices=["main","ablation","loso"], default=["main","ablation","loso"])
    p.add_argument("--seeds", nargs="+", type=int, choices=range(42,47))
    p.add_argument("--phase", choices=["train","evaluate","all"], default="train")
    p.add_argument("--cpu", action="store_true", help="Explicit CPU execution (slow; non-original device)")
    p.add_argument("--execute", action="store_true", help="Without this flag, print plan only")
    a = p.parse_args()
    commands = list(plan(a))
    if a.execute:
        # Fail before expensive training if a required manifest is missing.
        for cmd in commands:
            for option in ("--manifest", "--source-manifest"):
                if option in cmd and not Path(cmd[cmd.index(option)+1]).is_file():
                    p.error(f"Missing {option}: {cmd[cmd.index(option)+1]}")
    for cmd in commands:
        print(subprocess.list2cmdline([sys.executable, *cmd]), flush=True)
        if a.execute:
            subprocess.run([sys.executable, *cmd], check=True, cwd=ROOT)
    print(f"{'Executed' if a.execute else 'Planned'} {len(commands)} commands.")

if __name__ == "__main__":
    main()
