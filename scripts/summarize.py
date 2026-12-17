"""Freeze a readable summary of existing runs; does not train or select models."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = ROOT/"reports"
    out.mkdir(exist_ok=True)
    runs = {}
    for directory in ["runs/poc", "runs/varc_larc"]:
        for p in sorted((ROOT/directory).rglob("*.json")):
            if p.name in {"predictions.json", "execution.json"}:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if p.name == "predictions.json":
                    runs[str(p.relative_to(ROOT))] = {"predictions": len(obj), "sha256": digest(p)}
                else:
                    runs[str(p.relative_to(ROOT))] = {"metrics": obj["metrics"], "sha256": digest(p)}
            else:
                runs[str(p.relative_to(ROOT))] = json.loads(p.read_text(encoding="utf-8"))
    (out/"results.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {"python": platform.python_version(), "platform": platform.platform(),
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                "packages": {n: importlib.metadata.version(n) for n in ["torch", "numpy", "transformers", "sentence-transformers", "pytest"]},
                "sources": {}, "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT/"arc_latent").glob("*.py"))},
                "artifacts": {str(p.relative_to(ROOT)): digest(p) for p in [ROOT/"runs/poc/visual.pt", ROOT/"runs/poc/embeddings.pt", ROOT/"runs/varc_larc/embeddings.pt", ROOT/"external/checkpoints/checkpoint_final.pt"]}}
    for name in ["VARC", "LARC"]:
        manifest["sources"][name] = subprocess.check_output(["git", "-C", str(ROOT/"external"/name), "rev-parse", "HEAD"], text=True).strip()
    (out/"environment.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = ["# 本轮实测结果", "", "探索性单seed=0；没有显著性检验。test是六条熟悉规则的新实例，OOD是未见颜色×规则组合。", "",
             "| 条件 / 指标 | test | OOD |", "|---|---:|---:|"]
    def row(label, test, ood):
        lines.append(f"| {label} | {100*test:.2f}% | {100*ood:.2f}% |")
    visual = read("runs/poc/stage_a_metrics.json")
    row("视觉执行 task exact", visual["metrics"]["test"]["task_exact"], visual["metrics"]["ood"]["task_exact"])
    for control in ["trained", "random_encoder", "gaussian", "mean", "shuffle_train"]:
        probe_path = f"runs/poc/bridges/probe_{control}.json"
        if (ROOT/probe_path).exists():
            m = read(probe_path)["metrics"]["operation"]
            row(f"{control} / operation probe", m["test"]["accuracy"], m["ood"]["accuracy"])
        retrieval_path = f"runs/poc/bridges/retrieval_{control}.json"
        if (ROOT/retrieval_path).exists():
            m = read(retrieval_path)["metrics"]
            row(f"{control} / visual→text R@1", m["test"]["visual_to_text"]["R@1"], m["ood"]["visual_to_text"]["R@1"])
    for directory, label in [("prefix", "trained"), ("prefix_random_encoder", "random_encoder"), ("prefix_mean", "constant")]:
        path = f"runs/poc/{directory}/execution.json"
        if (ROOT/path).exists():
            m = read(path)["metrics"]
            row(f"{label} / generated text execution exact", m["test"]["execution_task_exact"], m["ood"]["execution_task_exact"])
    lines.extend(["", "Operation probe把两种reflection合为一类，因此majority为33.33%；六条完整规则的均匀chance为16.67%。",
                  "", f"视觉模型参数：{visual['parameters']:,}；脚本实测运行时间：{visual['elapsed_seconds']:.2f}秒（不含安装/数据准备，非全流程耗时）。",
                  "", "## 官方 VARC token → LARC 人类描述", "", "注意：这些任务已被官方视觉训练见过；只是语言训练配对held out。", "",
                  "| 条件 | 训练V→T R@1 | 测试V→T R@1 | 测试T→V R@1 |", "|---|---:|---:|---:|"])
    for control in ["trained", "gaussian"]:
        m = read(f"runs/varc_larc/bridges/retrieval_{control}.json")["metrics"]
        lines.append(f"| {control} | {m['train']['visual_to_text']['R@1']*100:.2f}% | {m['test']['visual_to_text']['R@1']*100:.2f}% | {m['test']['text_to_visual']['R@1']*100:.2f}% |")
    lines.extend(["", "测试55个task、90条description；同task多描述为正例。均匀随机description的期望task-averaged Top-1为1/55≈1.82%。",
                  "", "真实LARC的prefix生成见 `runs/varc_larc/prefix/predictions.json`（本轮55条）。查看前两条均明显重复退化。该数据未接入通用text→ARC executor，没有自由文本正确率。",
                  "", "这些结果未支持稳定的跨颜色组合泛化；高训练检索分数不足以说明latent有可迁移的语言语义结构。"])
    (out/"RESULTS_ZH.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("Wrote reports/results.json, environment.json, RESULTS_ZH.md")


if __name__ == "__main__":
    main()
