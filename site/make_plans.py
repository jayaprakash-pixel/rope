"""Make site/src/data/plans.json (the "Will it run?" table) from the real planner.

    python site/make_plans.py        (after engine/build.ps1; run it again whenever the planner changes)

The three processor-only laptops are simulated with fixed device numbers; the GPU laptop is this build machine,
probed live by the CUDA build (its numbers move a little from run to run). The GPU plan needs the model files in
models/ (GPU placement reads them); without them the GPU row comes out as a processor-only plan, so keep the old row.
"""
import json, os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPU = os.path.join(ROOT, "build", "rust-cpu", "release", "rope.exe")
CUDA = os.path.join(ROOT, "build", "rust-cuda", "release", "rope.exe")
PROFILES = [
    ("4gb", "4 GB laptop", "old Core i3, no graphics card", CPU, ["--no-gpu", "--ram-gib", "3.4", "--ram-free-gib", "2.5", "--gflops", "90", "--gflops-1t", "30"]),
    ("8gb", "8 GB laptop", "Core i5 / Ryzen 5, no graphics card", CPU, ["--no-gpu", "--ram-gib", "7.6", "--ram-free-gib", "3", "--gflops", "260", "--gflops-1t", "45"]),
    ("16gb", "16 GB laptop", "Core i7 / Ryzen 7, no graphics card", CPU, ["--no-gpu", "--ram-gib", "15.4", "--ram-free-gib", "8", "--gflops", "600", "--gflops-1t", "60"]),
    ("gpu", "8 GB + GTX 1650", "the laptop Rope is built on", CUDA, []),
]

out = []
for key, label, sub, exe, extra in PROFILES:
    r = subprocess.run([exe, "suggest", "--json", "--disk-mb", "0", "--models-dir", os.path.join(ROOT, "models"),
                        "--catalog", os.path.join(ROOT, "catalog", "models.json"), *extra], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    ms = []
    for m in j["models"]:
        if m["kind"] != "image": continue
        e = {"id": m["id"], "title": m["title"], "runs": bool(m.get("runs")), "tested": m.get("tested", True) is not False}
        if m.get("runs"):
            e.update(s=round(m["estimate_s"]), size=m["size"], steps=m["steps"], gpu=bool(m.get("on_gpu")), dl=round(m.get("download_gib", 0), 1))
        else:
            e["why"] = m.get("why", "")[:120]
        ms.append(e)
    out.append({"key": key, "label": label, "sub": sub, "ram": round(j["device"]["ram_gib"], 1), "gpu": j["device"]["gpu"], "models": ms})

# a self-check: the table must hold every profile, and each must run at least one model
assert len(out) == 4 and all(any(m["runs"] for m in p["models"]) for p in out), "planner output is incomplete"
old = {(p["key"], m["id"]): m.get("s") for p in json.load(open(os.path.join(ROOT, "site", "src", "data", "plans.json"))) for m in p["models"]}
for p in out:
    for m in p["models"]:
        if m.get("s") != old.get((p["key"], m["id"])): print(f'{p["key"]:5} {m["id"]:24} {old.get((p["key"], m["id"]))} -> {m.get("s")}')
json.dump(out, open(os.path.join(ROOT, "site", "src", "data", "plans.json"), "w"), indent=0)
print("wrote site/src/data/plans.json")
