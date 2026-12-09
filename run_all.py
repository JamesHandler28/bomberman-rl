import subprocess
from concurrent.futures import ThreadPoolExecutor

jobs = []
for seed in range(3):
    jobs.append(["python", "train.py", "danger", str(seed), "200000", "0.3"])          # sparse
    jobs.append(["python", "train.py", "danger", str(seed), "200000", "0.3", "0.05"])  # shaped


def run(j):
    p = subprocess.run(j, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("EVAL")]
    if lines:
        return " ".join(j[2:]) + " -> " + lines[-1]
    return " ".join(j[2:]) + " -> FAILED\n" + p.stderr[-500:]


with ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(run, jobs):
        print(result, flush=True)