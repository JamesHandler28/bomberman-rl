import subprocess
from concurrent.futures import ThreadPoolExecutor

jobs = [["python", "train_selfplay.py", str(s), "1000000", "0.3", "0.05", "250000", "nochase", "long"]
        for s in range(3)]


def run(j):
    p = subprocess.run(j, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("EVAL")]
    if lines:
        return "\n".join(lines)
    return " ".join(j[1:]) + " -> FAILED\n" + p.stderr[-500:]


with ThreadPoolExecutor(max_workers=3) as pool:
    for result in pool.map(run, jobs):
        print(result, flush=True)