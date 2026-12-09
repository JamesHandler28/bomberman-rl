import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

group = sys.argv[1]
jobs = []
for s in range(3):
    if group == "ablate":
        jobs.append(["python", "ablate.py", "nomask", "chase", str(s), "200000"])
        jobs.append(["python", "ablate.py", "cnn", "chase", str(s), "200000"])
    elif group == "size11":
        jobs.append(["python", "ablate.py", "base", "danger", str(s), "400000",
                     "--shaping", "0.05", "--size", "11"])


def run(j):
    p = subprocess.run(j, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("EVAL")]
    if lines:
        return "\n".join(lines)
    return " ".join(j[1:]) + " -> FAILED\n" + p.stderr[-500:]


with ThreadPoolExecutor(max_workers=3) as pool:
    for result in pool.map(run, jobs):
        print(result, flush=True)