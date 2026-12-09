import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

MODE = sys.argv[1] if len(sys.argv) > 1 else "bots"
SIZE = sys.argv[2] if len(sys.argv) > 2 else "11"


def run(seed):
    p = subprocess.Popen(["python", "train_live.py", str(seed), MODE, SIZE],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if line.startswith(("EVAL", "STOP")):
            print(line.strip(), flush=True)
    p.wait()
    if p.returncode != 0:
        print(f"seed {seed} FAILED:\n" + "".join(lines[-15:]), flush=True)


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(run, range(3)))