"""Run all the programs one after the other. The output is also written in results/output.txt."""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
programs = ["make_tables.py", "make_figures.py", "least_squares.py"]
programs += sorted(os.path.relpath(p, HERE) for p in glob.glob(os.path.join(HERE, "checks", "check_*.py")))
failed = []
with open(os.path.join(HERE, "results", "output.txt"), "w") as log:
    for name in programs:
        run = subprocess.run([sys.executable, os.path.join(HERE, name)], capture_output=True, text=True)
        text = "== %s\n%s%s" % (name, run.stdout, run.stderr if run.returncode else "")
        print(text, flush=True)
        log.write(text + "\n")
        if run.returncode:
            failed.append(name)
    end = "Failed: " + ", ".join(failed) if failed else "All programs ended without error."
    print(end)
    log.write(end + "\n")
sys.exit(bool(failed))
