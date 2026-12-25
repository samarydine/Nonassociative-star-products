"""Small helper: each check is printed with OK or FAIL, and a failure gives a nonzero exit code."""
import atexit
import os
import sys

_failed = []


def check(label, ok):
    print("  [%s] %s" % ("OK" if ok else "FAIL", label), flush=True)
    if not ok:
        _failed.append(label)


def _end():
    if _failed:
        print("%d check(s) failed" % len(_failed))
        sys.stdout.flush()
        os._exit(1)


atexit.register(_end)
