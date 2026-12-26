"""Runs one command for the performance suite and writes down what it used.

A process of its own because Linux starts a child's peak memory at that of the
process that forked it, and the suite holds whole graphs. This one holds
nothing, so it imports only the standard library and is run as a script, with
`python -I -S performance_launcher.py USAGE_FILE COMMAND...`.
"""

import json
import os
import subprocess
import sys
import time


def main(usage_file: str, command: list[str]) -> int:
    started = time.perf_counter()
    process = subprocess.Popen(command)
    # Not `process.wait`: only `wait4` says what this one child used.
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    # ru_maxrss is in bytes on macOS and in kibibytes on Linux.
    unit = 1024 * 1024 if sys.platform == "darwin" else 1024
    sample = {
        "cpu_s": usage.ru_utime + usage.ru_stime,
        "wall_s": time.perf_counter() - started,
        "rss_mib": usage.ru_maxrss / unit,
    }
    with open(usage_file, "w", encoding="utf-8") as out:
        json.dump(sample, out)
    # A signal as the shell reports it: an exit status cannot be negative.
    return process.returncode if process.returncode >= 0 else 128 - process.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
