import json
import subprocess
import threading
import time

import pytest

from .. import run_comparison
from ..run_comparison import DETAILED_THREADS, run_all, tasks

METHODS = ["detailed", "fast"]


@pytest.mark.parametrize("jobs", [1, 3, 4])
def test_run_all_stays_within_jobs(tmp_path, monkeypatch, jobs):
    # Each run is replaced by a short sleep that records the cores in use; a detailed run takes as many cores as it has threads
    lock = threading.Lock()
    in_use = 0
    peak = 0
    threads_seen = set()

    def fake_run(command, **_kwargs):
        nonlocal in_use, peak
        method = command[command.index("--method") + 1]
        threads = int(command[command.index("--threads") + 1])
        cores = threads if method == "detailed" else 1
        if method == "detailed":
            threads_seen.add(threads)
        with lock:
            in_use += cores
            peak = max(peak, in_use)
        time.sleep(0.002)
        with lock:
            in_use -= cores
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(run_comparison.subprocess, "run", fake_run)
    monkeypatch.setattr(run_comparison, "write_inputs", lambda _out: None)

    # A deadlock would hang the test, so it runs in a thread with a deadline
    worker = threading.Thread(target=run_all, args=(tmp_path, jobs, 60.0, METHODS), daemon=True)
    worker.start()
    worker.join(timeout=60.0)
    assert not worker.is_alive(), "run_all did not finish"

    assert peak <= jobs
    assert threads_seen == {min(jobs, DETAILED_THREADS)}
    with open(tmp_path / "index.json") as file:
        status = json.load(file)["status"]
    expected = {"/".join(task) for task in tasks(METHODS)}
    assert {key for key, value in status.items() if value["state"] == "done"} == expected


def test_run_all_rejects_no_jobs(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        run_all(tmp_path, 0, 60.0, METHODS)
