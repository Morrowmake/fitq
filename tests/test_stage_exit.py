# SPDX-License-Identifier: Apache-2.0
"""run_stage_main: a failed stage exits even with a stuck worker thread; success keeps the normal exit."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRE = """
import threading, time, sys
from concurrent.futures import ThreadPoolExecutor
from fitq.convert.runtime.stage_exit import run_stage_main
stop = threading.Event()
"""


def _run(body: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    code = PRE + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def test_exception_with_stuck_pool_worker_exits():
    # a pool worker blocked forever while the main thread raises
    r = _run("""
        def main():
            pool = ThreadPoolExecutor(1, thread_name_prefix="hout-bwd")
            pool.submit(stop.wait)          # never set: the worker would block interpreter exit
            raise RuntimeError("CUDA out of memory (simulated)")
        run_stage_main(main)
    """)
    assert r.returncode == 1
    assert "CUDA out of memory (simulated)" in r.stderr
    assert "hout-bwd" in r.stderr


def test_nonzero_return_and_exit_message_with_stuck_thread():
    r = _run("""
        def main():
            threading.Thread(target=stop.wait, name="saver").start()
            return 2
        run_stage_main(main)
    """)
    assert r.returncode == 2
    r = _run("""
        def main():
            threading.Thread(target=stop.wait, name="saver").start()
            sys.exit("bad flag")
        run_stage_main(main)
    """)
    assert r.returncode == 1 and "bad flag" in r.stderr


def test_success_waits_for_workers():
    # success keeps the normal exit: queued work (e.g. checkpoint saves) still finishes
    r = _run("""
        def main():
            pool = ThreadPoolExecutor(1)
            pool.submit(lambda: (time.sleep(0.5), print("saved", flush=True)))
            return 0
        run_stage_main(main)
    """)
    assert r.returncode == 0 and "saved" in r.stdout


def test_budget_pause_exit_3_is_a_normal_exit():
    # exit 3 = paused at a time budget (resumable): queued saves must still finish
    r = _run("""
        def main():
            pool = ThreadPoolExecutor(1)
            pool.submit(lambda: (time.sleep(0.5), print("saved", flush=True)))
            return 3
        run_stage_main(main)
    """)
    assert r.returncode == 3 and "saved" in r.stdout


def test_hard_exit_runs_atexit_cleanups(tmp_path):
    # driver.py / subprocess_orch.py remove their /dev/shm dirs in atexit handlers: a failed stage must still run them
    flag = tmp_path / "cleaned"
    r = _run(f"""
        import atexit, pathlib
        atexit.register(lambda: pathlib.Path({str(flag)!r}).write_text("ok"))
        def main():
            pool = ThreadPoolExecutor(1, thread_name_prefix="stuck")
            pool.submit(stop.wait)
            raise RuntimeError("boom")
        run_stage_main(main)
    """)
    assert r.returncode == 1
    assert flag.read_text() == "ok"


def test_stuck_atexit_handler_does_not_keep_the_process(tmp_path):
    r = _run("""
        import atexit
        import fitq.convert.runtime.stage_exit as se
        se.ATEXIT_TIMEOUT_S = 1.0
        atexit.register(stop.wait)          # a cleanup that never returns
        def main():
            return 2
        run_stage_main(main)
    """, timeout=30.0)
    assert r.returncode == 2
    assert "atexit cleanup still running" in r.stderr
