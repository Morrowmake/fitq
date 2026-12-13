# SPDX-License-Identifier: Apache-2.0
"""Make a failed pipeline stage exit, even when a worker thread is stuck.

`fitq quantize` runs each stage (`python -m fitq.convert.hout`, `fitq.convert.driver`, ...) as a subprocess and
waits for it to exit. A stage that failed used to be able to stay alive: Python's normal exit joins every
non-daemon thread (ThreadPoolExecutor workers included, after their queued work), and a worker blocked on the GPU
or on work the dead main thread would have supplied never returns, causing `fitq quantize` to hang indefinitely
after a stage OOM or crash.

`run_stage_main(main)` keeps the success path unchanged (normal interpreter exit, so pools flush their saves).
Exit 3 (paused at a time budget, resumable) is a clean stop and also exits normally. On any other failure
(exception, SystemExit with another non-zero code, or such a return) it prints the traceback and the threads still
alive, runs the atexit handlers (the /dev/shm cleanups of driver.py and subprocess_orch.py among them) in a helper
thread for at most ATEXIT_TIMEOUT_S, flushes stdout/stderr and leaves with os._exit, which does not wait for threads.
"""
from __future__ import annotations

import atexit
import os
import sys
import threading
import traceback

ATEXIT_TIMEOUT_S = 30.0


def _exit_code(code) -> int:
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)   # sys.exit("message") semantics
    return 1


def _run_atexit_bounded(timeout_s: float) -> None:
    """Run the registered atexit handlers (os._exit skips them) without letting a stuck one keep the process."""
    t = threading.Thread(target=atexit._run_exitfuncs, name="fitq-atexit", daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        print(f"[fitq] atexit cleanup still running after {timeout_s:.0f}s; exiting without it", file=sys.stderr)


def _hard_exit(rc: int) -> None:
    alive = [t.name for t in threading.enumerate() if t is not threading.main_thread() and t.is_alive() and not t.daemon]
    if alive:
        print(f"[fitq] stage failed (exit {rc}); not waiting for {len(alive)} worker thread(s): {', '.join(alive[:8])}",
              file=sys.stderr)
    _run_atexit_bounded(ATEXIT_TIMEOUT_S)
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:
            pass
    os._exit(rc)


def run_stage_main(main) -> None:
    """Run a stage's main(); exit normally on success, hard on failure (see the module docstring)."""
    try:
        rc = _exit_code(main())
    except SystemExit as e:
        rc = _exit_code(e.code)
    except BaseException:
        traceback.print_exc()
        rc = 1
    if rc not in (0, 3):
        _hard_exit(rc)
    sys.exit(rc)   # 0 done, 3 paused at a budget (resumable): a normal exit, so pending saves finish
