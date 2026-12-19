"""PersistentPythonREPL：持久、有状态的 Python 执行环境。

超长输入作为变量（默认名 CONTEXT）存放在 REPL 的命名空间里，而不是塞进提示词。
执行器跑在一个常驻子进程中：
  * 多次顺序执行代码片段时变量会保留；
  * 捕获 stdout / stderr；
  * 通过超时强制中断：超时后终止子进程，并用 pickle 保存的上一次成功快照恢复命名空间。

这是一个“超时保护”，不是安全沙箱：执行的是本项目规划器自己生成的代码。
"""
from __future__ import annotations

import contextlib
import io
import os
import pickle
import select
import struct
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field


@dataclass
class REPLResult:
    step: int
    code: str
    stdout: str = ""
    stderr: str = ""
    ok: bool = True
    error: str | None = None
    timed_out: bool = False
    state_restored: bool = False
    duration_ms: float = 0.0
    variables: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "code": self.code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "ok": self.ok,
            "error": self.error,
            "timed_out": self.timed_out,
            "state_restored": self.state_restored,
            "duration_ms": round(self.duration_ms, 3),
            "variables": list(self.variables),
        }


# ---------------------------------------------------------------- worker side
def _send(stream, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack(">Q", len(data)))
    stream.write(data)
    stream.flush()


def _recv(stream):
    header = stream.read(8)
    if len(header) < 8:
        return None
    (n,) = struct.unpack(">Q", header)
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return pickle.loads(buf)


def _worker_main() -> None:
    proto_out = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    ns: dict = {"__name__": "__rlm_repl__"}

    def snapshot():
        snap = {}
        for k, v in ns.items():
            if k.startswith("__") and k != "__builtins__":
                continue
            try:
                pickle.dumps(v)
                snap[k] = v
            except Exception:
                pass
        return pickle.dumps(snap)

    while True:
        msg = _recv(sys.stdin.buffer)
        if msg is None:
            return
        op = msg.get("op")
        if op == "shutdown":
            return
        if op == "restore":
            ns = pickle.loads(msg["snapshot"])
            _send(proto_out, {"ok": True})
            continue
        if op == "set":
            ns[msg["name"]] = msg["value"]
            _send(proto_out, {"ok": True, "snapshot": snapshot()})
            continue
        if op == "get":
            name = msg["name"]
            if name in ns:
                try:
                    val = pickle.loads(pickle.dumps(ns[name]))
                    _send(proto_out, {"ok": True, "found": True, "value": val})
                except Exception as e:  # not picklable -> return repr
                    _send(proto_out, {"ok": True, "found": True, "value": repr(ns[name]),
                                      "repr_only": True, "note": str(e)})
            else:
                _send(proto_out, {"ok": True, "found": False})
            continue
        if op == "exec":
            out, err = io.StringIO(), io.StringIO()
            ok, error = True, None
            t0 = time.perf_counter()
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    exec(compile(msg["code"], "<rlm-repl>", "exec"), ns, ns)
            except BaseException as e:  # noqa: BLE001 - report everything back
                ok = False
                tb = traceback.format_exception_only(type(e), e)
                error = "".join(tb).strip()
                err.write(traceback.format_exc())
            names = sorted(k for k in ns if not k.startswith("__"))
            _send(proto_out, {
                "ok": ok, "error": error, "stdout": out.getvalue(), "stderr": err.getvalue(),
                "duration_ms": (time.perf_counter() - t0) * 1000, "variables": names,
                "snapshot": snapshot() if ok else None,
            })
            continue
        _send(proto_out, {"ok": False, "error": f"unknown op {op!r}"})


# ---------------------------------------------------------------- parent side
class PersistentPythonREPL:
    """常驻子进程里的持久 Python 命名空间。"""

    def __init__(self, timeout: float = 10.0, context_var: str = "CONTEXT"):
        self.timeout = float(timeout)
        self.context_var = context_var
        self.step_count = 0
        self.history: list[REPLResult] = []
        self._proc: subprocess.Popen | None = None
        self._snapshot: bytes | None = None
        self._start()

    # -- process management
    def _start(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def _kill(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=5)
            except Exception:
                pass
            for s in (self._proc.stdin, self._proc.stdout):
                try:
                    s.close()
                except Exception:
                    pass
        self._proc = None

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                _send(self._proc.stdin, {"op": "shutdown"})
                self._proc.wait(timeout=2)
            except Exception:
                pass
        self._kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _call(self, msg: dict, timeout: float | None = None):
        timeout = self.timeout if timeout is None else timeout
        proc = self._proc
        _send(proc.stdin, msg)
        deadline = time.monotonic() + timeout
        fd = proc.stdout.fileno()
        buf = b""
        need = 8
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("REPL worker exited unexpectedly")
            buf += chunk
            if len(buf) >= 8:
                (n,) = struct.unpack(">Q", buf[:8])
                if len(buf) >= 8 + n:
                    return pickle.loads(buf[8:8 + n])

    # -- public API
    def set_variable(self, name: str, value) -> None:
        resp = self._call({"op": "set", "name": name, "value": value})
        self._snapshot = resp.get("snapshot")

    def load_context(self, text: str, name: str | None = None) -> None:
        """把超长文本放进 REPL 变量（默认 CONTEXT）。"""
        self.set_variable(name or self.context_var, text)

    def get_variable(self, name: str, default=None):
        resp = self._call({"op": "get", "name": name})
        return resp["value"] if resp.get("found") else default

    def has_variable(self, name: str) -> bool:
        return bool(self._call({"op": "get", "name": name}).get("found"))

    def execute(self, code: str, timeout: float | None = None) -> REPLResult:
        """执行一段代码，保留状态，返回 stdout/stderr 等。"""
        self.step_count += 1
        t0 = time.perf_counter()
        try:
            resp = self._call({"op": "exec", "code": code}, timeout)
        except TimeoutError:
            self._kill()
            self._start()
            restored = False
            if self._snapshot is not None:
                try:
                    self._call({"op": "restore", "snapshot": self._snapshot}, timeout=self.timeout)
                    restored = True
                except Exception:
                    restored = False
            res = REPLResult(step=self.step_count, code=code, ok=False, timed_out=True,
                             state_restored=restored,
                             error=f"TimeoutError: execution exceeded {timeout or self.timeout}s; "
                                   f"worker restarted, state restored={restored}",
                             duration_ms=(time.perf_counter() - t0) * 1000)
            self.history.append(res)
            return res
        if resp.get("snapshot") is not None:
            self._snapshot = resp["snapshot"]
        res = REPLResult(step=self.step_count, code=code, stdout=resp["stdout"], stderr=resp["stderr"],
                         ok=resp["ok"], error=resp["error"], duration_ms=resp["duration_ms"],
                         variables=resp["variables"])
        self.history.append(res)
        return res


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()
