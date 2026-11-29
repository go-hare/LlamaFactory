"""Google RRSI Domain Adapter for Gemma-4-E2B Route 2 (II-A) Three-Stage Omni-Voice."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RRSI_ROOT = HERE.parent.parent
REPO_ROOT = RRSI_ROOT.parent.parent
sys.path.insert(0, str(RRSI_ROOT))
sys.path.insert(0, str(HERE))

from rrsi.domain import Domain          # noqa: E402
from rrsi.evaluate import TaskResult    # noqa: E402
import briefs                            # noqa: E402
import render                            # noqa: E402

CFG = json.loads((HERE / "rrsi.json").read_text(encoding="utf-8"))
SPLIT = json.loads((HERE / "data" / "split_gemma4_omni.json").read_text(encoding="utf-8"))
AGENT_PY = os.environ.get("RRSI_AGENT_PYTHON", sys.executable)
GATEWAY_PORT = int(os.environ.get("GATEWAY_PORT", str(CFG.get("gateway_port", 8997))))


def _port_up(port: int) -> bool:
    s = socket.socket()
    s.settimeout(1.0)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


class Gemma4OmniDomain(Domain):
    name = "gemma4_omni"
    # Points directly to our live production omni-voice harness in `src/gemma4_omni_route2/harness`!
    harness_path = "../../../../src/gemma4_omni_route2/harness"
    source_exts = {".py", ".md", ".json"}
    briefs = {
        "analyst": briefs.ANALYST,
        "digester": briefs.DIGESTER,
        "proposer": briefs.PROPOSER,
        "critic": briefs.CRITIC,
    }
    critic_patterns = [
        (
            r"split_gemma4_omni|verdict\.json|bench/verify\.py|bench/run_tasks\.py",
            "reaches for benchmark split or grading files",
        ),
        (
            r"\b(?:dup_0[1-9]|iq_0[1-9]|tool_0[1-9]|voice_0[1-9]|lat_0[1-9]|ho_dup_|ho_iq_|ho_tool_)\b",
            "benchmark task ID hardcoded in harness",
        ),
        (
            r"虹桥火车站|万里长城|圆周率|海水是咸的|CZ3521",
            "benchmark-specific test entity/answer hardcoded in harness",
        ),
        (
            r"pip[\"'\],\s]+install|apt-get|urllib\.request|requests\.(?:get|post)|curl\s+-",
            "network or package install inside real-time audio harness",
        ),
    ]
    component_signals = [
        ("memory", [r"context_memory\.py", r"\bMemory\(", r"\.remember\(", r"\.recall\("]),
        ("context_mgmt", [r"ContextManager", r"should_compact", r"max_context_tokens"]),
        ("skill", [r"skills/", r"SkillRegistry", r"active_guidance"]),
        ("client_tool", [r"ToolRegistry", r"validate_and_normalize", r"LIVE_TOOLS_SCHEMA"]),
        ("output_plumbing", [r"tool_plumbing\.py", r"sanitize_spoken_text", r"parse_gemma4_tool_calls", r"select_tool_filler"]),
        ("control_flow", [r"duplex_controller\.py", r"DuplexTurnController", r"step_frame", r"is_human_speech_frame", r"prepare_utterance_audio"]),
        ("config", [r"config\.py", r"OmniHarnessConfig", r"prog_bucket_sizes", r"barge_", r"temperature"]),
        ("subagent", [r"subcall_verify_spoken"]),
        ("prompt", [r"prompts\.py", r"SPOKEN_PERSONA_PROMPT", r"build_system_prompt"]),
    ]

    def __init__(self) -> None:
        all_tasks = SPLIT.get("evolve", []) + SPLIT.get("heldout", [])
        self._tasks = {t["id"]: t for t in all_tasks}

    # ---- task sets ---------------------------------------------------------
    def evolve_ids(self) -> list[str]:
        return [t["id"] for t in SPLIT["evolve"]]

    def heldout_ids(self) -> list[str]:
        return [t["id"] for t in SPLIT.get("heldout", [])]

    def smoke_ids(self, incumbent_per_task=None) -> list[str]:
        # Pick 1 representative task from duplex, iq, tool, latency for fast liveness verification
        preferred = ["dup_01_headset_barge", "dup_02_speaker_echo_guard", "tool_01_weather", "lat_01_fast_ttfa"]
        evolve = set(self.evolve_ids())
        chosen = [x for x in preferred if x in evolve]
        return chosen if chosen else self.evolve_ids()[: CFG.get("smoke_n", 4)]

    # ---- gateway & runner --------------------------------------------------
    def _env(self, wt_root: Path, runs_dir: Path) -> dict:
        return {
            **os.environ,
            "RRSI_RUNS_DIR": str(runs_dir),
            "RRSI_SPLIT_PATH": str(HERE / "data" / "split_gemma4_omni.json"),
            "RRSI_WT_ROOT": str(wt_root),
            "RRSI_HARNESS_DIR": str(self.harness_dir(wt_root)),
            "GATEWAY_PORT": str(GATEWAY_PORT),
        }

    def _ensure_gateway(self, runs_dir: Path) -> None:
        if _port_up(GATEWAY_PORT):
            return
        log_f = runs_dir / "logs" / "model_gateway.log"
        log_f.parent.mkdir(parents=True, exist_ok=True)
        mock_flag = ["--mock"] if os.environ.get("RRSI_MOCK_GATEWAY", "0") == "1" else []
        cmd = [
            AGENT_PY,
            str(HERE / "bench" / "model_gateway.py"),
            "--port",
            str(GATEWAY_PORT),
            *mock_flag,
        ]
        lf = open(log_f, "a", encoding="utf-8")
        subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT)
        timeout_s = 30 if mock_flag else 420
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if _port_up(GATEWAY_PORT):
                return
            time.sleep(0.5)
        raise RuntimeError(f"Gemma-4 GPU model gateway failed to start within {timeout_s}s; see {log_f}")

    def _run_and_verify(
        self, wt_root: Path, runs_dir: Path, job: str, ids: list[str], k: int, log_name: str
    ) -> None:
        self._ensure_gateway(runs_dir)
        log = runs_dir / "logs" / f"{log_name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = self._env(wt_root, runs_dir)
        run_cmd = [
            AGENT_PY,
            str(HERE / "bench" / "run_tasks.py"),
            "--job",
            job,
            "--n",
            str(k),
            "--ids",
            ",".join(ids),
        ]
        with open(log, "a", encoding="utf-8") as lf:
            r = subprocess.run(run_cmd, cwd=str(wt_root), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            print(f"[gemma4_omni] WARNING run_tasks rc={r.returncode} (see {log})", flush=True)
        ver_cmd = [
            AGENT_PY,
            str(HERE / "bench" / "verify.py"),
            "--job",
            job,
            "--ids",
            ",".join(ids),
            "--n",
            str(k),
        ]
        with open(log, "a", encoding="utf-8") as lf:
            v = subprocess.run(ver_cmd, cwd=str(wt_root), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if v.returncode != 0:
            raise RuntimeError(f"verify.py failed for job={job} (rc={v.returncode}); see {log}")

    def run(self, root, runs_dir, job, ids, k, log_prefix="") -> None:
        self._run_and_verify(Path(root), Path(runs_dir), job, ids, k, log_prefix or job)

    def _records(self, runs_dir: Path, job: str, tid: str) -> list[dict]:
        out = []
        tdir = runs_dir / "jobs" / job / tid
        if not tdir.is_dir():
            return out
        for trial in sorted(tdir.glob("t*")):
            vf = trial / "verdict.json"
            mf = trial / "meta.json"
            if not vf.is_file() or not mf.is_file():
                continue
            try:
                v = json.loads(vf.read_text(encoding="utf-8"))
                m = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            out.append({"verdict": v, "meta": m})
        return out

    def score(self, runs_dir, job, ids, k):
        runs_dir = Path(runs_dir)
        per = {}
        suite_scores: dict[str, list[float]] = {
            "duplex": [],
            "iq": [],
            "tool": [],
            "voice": [],
            "latency": [],
        }
        echo_false_triggers = 0
        echo_trials = 0
        underrun_free = 0
        audio_trials = 0
        ttfa_list: list[float] = []

        for tid in ids:
            task = self._tasks.get(tid, {"suite": "iq"})
            suite = task.get("suite", "iq")
            recs = self._records(runs_dir, job, tid)[:k]
            rewards = [float(r["verdict"].get("score", 0.0)) for r in recs]
            toks = [r["meta"].get("cost_units") for r in recs]
            missing = k - len(recs)
            rewards += [0.0] * missing
            toks += [None] * missing

            for r in recs:
                v = r["verdict"]
                suite_scores.setdefault(suite, []).append(float(v.get("score", 0.0)))
                if v.get("is_echo_guard_trial"):
                    echo_trials += 1
                    if v.get("echo_false_triggered"):
                        echo_false_triggers += 1
                if v.get("has_audio_stream"):
                    audio_trials += 1
                    if float(v.get("max_underrun_ms", 0.0)) <= 5.0:
                        underrun_free += 1
                    if v.get("ttfa_ms") is not None:
                        ttfa_list.append(float(v["ttfa_ms"]))

            for _ in range(missing):
                suite_scores.setdefault(suite, []).append(0.0)

            per[tid] = TaskResult(
                rewards=rewards,
                tokens=toks,
                missing=missing,
                extra={"suite": suite},
            )

        def _mean(xs: list[float]) -> float:
            return round(sum(xs) / len(xs), 4) if xs else 0.0

        extra = {
            "duplex_mean": _mean(suite_scores["duplex"]),
            "iq_mean": _mean(suite_scores["iq"]),
            "tool_mean": _mean(suite_scores["tool"]),
            "voice_mean": _mean(suite_scores["voice"]),
            "latency_mean": _mean(suite_scores["latency"]),
            "echo_false_trigger_rate": round(echo_false_triggers / max(1, echo_trials), 4),
            "underrun_free_rate": round(underrun_free / max(1, audio_trials), 4) if audio_trials else 1.0,
            "mean_ttfa_ms": _mean(ttfa_list),
        }
        return per, extra

    def guards(self, incumbent, candidate) -> list[str]:
        out = []
        ie, ce = incumbent.extra or {}, candidate.extra or {}
        if float(ce.get("echo_false_trigger_rate", 0.0)) > float(CFG["max_echo_false_trigger_rate"]):
            out.append(
                f"echo_false_trigger_rate={ce.get('echo_false_trigger_rate')} > {CFG['max_echo_false_trigger_rate']}"
            )
        u_drop = float(ie.get("underrun_free_rate", 1.0)) - float(ce.get("underrun_free_rate", 1.0))
        if u_drop > float(CFG["max_underrun_rate_rise"]):
            out.append(f"underrun_free_rate fell by {u_drop:+.3f} (limit {CFG['max_underrun_rate_rise']})")
        if ie.get("mean_ttfa_ms") and ce.get("mean_ttfa_ms"):
            t_rise = float(ce["mean_ttfa_ms"]) - float(ie["mean_ttfa_ms"])
            if t_rise > float(CFG["max_ttfa_ms_rise"]):
                out.append(f"mean_ttfa_ms rose by {t_rise:+.1f}ms (limit {CFG['max_ttfa_ms_rise']}ms)")
        iq_drop = float(ie.get("iq_mean", 0.0)) - float(ce.get("iq_mean", 0.0))
        if iq_drop > float(CFG["max_iq_drop"]):
            out.append(f"iq_mean fell by {iq_drop:+.3f} (limit {CFG['max_iq_drop']})")
        tl_drop = float(ie.get("tool_mean", 0.0)) - float(ce.get("tool_mean", 0.0))
        if tl_drop > float(CFG["max_tool_drop"]):
            out.append(f"tool_mean fell by {tl_drop:+.3f} (limit {CFG['max_tool_drop']})")
        return out

    # ---- evidence ----------------------------------------------------------
    def load_trial(self, runs_dir, job, task_id, trial):
        task = self._tasks.get(task_id) or {"id": task_id, "suite": "?"}
        return render.load_trial(Path(runs_dir) / "jobs" / job, task, trial)

    def render_trace(self, rec, detail=False) -> str:
        return render.render_full(rec, detail=detail)

    def task_row(self, task_id, rec, tr) -> str:
        verdict = rec.get("verdict") or {}
        traj = rec.get("traj") or {}
        task = rec.get("task") or {}
        fclass = verdict.get("failure_class", "OK")
        return (
            f"{task_id} | suite={task.get('suite')} | {fclass} | mean={tr.mean:.3f} "
            f"| ttfa_ms={traj.get('ttfa_ms')} | underrun_ms={traj.get('max_underrun_ms')} "
            f"| cer={traj.get('asr_cer')} | reasons={verdict.get('reasons', [])[:2]}"
        )

    # ---- smoke check -------------------------------------------------------
    def smoke(self, root, runs_dir, job, ids):
        root, runs_dir = Path(root), Path(runs_dir)
        hdir = self.harness_dir(root)
        comp = subprocess.run(
            [AGENT_PY, "-m", "compileall", "-q", str(hdir)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return False, {"stage": "compile", "err": (comp.stdout + comp.stderr)[-1500:]}

        # Verify all production symbols imported by live_route2_cuda_server.py still exist & construct cleanly!
        ctor_code = (
            f"import sys; sys.path.insert(0, {str(hdir.parent.parent)!r})\n"
            "from gemma4_omni_route2.harness import (\n"
            "    ContextManager, DEFAULT_CONFIG, DuplexTurnController, LIVE_TOOLS_SCHEMA,\n"
            "    OmniHarnessConfig, SkillRegistry, ToolRegistry, build_system_prompt,\n"
            "    format_gemma4_tool_declarations, format_gemma4_tool_response,\n"
            "    is_human_speech_frame, parse_gemma4_tool_calls, prepare_utterance_audio,\n"
            "    select_tool_filler, subcall_verify_spoken,\n"
            ")\n"
            "cfg = OmniHarnessConfig()\n"
            "ctrl = DuplexTurnController(cfg=cfg)\n"
            "sp = build_system_prompt(format_gemma4_tool_declarations(LIVE_TOOLS_SCHEMA), SkillRegistry())\n"
            "assert '<|turn>system' in sp and '<|tool>declaration:' in sp\n"
            "print('HARNESS_CTOR_OK')\n"
        )
        ctor = subprocess.run([AGENT_PY, "-c", ctor_code], capture_output=True, text=True)
        if ctor.returncode != 0 or "HARNESS_CTOR_OK" not in ctor.stdout:
            return False, {"stage": "ctor", "err": (ctor.stderr or ctor.stdout)[-1500:]}

        subprocess.run(["rm", "-rf", str(runs_dir / "jobs" / job)])
        self._run_and_verify(root, runs_dir, job, ids, 1, job)
        per, extra = self.score(runs_dir, job, ids, 1)
        missing = sum(tr.missing for tr in per.values())
        mean_s = sum(tr.mean for tr in per.values()) / max(1, len(per))
        ok = (
            missing == 0
            and float(extra.get("echo_false_trigger_rate", 0.0)) == 0.0
            and mean_s > 0.35
        )
        return ok, {"stage": "run", "smoke_ids": ids, "missing": missing, "mean_score": round(mean_s, 4), **extra}


DOMAIN = Gemma4OmniDomain()
