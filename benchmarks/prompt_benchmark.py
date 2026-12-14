"""End-to-end benchmark for the project's natural-language circuit prompts.

Run from the project folder with: python benchmarks/prompt_benchmark.py
Uses the configured local model first and the configured Gemini fallback second.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import ExperimentRequest, run_experiment  # noqa: E402


CASES = [
    ("Bernstein-Vazirani", "Run Bernstein-Vazirani with secret string 1011.", {"1011": 0.99}, True),
    ("Half adder", "Build a half adder and add 1 + 1.", {"10": 0.99}, True),
    ("Superdense coding", "Use superdense coding to send the bits 10.", {"10": 0.99}, False),
    ("Two-qubit Grover", "Run 2-qubit Grover search for the state 11.", {"11": 0.99}, False),
    ("T-gate phase estimation", "Estimate the phase of a T gate using 3 counting qubits.", {"001": 0.99}, True),
    ("Relative-phase Bell state", "Prepare the Bell state (|01> - |10>)/sqrt(2).", {"01": 0.5, "10": 0.5}, False),
    ("W state", "Create a 3-qubit W state.", {"001": 1 / 3, "010": 1 / 3, "100": 1 / 3}, False),
    ("Three-qubit superposition", "Put 3 qubits in an equal superposition.", {format(i, "03b"): 1 / 8 for i in range(8)}, False),
    ("QFT of zero", "Apply a quantum Fourier transform to |000>.", {format(i, "03b"): 1 / 8 for i in range(8)}, False),
    ("Three-qubit Grover", "Run 3-qubit Grover search for 101 with 2 iterations.", {"101": 0.945, **{format(i, "03b"): 0.0078 for i in range(8) if format(i, "03b") != "101"}}, False),
    ("Teleportation", "Teleport the state RY(pi/3)|0> and measure the receiver's qubit.", {"0": 0.75, "1": 0.25}, True),
    ("Ten-percent outcome", "Prepare a single qubit that measures 1 with 10% probability.", {"0": 0.9, "1": 0.1}, False),
]


def _close_enough(actual: dict[str, int], expected: dict[str, float], total: int) -> tuple[bool, str]:
    expected_width = len(next(iter(expected), ""))
    if not actual or any(len(bits) != expected_width for bits in actual):
        return False, "Planner did not project measurements onto the requested answer register."
    probabilities = {bits: count / total for bits, count in actual.items()}
    if len(expected) == 1:
        bits, probability = next(iter(expected.items()))
        observed = probabilities.get(bits, 0.0)
        return observed >= probability - 0.04, f"{bits}: {observed:.1%} (expected about {probability:.1%})"
    tolerance = 0.025 if len(expected) > 2 else 0.06
    problems = []
    for bits, probability in expected.items():
        observed = probabilities.get(bits, 0.0)
        if abs(observed - probability) > tolerance:
            problems.append(f"{bits}={observed:.1%}, expected {probability:.1%}")
    # Outcomes outside the expected support should be absent, apart from finite sampling/noise.
    unexpected = [bits for bits, probability in probabilities.items() if bits not in expected and probability > 0.02]
    if unexpected:
        problems.append("unexpected: " + ", ".join(unexpected))
    return not problems, "; ".join(problems) if problems else "expected distribution matched"


def main() -> int:
    failures = 0
    try:
        import streamlit as st
        api_key = str(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:
        api_key = ""
    print("Natural-language circuit prompt benchmark · 4096 ideal shots\n", flush=True)
    for name, prompt, expected, needs_projection in CASES:
        started = time.perf_counter()
        try:
            result = run_experiment(ExperimentRequest(prompt=prompt, shots=4096, noise_probability=0.0), api_key=api_key)
            simulation = result["simulations"]["refined"]
            counts = simulation.get("logical_result_counts", {})
            passed, detail = _close_enough(counts, expected, simulation["shots"])
            if needs_projection and not result["planner"].get("output_qubits"):
                passed, detail = False, "Planner did not identify the algorithm's logical answer register."
            if not passed:
                failures += 1
            status = "PASS" if passed else "FAIL"
            provider = result["planner"]["provider"]
        except Exception as exc:
            failures += 1
            status, detail, provider = "FAIL", str(exc), "no valid plan"
        print(f"[{status}] {name} · {time.perf_counter() - started:.1f}s · {provider}\n  {detail}", flush=True)
    print(f"\n{len(CASES) - failures}/{len(CASES)} prompts passed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
